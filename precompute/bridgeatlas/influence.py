"""In-silico masking: how much does seeing gene X move the model's prediction of gene Y?

Protocol (fold-masked ablation)
-------------------------------
BridgeRNA was trained with MSE only on *masked* positions, so its outputs at
visible positions are unconstrained and must not be read. Every measurement
here is therefore taken at positions that are masked, in the regime the model
was trained for:

* Genes are split into K disjoint folds (K=7 masks ~14% per pass, close to the
  15% training ratio). The fold plan is deterministic and shared by all shards.
* Baseline: for each fold k, mask fold k and record predictions on fold k.
  Every gene is predicted exactly once -> ``baseline[g]``. Comparing it with the
  observed value gives the per-gene, per-tissue *predictability*.
* Source gene s, fold k != fold(s): mask fold k and s. Effect on targets in k is
  ``baseline - pred``  (s visible minus s hidden).
* Source gene s, its own fold k = fold(s): mask fold k but reveal s. Effect on
  the other targets in k is ``pred - baseline`` (again visible minus hidden).

So ``effect[s, t] = E[t | s visible] - E[t | s hidden]`` for every t != s, each
measured with t masked and ~86% of the transcriptome visible. Positive means the
model raises its estimate of t when it can see s at its measured level. This is
a statement about the model's learned conditional structure in one context. It
is not a causal, regulatory or physical-interaction claim.

Cost: K forward passes per source gene per context (~106k for all genes).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

MASK = -10.0
DEFAULT_FOLDS = 7
DEFAULT_SEED = 20250101


def make_folds(n: int, k: int = DEFAULT_FOLDS, seed: int = DEFAULT_SEED) -> np.ndarray:
    perm = np.random.default_rng(seed).permutation(n)
    fold_of = np.empty(n, dtype=np.int16)
    fold_of[perm] = np.arange(n) % k
    return fold_of


def is_oom(exc: BaseException) -> bool:
    if isinstance(exc, getattr(torch, "OutOfMemoryError", ())):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


class Runner:
    """Batched forward passes with a fixed dtype; returns float32 numpy.

    The batch size is a hardware fact, not part of the method: if the GPU runs out of memory the batch is halved and
    the pass redone, so a run never dies on a smaller free GPU than the one it started on. Results do not depend on it.
    """

    def __init__(self, model, batch_size: int = 1, dtype: str = "fp32"):
        self.model = model
        self.device = next(model.parameters()).device
        self.batch_size = batch_size
        self.dtype = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[dtype]
        if self.dtype != torch.float32:
            self.model = self.model.to(self.dtype)

    def _batched(self, x: np.ndarray, fn):
        while True:
            try:
                out = []
                for start in range(0, len(x), self.batch_size):
                    b = torch.as_tensor(x[start:start + self.batch_size], device=self.device, dtype=self.dtype)
                    out.append(fn(b))
                return out
            except Exception as exc:
                if not is_oom(exc) or self.batch_size <= 1:
                    raise
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
                self.batch_size = max(1, self.batch_size // 2)
                print(f"[runner] out of GPU memory; continuing with batch size {self.batch_size}", flush=True)

    @torch.inference_mode()
    def __call__(self, x: np.ndarray) -> np.ndarray:
        return np.concatenate(self._batched(x, lambda b: self.model(b).float().cpu().numpy()))

    @torch.inference_mode()
    def with_hidden(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Predictions plus final hidden states (samples, genes, hidden_dim)."""
        def fn(b):
            h = self.model._encode_hidden(b)
            return self.model.output_map(h).squeeze(-1).float().cpu().numpy(), h.float().cpu().numpy()
        parts = self._batched(x, fn)
        return np.concatenate([p for p, _ in parts]), np.concatenate([h for _, h in parts])


def fold_inputs(x: np.ndarray, fold_of: np.ndarray, k: int) -> np.ndarray:
    xin = np.repeat(x[None], k, axis=0)
    for f in range(k):
        xin[f, fold_of == f] = MASK
    return xin


def baseline(run, x: np.ndarray, fold_of: np.ndarray, hidden: bool = False):
    """Predict every gene once, while masked. With ``hidden=True`` also return
    each gene's final hidden state at its masked position: the model's inferred
    representation of that gene given the rest of the transcriptome."""
    k = int(fold_of.max()) + 1
    xin = fold_inputs(x, fold_of, k)
    if hidden:
        preds, hs = run.with_hidden(xin)
        h = np.empty((len(x), hs.shape[-1]), dtype=np.float32)
    else:
        preds = run(xin)
    base = np.empty_like(x)
    for f in range(k):
        sel = fold_of == f
        base[sel] = preds[f, sel]
        if hidden:
            h[sel] = hs[f, sel]
    return (base, h) if hidden else base


def source_inputs(x: np.ndarray, fold_of: np.ndarray, s: int, k: int) -> np.ndarray:
    xin = fold_inputs(x, fold_of, k)
    own = int(fold_of[s])
    xin[:, s] = MASK
    xin[own, s] = x[s]
    return xin


def assemble_effect(preds: np.ndarray, base: np.ndarray, fold_of: np.ndarray, s: int) -> np.ndarray:
    """Turn K masked passes for source s into effect[t] = E[t|s seen] - E[t|s hidden]."""
    effect = np.empty_like(base)
    own = int(fold_of[s])
    for f in range(preds.shape[0]):
        sel = fold_of == f
        effect[sel] = (preds[f, sel] - base[sel]) if f == own else (base[sel] - preds[f, sel])
    effect[s] = 0.0
    return effect


def noise_floor(run, x: np.ndarray, fold_of: np.ndarray) -> float:
    """Max abs difference between two evaluations of the same input, once in a
    full batch and once alone. Effects at or below this are numerical noise."""
    xin = fold_inputs(x, fold_of, int(fold_of.max()) + 1)
    batched = run(xin[: max(1, run.batch_size)])[0]
    alone = run(xin[:1])[0]
    sel = fold_of == 0
    return float(np.max(np.abs(batched[sel] - alone[sel])))


# --------------------------------------------------------------------------- IO

@dataclass
class ContextRun:
    """On-disk state for one context: a baseline plus one row file per source.

    One file per source makes runs resumable, shardable across machines and
    trivially mergeable (copy the directories together).
    """

    dir: Path

    @property
    def baseline_path(self) -> Path:
        return self.dir / "_baseline.npz"

    @property
    def hidden_path(self) -> Path:
        return self.dir / "_hidden.npy"

    def row_path(self, s: int) -> Path:
        return self.dir / f"{s:05d}.npy"

    def done(self) -> set[int]:
        return {int(p.stem) for p in self.dir.glob("[0-9]*.npy")}


def ensure_baseline(cr: ContextRun, run, x: np.ndarray, fold_of: np.ndarray,
                    meta: dict) -> np.ndarray:
    cr.dir.mkdir(parents=True, exist_ok=True)
    if cr.baseline_path.exists():
        z = np.load(cr.baseline_path)
        if not np.array_equal(z["fold_of"], fold_of) or not np.array_equal(z["x"], x):
            raise RuntimeError(f"{cr.dir}: baseline was built with a different fold plan or input")
        return z["base"]
    t = time.time()
    base, hidden = baseline(run, x, fold_of, hidden=True)
    meta = dict(meta, noise_floor=noise_floor(run, x, fold_of), seconds=round(time.time() - t, 1))
    np.save(cr.hidden_path, hidden.astype(np.float16))
    np.savez(cr.baseline_path, base=base, x=x, fold_of=fold_of, meta=json.dumps(meta))
    return base


def run_sources(cr: ContextRun, run, x: np.ndarray, fold_of: np.ndarray, base: np.ndarray,
                sources: list[int], log=print) -> None:
    k = int(fold_of.max()) + 1
    todo = [s for s in sources if s not in cr.done() and x[s] != MASK]
    skipped = [s for s in sources if x[s] == MASK]
    if skipped:
        log(f"[influence] {len(skipped)} sources unobserved in this context; skipped")
    t0 = time.time()
    for i, s in enumerate(todo, 1):
        preds = run(source_inputs(x, fold_of, s, k))
        effect = assemble_effect(preds, base, fold_of, s)
        tmp = cr.dir / f".{s:05d}.tmp.npy"
        np.save(tmp, effect.astype(np.float16))
        tmp.replace(cr.row_path(s))
        if i == 1 or i % 25 == 0 or i == len(todo):
            rate = i / (time.time() - t0)
            log(f"[influence] {cr.dir.name}: {i}/{len(todo)} sources  {rate*3600:.0f}/h  "
                f"eta {(len(todo)-i)/rate/3600:.2f}h")


def load_rows(cr: ContextRun) -> tuple[np.ndarray, np.ndarray]:
    sources = np.array(sorted(cr.done()), dtype=np.int32)
    if not len(sources):
        return sources, np.empty((0, 0), dtype=np.float16)
    rows = np.stack([np.load(cr.row_path(s)) for s in sources])
    return sources, rows


def top_out(rows: np.ndarray, k: int, chunk: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    """Per source row, the k targets with largest |effect| (chunked: a full tissue is ~460 MB of fp16 rows)."""
    idx = np.empty((len(rows), k), dtype=np.int32)
    val = np.empty((len(rows), k), dtype=np.float32)
    for start in range(0, len(rows), chunk):
        block = rows[start:start + chunk].astype(np.float32)
        a = np.abs(block)
        part = np.argpartition(-a, k, axis=1)[:, :k]
        order = np.argsort(-np.take_along_axis(a, part, 1), axis=1)
        part = np.take_along_axis(part, order, 1)
        idx[start:start + chunk] = part
        val[start:start + chunk] = np.take_along_axis(block, part, 1)
    return idx, val


def top_in(sources: np.ndarray, rows: np.ndarray, k: int, chunk: int = 2048):
    """For every target column, the k sources with largest |effect| on it."""
    n = rows.shape[1]
    k = min(k, len(sources))
    idx = np.empty((n, k), dtype=np.int32)
    val = np.empty((n, k), dtype=np.float32)
    for start in range(0, n, chunk):
        block = rows[:, start:start + chunk].astype(np.float32).T  # (cols, sources)
        a = np.abs(block)
        part = np.argpartition(-a, k - 1, axis=1)[:, :k] if k < a.shape[1] else np.tile(np.arange(a.shape[1]), (a.shape[0], 1))
        order = np.argsort(-np.take_along_axis(a, part, 1), axis=1)
        part = np.take_along_axis(part, order, 1)
        idx[start:start + chunk] = sources[part]
        val[start:start + chunk] = np.take_along_axis(block, part, 1)
    return idx, val
