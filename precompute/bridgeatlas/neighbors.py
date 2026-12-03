"""Model-implied gene neighbors from contextual, masked-position representations.

For each tissue context, every gene is masked once (see influence.baseline) and
the model's final hidden state at that position is kept: the model's inferred
representation of the gene from the remaining ~86% of the transcriptome. Each
tissue's matrix is centered per dimension (removing the shared "a gene in this
tissue" component), then the tissues are concatenated, and genes are compared by
cosine similarity.

Why not ``gene_embedding.weight``? We checked: the learned identity table is
near-orthogonal (best non-self cosine ~= the null 99.99th percentile) with no
recoverable biology. The model uses it as a positional ID; gene relationships
live in the contextual states. These neighbors recover known modules
(interferon response, mitosis, ribosome, liver secretome, T/NK cytotoxicity).

Interpretation: genes the model represents similarly when inferring them from
context, i.e. a learned co-expression prior. It is not evidence of physical,
regulatory or causal interaction.

Memory: the concatenation is never materialised. Tissues are kept as centered,
pre-scaled fp16 blocks (54 x 15,165 x 512 x 2 B ~= 0.8 GB) and the cosine of the
concatenation is accumulated tissue by tissue, chunk by chunk. An earlier fp32
concatenation (~1.7 GB, plus copies) is what exhausted a 16 GB laptop.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


class ContextualSpace:
    """Per-tissue blocks B_t (genes x dim), scaled so that sum_t B_t B_t^T is the cosine matrix of the concatenation."""

    def __init__(self, hidden_paths: list[Path]):
        blocks = []
        sq = None
        for p in hidden_paths:
            h = np.load(p).astype(np.float32)
            h -= h.mean(axis=0, keepdims=True)
            n2 = np.einsum("ij,ij->i", h, h)
            sq = n2 if sq is None else sq + n2
            blocks.append(h.astype(np.float16))
            del h
        inv = (1.0 / (np.sqrt(sq) + 1e-12)).astype(np.float32)[:, None]
        self.blocks = [(b.astype(np.float32) * inv).astype(np.float16) for b in blocks]
        self.n = len(inv)
        self.dim = sum(b.shape[1] for b in self.blocks)

    def cosine_rows(self, rows: slice | np.ndarray, device: str) -> torch.Tensor:
        out = None
        for b in self.blocks:
            full = torch.from_numpy(b).to(device).float()
            part = full[rows] @ full.T
            out = part if out is None else out + part
        return out

    def pair_cosines(self, a: np.ndarray, b: np.ndarray, batch: int = 50_000) -> np.ndarray:
        out = np.zeros(len(a), dtype=np.float32)
        for start in range(0, len(a), batch):
            ia, ib = a[start:start + batch], b[start:start + batch]
            for blk in self.blocks:
                out[start:start + batch] += np.einsum("ij,ij->i", blk[ia].astype(np.float32), blk[ib].astype(np.float32))
        return out


def topk_neighbors(hidden_paths: list[Path], k: int, chunk: int = 1024, device: str = "cpu"):
    """(indices, cosines) of the k nearest genes per gene, plus a null summary of random off-diagonal cosines so the
    UI can calibrate what "close" means."""
    space = ContextualSpace(hidden_paths)
    n = space.n
    idx = np.empty((n, k), dtype=np.int32)
    val = np.empty((n, k), dtype=np.float32)
    for start in range(0, n, chunk):
        stop = min(n, start + chunk)
        sims = space.cosine_rows(slice(start, stop), device)
        rows = torch.arange(stop - start, device=sims.device)
        sims[rows, rows + start] = -2.0  # exclude self
        v, i = torch.topk(sims, k, dim=1)
        idx[start:stop] = i.cpu().numpy()
        val[start:stop] = v.cpu().numpy()
        del sims
    rng = np.random.default_rng(0)
    a, b = rng.integers(0, n, 400_000), rng.integers(0, n, 400_000)
    keep = a != b
    null = space.pair_cosines(a[keep], b[keep])
    qs = [0.5, 0.9, 0.99, 0.999, 0.9999]
    calibration = {"quantiles": {str(q): round(float(np.quantile(null, q)), 4) for q in qs},
                   "mean": round(float(null.mean()), 4), "sd": round(float(null.std()), 4),
                   "pairs_sampled": int(keep.sum()), "dim": space.dim}
    return idx, val, calibration
