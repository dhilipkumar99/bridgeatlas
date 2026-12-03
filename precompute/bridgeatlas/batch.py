"""Cut-off-proof model runs on free GPUs (Google Colab / Kaggle): split work into shards, process them from any number
of notebooks, merge the results.

Store, lease and claim design adapted from FluorocellAI's `batch.py`. Free notebooks die without warning (idle
timeouts, session caps, "GPU limit reached"), so a run is never one long process. It is a set of small shards in
free shared storage (a private Hugging Face dataset repo), and any notebook can pick up whatever is left:

    <store>/<job>/
        inputs.npz                   model inputs (tissue profiles in model order, fold plan): the worker needs nothing else
        job.json                     written LAST by `submit`: its presence means the job is complete and sealed
        leases/<shard>__a<attempt>__<worker>__<expires>.lease
                                     "worker W is processing this shard until <expires>"; claimed with an optimistic
                                     commit (rejected if anyone else committed in between), so two notebooks never take
                                     the same shard. A dead notebook's lease simply expires.
        results/<shard>.npz          the shard's output, uploaded in the same commit that removes the lease
        results/<shard>.json         timing + hardware, for ETAs and provenance
    <store>/_workspace/              gene table, contexts, provenance: everything `build-site` needs besides results

Two kinds of job:
    baseline   unit = one tissue context: 7 fold-masked passes -> predictions + masked hidden states
    influence  unit = one source gene in one context: 7 passes -> its effect row over all genes

At most one shard of work is lost per cut-off, so shards are a few minutes of GPU time. The job pins the model, folds,
seed and dtype: every shard is computed identically, whichever notebook or GPU runs it.
"""
from __future__ import annotations

import fcntl
import hashlib
import io
import json
import logging
import os
import shutil
import signal
import socket
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np

log = logging.getLogger("bridgeatlas.batch")


class Conflict(Exception):
    """Someone else committed between our read and our write: re-read and try again."""


class StopWork(Exception):
    pass


class PreemptionHandler:
    """Sets `stop_requested` on SIGTERM/SIGINT (notebook interrupt, VM shutdown) so a worker can stop cleanly."""

    def __init__(self):
        self.stop_requested = False
        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                signal.signal(sig, self._on_signal)
            except ValueError:  # not in the main thread
                pass

    def _on_signal(self, signum, _frame):
        log.warning(f"Received signal {signum}: finishing up and releasing the current shard")
        self.stop_requested = True


# ------------------------------------------------------------------------------------------------ storage backends
class LocalStore:
    """A folder (tests, rehearsals, a mounted Google Drive). Commits are atomic under a file lock."""

    def __init__(self, root: str | Path):
        self.root = Path(str(root).replace("file://", ""))
        self.root.mkdir(parents=True, exist_ok=True)

    def _lock(self):
        f = open(self.root / ".lock", "a+")
        fcntl.flock(f, fcntl.LOCK_EX)
        return f

    def head(self) -> str:
        v = self.root / ".version"
        return v.read_text() if v.exists() else "0"

    def list(self, prefix: str = "") -> list[str]:
        base = self.root / prefix
        if not base.exists():
            parent = (self.root / prefix).parent
            if not parent.exists():
                return []
            base = parent
        return sorted(p.relative_to(self.root).as_posix() for p in base.rglob("*")
                      if p.is_file() and p.name not in (".lock", ".version")
                      and p.relative_to(self.root).as_posix().startswith(prefix))

    def get(self, path: str, dest_dir: str | Path) -> Path:
        dst = Path(dest_dir) / path
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self.root / path, dst)
        return dst

    def commit(self, adds: dict[str, Path | bytes] | None = None, deletes: Iterable[str] = (),
               expect: str | None = None, message: str = "") -> None:
        lock = self._lock()
        try:
            if expect is not None and self.head() != expect:
                raise Conflict(f"head moved: {self.head()} != {expect}")
            for path, src in (adds or {}).items():
                dst = self.root / path
                dst.parent.mkdir(parents=True, exist_ok=True)
                tmp = dst.with_name(dst.name + ".tmp")
                if isinstance(src, (bytes, bytearray)):
                    tmp.write_bytes(src)
                else:
                    shutil.copyfile(src, tmp)
                tmp.replace(dst)
            for path in deletes:
                (self.root / path).unlink(missing_ok=True)
            (self.root / ".version").write_text(str(int(self.head()) + 1))
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)
            lock.close()

    def squash(self) -> None:
        pass


class HubStore:
    """A private Hugging Face repo (100 GB free). `expect` maps to create_commit(parent_commit=...), which the Hub
    rejects if the branch moved: that is the compare-and-swap that makes shard claims safe across notebooks."""

    def __init__(self, uri: str):
        from . import hub

        self._hub = hub
        self.repo_type, self.repo_id, prefix = hub.parse(uri)
        self.prefix = f"{prefix.strip('/')}/" if prefix else ""
        self.api = hub._api()
        hub.ensure_repo(self.repo_type, self.repo_id)

    def head(self) -> str:
        return self._hub._retry(lambda: self.api.repo_info(self.repo_id, repo_type=self.repo_type).sha, "repo head")

    def list(self, prefix: str = "") -> list[str]:
        files = self._hub._retry(lambda: self.api.list_repo_files(self.repo_id, repo_type=self.repo_type), "list files")
        want = self.prefix + prefix
        return sorted(f[len(self.prefix):] for f in files if f.startswith(want))

    def get(self, path: str, dest_dir: str | Path) -> Path:
        from huggingface_hub import hf_hub_download

        with tempfile.TemporaryDirectory() as tmp:
            p = self._hub._retry(lambda: hf_hub_download(self.repo_id, self.prefix + path, repo_type=self.repo_type,
                                                         local_dir=tmp, token=os.getenv("HF_TOKEN") or None),
                                 f"download {path}")
            dst = Path(dest_dir) / path
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(p, dst)
        return dst

    def commit(self, adds: dict[str, Path | bytes] | None = None, deletes: Iterable[str] = (),
               expect: str | None = None, message: str = "") -> None:
        from huggingface_hub import CommitOperationAdd, CommitOperationDelete
        from huggingface_hub.errors import HfHubHTTPError

        ops = [CommitOperationAdd(self.prefix + p, bytes(s) if isinstance(s, (bytes, bytearray)) else str(s))
               for p, s in (adds or {}).items()]
        ops += [CommitOperationDelete(self.prefix + p) for p in deletes]
        if not ops:
            return

        def go():
            try:
                self.api.create_commit(self.repo_id, ops, commit_message=message or "bridgeatlas batch",
                                       repo_type=self.repo_type, parent_commit=expect)
            except HfHubHTTPError as exc:
                status = getattr(getattr(exc, "response", None), "status_code", None)
                if expect is not None and status in (409, 412):
                    raise Conflict(str(exc)[:200]) from exc
                raise

        self._hub._retry(go, message or "commit")

    def squash(self) -> None:
        self._hub._squash(self.api, self.repo_type, self.repo_id)


def open_store(uri: str | Path):
    from . import hub

    return HubStore(str(uri)) if hub.is_hub(str(uri)) else LocalStore(uri)


# ------------------------------------------------------------------------------------------------ job layout
def _shard(i: int) -> str:
    return f"shard_{i:05d}"


@dataclass
class Lease:
    path: str
    shard: str
    attempt: int
    worker: str
    expires: float

    @classmethod
    def parse(cls, path: str) -> "Lease | None":
        try:
            shard, a, worker, exp = Path(path).stem.split("__")
            return cls(path, shard, int(a[1:]), worker, float(exp))
        except ValueError:
            return None


@dataclass
class JobState:
    job: str
    sealed: bool
    shards: list[str] = field(default_factory=list)
    done: set = field(default_factory=set)
    leases: dict = field(default_factory=dict)  # shard -> newest Lease

    def running(self, now: float) -> set:
        return {s for s, l in self.leases.items() if s not in self.done and l.expires > now}

    def waiting(self, now: float, max_attempts: int) -> list[str]:
        run = self.running(now)
        return [s for s in self.shards if s not in self.done and s not in run
                and (self.leases[s].attempt if s in self.leases else 0) < max_attempts]

    def failed(self, now: float, max_attempts: int) -> list[str]:
        run = self.running(now)
        return [s for s in self.shards if s not in self.done and s not in run and s in self.leases
                and self.leases[s].attempt >= max_attempts]


def job_state(files: list[str], job: str, job_meta: dict | None) -> JobState:
    st = JobState(job, sealed=job_meta is not None, shards=[_shard(i) for i in range((job_meta or {}).get("shards", 0))])
    for f in files:
        if not f.startswith(f"{job}/"):
            continue
        rel = f[len(job) + 1:]
        if rel.startswith("results/") and rel.endswith(".npz"):
            st.done.add(Path(rel).stem)
        elif rel.startswith("leases/"):
            l = Lease.parse(f)
            if l and (l.shard not in st.leases or l.attempt > st.leases[l.shard].attempt):
                st.leases[l.shard] = l
    return st


def shard_units(meta: dict, shard: str) -> list[int]:
    i, size = int(shard.split("_")[1]), int(meta["shard_size"])
    return meta["units"][i * size:(i + 1) * size]


def _read_json(store, path: str, cache: dict | None = None):
    if cache is not None and path in cache:
        return cache[path]
    with tempfile.TemporaryDirectory() as tmp:
        data = json.loads(store.get(path, tmp).read_text())
    if cache is not None:
        cache[path] = data
    return data


def _jobs(files: list[str]) -> list[str]:
    return sorted({f.split("/", 1)[0] for f in files if f.endswith("/job.json") and f.count("/") == 1})


def _npz_bytes(**arrays) -> bytes:
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    return buf.getvalue()


def _digest(*parts) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(p.tobytes() if isinstance(p, np.ndarray) else json.dumps(p, sort_keys=True).encode())
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------ submit
def submit(store, kind: str, contexts: list[str], model_input: np.ndarray, fold_of: np.ndarray, model: dict,
           units: list[int] | None = None, shard_size: int | None = None, dtype: str = "fp32",
           job: str | None = None, workspace: dict[str, Path] | None = None) -> str:
    """Seal a job. `contexts`/`model_input` rows are the tissue profiles the job reads. For an influence job there is
    exactly one context and `units` are source-gene indices, in the order they should be computed (most useful first,
    so a partial run is already useful). Same inputs + parameters always give the same job id: never submitted twice."""
    if kind not in ("baseline", "influence"):
        raise ValueError(kind)
    if kind == "influence" and len(contexts) != 1:
        raise ValueError("an influence job covers exactly one context")
    model_input = np.ascontiguousarray(model_input, dtype=np.float32)
    fold_of = np.ascontiguousarray(fold_of, dtype=np.int16)
    units = list(range(len(contexts))) if kind == "baseline" else [int(u) for u in units]
    if kind == "influence":  # an unobserved gene cannot be revealed: it is never a source
        units = [u for u in units if model_input[0, u] != -10.0]
    shard_size = int(shard_size or (6 if kind == "baseline" else 40))
    params = {"kind": kind, "contexts": contexts, "units": units, "shard_size": shard_size, "dtype": dtype,
              "folds": int(fold_of.max()) + 1, "model": model}
    job = job or f"{kind}-{contexts[0] if kind == 'influence' else 'all'}-{_digest(params, model_input, fold_of)[:10]}"
    files = store.list(f"{job}/")
    if f"{job}/job.json" in files:
        log.info(f"Job {job} is already submitted and sealed")
        return job
    if workspace:  # the gene table etc. `build-site` needs; tiny, overwritten with the same content
        store.commit(adds={f"_workspace/{name}": Path(p) for name, p in workspace.items()}, message="workspace")
    if f"{job}/inputs.npz" not in files:
        store.commit(adds={f"{job}/inputs.npz": _npz_bytes(model_input=model_input, fold_of=fold_of,
                                                           contexts=np.array(contexts))}, message=f"{job}: inputs")
    n_shards = (len(units) + shard_size - 1) // shard_size
    meta = dict(params, job=job, created=time.strftime("%Y-%m-%dT%H:%M:%S"), shards=n_shards)
    store.commit(adds={f"{job}/job.json": json.dumps(meta).encode()}, message=f"{job}: seal")
    log.info(f"Submitted {job}: {len(units)} units in {n_shards} shards")
    return job


# ------------------------------------------------------------------------------------------------ status
def status(store, job: str | None = None, max_attempts: int = 3) -> list[dict]:
    files = store.list(f"{job}/" if job else "")
    out, now = [], time.time()
    for j in ([job] if job else _jobs(files)):
        meta = _read_json(store, f"{j}/job.json") if f"{j}/job.json" in files else None
        st = job_state(files, j, meta)
        timings = sorted(f for f in files if f.startswith(f"{j}/results/") and f.endswith(".json"))[-5:]
        mins = [_read_json(store, t).get("seconds", 0) / 60 for t in timings]
        per_shard = float(np.median(mins)) if mins else None
        left = len(st.shards) - len(st.done)
        out.append({"job": j, "kind": (meta or {}).get("kind"), "sealed": st.sealed, "shards": len(st.shards),
                    "done": len(st.done), "running": len(st.running(now)), "waiting": len(st.waiting(now, max_attempts)),
                    "failed": st.failed(now, max_attempts),
                    "minutes_per_shard": round(per_shard, 2) if per_shard else None,
                    "gpu_hours_left": round(left * per_shard / 60, 1) if per_shard else None})
    return out


# ------------------------------------------------------------------------------------------------ work
def _claim(store, jobs: list[str] | None, worker: str, lease_minutes: float, max_attempts: int,
           meta_cache: dict) -> tuple[str, str, Lease] | None:
    """Take one waiting shard (oldest job first). Optimistic: if another notebook commits first, re-read and retry."""
    for _ in range(20):
        head = store.head()
        files = store.list()
        now = time.time()
        for j in (jobs or _jobs(files)):
            if f"{j}/job.json" not in files:
                continue
            st = job_state(files, j, _read_json(store, f"{j}/job.json", meta_cache))
            waiting = st.waiting(now, max_attempts)
            if not waiting:
                continue
            s = waiting[0]
            old = st.leases.get(s)
            a = (old.attempt if old else 0) + 1
            lease = Lease(f"{j}/leases/{s}__a{a}__{worker}__{int(now + lease_minutes * 60)}.lease", s, a, worker,
                          now + lease_minutes * 60)
            stale = [f for f in files if f.startswith(f"{j}/leases/{s}__")]
            try:
                store.commit(adds={lease.path: b""}, deletes=stale, expect=head, message=f"{j}: claim {s} ({worker})")
                return j, s, lease
            except Conflict:
                break  # someone else committed: re-read everything
        else:
            return None
        time.sleep(1 + (hash(worker) % 1000) / 500)
    return None


def _renew(store, job: str, lease: Lease, lease_minutes: float) -> Lease:
    exp = time.time() + lease_minutes * 60
    new = Lease(f"{job}/leases/{lease.shard}__a{lease.attempt}__{lease.worker}__{int(exp)}.lease", lease.shard,
                lease.attempt, lease.worker, exp)
    store.commit(adds={new.path: b""}, deletes=[lease.path], message=f"{job}: renew {lease.shard}")
    return new


class _JobInputs:
    """A job's inputs, plus the per-context baseline each influence shard reuses (computed once per worker)."""

    def __init__(self, store, job: str, workdir: Path):
        z = np.load(store.get(f"{job}/inputs.npz", workdir / job))
        self.model_input, self.fold_of, self.contexts = z["model_input"], z["fold_of"], list(z["contexts"])
        self.base: dict[int, tuple[np.ndarray, float]] = {}

    def baseline(self, run, t: int) -> tuple[np.ndarray, float]:
        from .influence import baseline, noise_floor

        if t not in self.base:
            x = self.model_input[t]
            self.base[t] = (baseline(run, x, self.fold_of), noise_floor(run, x, self.fold_of))
        return self.base[t]


def process_shard(run, inputs: _JobInputs, meta: dict, shard: str, should_stop=lambda: False,
                  on_unit=lambda: None) -> bytes:
    """Compute one shard; returns the results .npz bytes (not uploaded yet)."""
    from .influence import assemble_effect, baseline, noise_floor, source_inputs

    units = shard_units(meta, shard)
    k = int(meta["folds"])
    if meta["kind"] == "baseline":
        out = {}
        for i, t in enumerate(units):
            x = inputs.model_input[t]
            base, hidden = baseline(run, x, inputs.fold_of, hidden=True)
            out[f"base_{t}"], out[f"hidden_{t}"] = base, hidden.astype(np.float16)
            out[f"noise_{t}"] = np.float32(noise_floor(run, x, inputs.fold_of))
            on_unit()
            if i < len(units) - 1 and should_stop():  # a finished shard is always kept
                raise StopWork(f"stop requested after {i + 1}/{len(units)} tissues of {shard}")
        return _npz_bytes(units=np.array(units, dtype=np.int32), **out)
    x = inputs.model_input[0]
    base, floor = inputs.baseline(run, 0)
    rows = np.empty((len(units), len(x)), dtype=np.float16)
    for i, s in enumerate(units):
        rows[i] = assemble_effect(run(source_inputs(x, inputs.fold_of, s, k)), base, inputs.fold_of, s).astype(np.float16)
        on_unit()
        if i < len(units) - 1 and should_stop():  # a finished shard is always kept
            raise StopWork(f"stop requested after {i + 1}/{len(units)} genes of {shard}")
    return _npz_bytes(units=np.array(units, dtype=np.int32), effects=rows, base=base, noise=np.float32(floor))


def work(store, runner_factory, jobs: list[str] | None = None, max_minutes: float | None = None,
         lease_minutes: float = 30, max_attempts: int = 3, workdir: str | Path | None = None,
         worker: str | None = None, stop=None, log_fn=print) -> dict:
    """Process shards until none are left, the time budget is spent, or the platform asks us to stop.
    `runner_factory(dtype)` returns a callable model runner (see influence.Runner)."""
    stopper = stop or PreemptionHandler()
    worker = worker or f"{socket.gethostname()[:20]}-{os.getpid()}-{uuid.uuid4().hex[:4]}".replace("__", "_")
    workdir = Path(workdir or tempfile.mkdtemp(prefix="bridgeatlas_batch_"))
    t0, runners, meta_cache, inputs_cache = time.time(), {}, {}, {}
    done, shard_times = [], []
    while not stopper.stop_requested:
        if max_minutes and shard_times:  # do not start a shard we cannot finish in this session
            if (time.time() - t0 + max(shard_times[-5:])) / 60 > max_minutes:
                log_fn(f"[work] time budget of {max_minutes} min nearly spent; stopping before the next shard")
                break
        claim = _claim(store, jobs, worker, lease_minutes, max_attempts, meta_cache)
        if not claim:
            break
        job, shard, lease = claim
        meta = meta_cache[f"{job}/job.json"]
        if meta["dtype"] not in runners:
            runners.clear()
            runners[meta["dtype"]] = runner_factory(meta["dtype"])
        if job not in inputs_cache:
            inputs_cache.clear()  # one job's inputs (and baseline) in memory at a time
            inputs_cache[job] = _JobInputs(store, job, workdir)
        ts = time.time()
        state = {"lease": lease, "renewed": time.time()}

        def keep_alive():  # long shards: extend the lease before it expires
            if time.time() - state["renewed"] > lease_minutes * 60 / 3:
                state["lease"] = _renew(store, job, state["lease"], lease_minutes)
                state["renewed"] = time.time()

        try:
            log_fn(f"[work] {job}/{shard}: {len(shard_units(meta, shard))} units (attempt {lease.attempt}, worker {worker})")
            data = process_shard(runners[meta["dtype"]], inputs_cache[job], meta, shard,
                                 should_stop=lambda: stopper.stop_requested, on_unit=keep_alive)
            seconds = time.time() - ts
            info = {"seconds": round(seconds, 1), "worker": worker, "device": _device_name(),
                    "finished": time.strftime("%Y-%m-%dT%H:%M:%S")}
            # delete only lease files that still exist: if ours expired and someone re-claimed the shard, theirs
            # replaced it (both workers produce identical results; whichever lands first wins)
            mine = [f for f in store.list(f"{job}/leases/") if f.startswith(f"{job}/leases/{shard}__")]
            store.commit(adds={f"{job}/results/{shard}.npz": data, f"{job}/results/{shard}.json": json.dumps(info).encode()},
                         deletes=mine, message=f"{job}: results {shard}")
            shard_times.append(seconds)
            done.append(f"{job}/{shard}")
            log_fn(f"[work] {job}/{shard}: done in {seconds / 60:.1f} min")
        except StopWork as exc:
            log_fn(f"[work] {exc}; releasing the shard for the next session")
            try:
                store.commit(deletes=[state["lease"].path], message=f"{job}: release {shard}")
            except Exception:
                pass  # the lease expires on its own
            break
    left = [s for s in status(store, max_attempts=max_attempts) if s["sealed"] and (s["waiting"] or s["running"])]
    return {"worker": worker, "shards_done": done, "minutes": round((time.time() - t0) / 60, 1),
            "remaining": {s["job"]: s["waiting"] + s["running"] for s in left}, "stopped": bool(stopper.stop_requested)}


def _device_name() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
        if torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


# ------------------------------------------------------------------------------------------------ merge / clean
def merge(store, job: str, influence_root: str | Path, max_attempts: int = 3) -> dict:
    """Write a job's results into the local workspace layout (`.work/influence/<context>/`), exactly what the local
    `baseline`/`influence` commands write, so `neighbors` and `export` work unchanged. Checked against the job's units."""
    root = Path(influence_root)
    files = store.list(f"{job}/")
    if f"{job}/job.json" not in files:
        raise FileNotFoundError(f"{job} is not a sealed job in this store")
    meta = _read_json(store, f"{job}/job.json")
    with tempfile.TemporaryDirectory() as tmp:
        z = np.load(store.get(f"{job}/inputs.npz", tmp))
        model_input, fold_of, contexts = z["model_input"], z["fold_of"], [str(c) for c in z["contexts"]]
        merged: set[int] = set()
        for f in sorted(f for f in files if f.startswith(f"{job}/results/") and f.endswith(".npz")):
            local = store.get(f, tmp)  # always a copy: safe to delete once read
            with np.load(local) as r:
                units = [int(u) for u in r["units"]]
                if meta["kind"] == "baseline":
                    for t in units:
                        d = root / contexts[t]
                        d.mkdir(parents=True, exist_ok=True)
                        np.save(d / "_hidden.npy", r[f"hidden_{t}"])
                        _write_baseline(d, r[f"base_{t}"], model_input[t], fold_of, contexts[t], meta,
                                        float(r[f"noise_{t}"]))
                else:
                    d = root / contexts[0]
                    d.mkdir(parents=True, exist_ok=True)
                    if not (d / "_baseline.npz").exists():  # influence without a baseline job: still exportable
                        _write_baseline(d, r["base"], model_input[0], fold_of, contexts[0], meta, float(r["noise"]))
                    for s, row in zip(units, r["effects"]):
                        np.save(d / f"{s:05d}.npy", row)
            local.unlink()
            merged.update(units)
    missing = [u for u in meta["units"] if u not in merged]
    st = job_state(files, job, meta)
    rep = {"job": job, "kind": meta["kind"], "units": len(meta["units"]), "merged": len(merged), "missing": len(missing),
           "complete": not missing, "failed_shards": st.failed(time.time(), max_attempts)}
    log.info(f"{job}: merged {len(merged)}/{len(meta['units'])} units")
    return rep


def _write_baseline(d: Path, base, x, fold_of, context: str, meta: dict, noise: float) -> None:
    info = {"context": context, "folds": meta["folds"], "dtype": meta["dtype"], "noise_floor": noise,
            "job": meta["job"], "model": meta["model"]}
    np.savez(d / "_baseline.npz", base=base, x=x, fold_of=fold_of, meta=json.dumps(info))


def clean(store, job: str) -> dict:
    """Delete a job entirely (inputs, leases, results) to free Hub quota. Only after its results are merged and the
    site bundle is published: results are the only copy of the GPU work."""
    files = store.list(f"{job}/")
    for i in range(0, len(files), 500):
        store.commit(deletes=files[i:i + 500], message=f"{job}: clean")
    store.squash()  # deleted files keep using quota until history is squashed
    return {"job": job, "deleted_files": len(files)}
