"""bridgeatlas: staged, resumable precompute pipeline.

Prepare (any computer, CPU only, minutes):
  bridgeatlas fetch | genes | contexts

Run the model on free GPUs (Colab / Kaggle; see notebooks/precompute_free_gpu.ipynb):
  bridgeatlas submit --kind baseline  --store hf://datasets/<you>/bridgeatlas-jobs
  bridgeatlas submit --kind influence --context whole_blood --store hf://datasets/<you>/bridgeatlas-jobs
  bridgeatlas work   --store ...        # in the notebook: claims shards until done or out of session time
  bridgeatlas status --store ...
  bridgeatlas build-site --store ... --publish hf://datasets/<you>/bridgeatlas-data/site
  bridgeatlas pull-site  --input hf://datasets/<you>/bridgeatlas-data/site/bridgeatlas_site_data.tar.gz

On demand, from the website (see notebooks/bridgeatlas_request.ipynb):
  bridgeatlas request --code <request code> --publish hf://datasets/<you>/bridgeatlas-results

Or run locally on a capable machine:
  bridgeatlas baseline --contexts all | neighbors | influence --context whole_blood --genes STAT1,IRF1 | export
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import tarfile
import tempfile
from pathlib import Path

import numpy as np

from . import resources
from .contexts import build_contexts, load_contexts, save_contexts
from .genes import build_gene_table, read_gene_table, write_gene_table

DEFAULT_WORK = Path(__file__).resolve().parent.parent / ".work"
DEFAULT_OUT = Path(__file__).resolve().parent.parent.parent / "web" / "public" / "data"
SITE_BUNDLE = "bridgeatlas_site_data.tar.gz"


def pick_device(name: str) -> str:
    import torch

    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _gene_table(ws):
    return read_gene_table(ws.stage("genes") / "gene_table.csv")


def _contexts(ws):
    return load_contexts(ws.stage("contexts") / "gtex_v8_median.npz")


def _select_contexts(ctx, spec: str) -> list[int]:
    if spec == "all":
        return list(range(len(ctx.keys)))
    wanted = [s.strip() for s in spec.split(",") if s.strip()]
    missing = [w for w in wanted if w not in ctx.keys]
    if missing:
        sys.exit(f"unknown context(s): {missing}. Known: {', '.join(ctx.keys)}")
    return [ctx.keys.index(w) for w in wanted]


def _symbols_to_idx(ws, genes: str) -> list[int]:
    lookup = {s: i for i, s in enumerate(_gene_table(ws)["symbol"])}
    wanted = [g.strip() for g in genes.split(",") if g.strip()]
    unknown = [g for g in wanted if g not in lookup]
    if unknown:
        sys.exit(f"not in model vocabulary: {unknown}")
    return [lookup[g] for g in wanted]


# ------------------------------------------------------------------------------------------------ prepare
def prepare(ws):
    """fetch + genes + contexts, skipping what is already on disk. Returns (gene_table, contexts)."""
    resources.fetch_all(ws)
    if not (ws.stage("genes") / "gene_table.csv").exists():
        from bridgerna import vocabulary

        write_gene_table(build_gene_table(vocabulary(), ws.hgnc_path), ws.stage("genes") / "gene_table.csv")
    path = ws.stage("contexts") / "gtex_v8_median.npz"
    if not path.exists():
        save_contexts(build_contexts(_gene_table(ws), ws.gtex_path), path)
    return _gene_table(ws), _contexts(ws)


def cmd_fetch(ws, a):
    resources.fetch_all(ws, a.local_model, a.local_gtex, a.local_hgnc)
    print(json.dumps(ws.provenance(), indent=2))


def cmd_genes(ws, a):
    from bridgerna import vocabulary

    table = build_gene_table(vocabulary(), ws.hgnc_path)
    write_gene_table(table, ws.stage("genes") / "gene_table.csv")
    print(table["resolved_via"].value_counts().to_string())


def cmd_contexts(ws, a):
    ctx = build_contexts(_gene_table(ws), ws.gtex_path)
    save_contexts(ctx, ws.stage("contexts") / "gtex_v8_median.npz")
    vals, counts = np.unique(ctx.matched_via, return_counts=True)
    print(f"{len(ctx.names)} tissues; gene matching:", dict(zip(vals, counts.tolist())))


# ------------------------------------------------------------------------------------------------ local model runs
def _runner(ws, device: str, batch_size: int, dtype: str):
    from .influence import Runner

    device = pick_device(device)
    print(f"[model] device={device} dtype={dtype} batch_size={batch_size}", flush=True)
    return Runner(resources.load_model(ws, device), batch_size, dtype)


def cmd_baseline(ws, a):
    from .influence import ContextRun, ensure_baseline, make_folds

    ctx = _contexts(ws)
    run = _runner(ws, a.device, a.batch_size, a.dtype)
    fold_of = make_folds(ctx.model_input.shape[1], a.folds, a.seed)
    for t in _select_contexts(ctx, a.contexts):
        cr = ContextRun(ws.stage("influence") / ctx.keys[t])
        done = cr.baseline_path.exists()
        ensure_baseline(cr, run, ctx.model_input[t], fold_of,
                        {"context": ctx.names[t], "folds": a.folds, "seed": a.seed, "dtype": a.dtype})
        print(f"[baseline] {ctx.keys[t]} {'cached' if done else 'done'}", flush=True)


def cmd_influence(ws, a):
    from .influence import ContextRun, ensure_baseline, make_folds, run_sources

    ctx = _contexts(ws)
    [t] = _select_contexts(ctx, a.context)
    sources = list(range(ctx.model_input.shape[1])) if a.all else _symbols_to_idx(ws, a.genes)
    i, n = (int(p) for p in a.shard.split("/"))
    sources = sources[i::n]
    run = _runner(ws, a.device, a.batch_size, a.dtype)
    fold_of = make_folds(ctx.model_input.shape[1], a.folds, a.seed)
    cr = ContextRun(ws.stage("influence") / ctx.keys[t])
    base = ensure_baseline(cr, run, ctx.model_input[t], fold_of,
                           {"context": ctx.names[t], "folds": a.folds, "seed": a.seed, "dtype": a.dtype})
    print(f"[influence] {ctx.keys[t]} shard {i}/{n}: {len(sources)} sources, {len(cr.done())} already on disk", flush=True)
    run_sources(cr, run, ctx.model_input[t], fold_of, base, sources, log=lambda m: print(m, flush=True))


def cmd_neighbors(ws, a):
    from .neighbors import topk_neighbors

    ctx = _contexts(ws)
    paths = [ws.stage("influence") / key / "_hidden.npy" for key in ctx.keys]
    used = [key for key, p in zip(ctx.keys, paths) if p.exists()]
    if not used:
        sys.exit("no baseline hidden states found; run a baseline job (or `bridgeatlas baseline`) first")
    if len(used) < len(ctx.keys):
        print(f"[neighbors] warning: using {len(used)}/{len(ctx.keys)} contexts with baselines")
    idx, val, cal = topk_neighbors([p for p in paths if p.exists()], a.k, device=pick_device(a.device))
    cal["contexts"] = used
    d = ws.stage("neighbors")
    np.savez(d / "neighbors.npz", idx=idx, val=val)
    (d / "calibration.json").write_text(json.dumps(cal, indent=2))
    print(f"[neighbors] {len(used)} contexts, dim={cal['dim']}; null quantiles:", cal["quantiles"])


def cmd_export(ws, a):
    from .export import export

    nb = np.load(ws.stage("neighbors") / "neighbors.npz")
    cal = json.loads((ws.stage("neighbors") / "calibration.json").read_text())
    export(a.out, _gene_table(ws), _contexts(ws), nb["idx"], nb["val"], cal,
           ws.stage("influence"), ws.provenance(), k_nb=a.k_nb, k_out=a.k_out, k_in=a.k_in)


# ------------------------------------------------------------------------------------------------ on-demand requests
def cmd_request(ws, a):
    """Run one request from the website (a request code) and write / publish its result JSON."""
    from . import hub
    from .request import run_request, write_result

    try:
        result = run_request(ws, a.code, a.device, a.batch_size, a.dtype, log=lambda m: print(m, flush=True))
    except ValueError as exc:
        sys.exit(f"Request not run: {exc}")
    out = write_result(result, Path(a.out) if a.out else Path(f"{result['id']}.json"))
    n = len(result["sources"])
    print(f"[request {result['id']}] {n} genes in {result['request']['context_name']} done in "
          f"{result['computed']['seconds']:.0f}s on {result['computed']['device']} -> {out}", flush=True)
    if a.publish:
        uri = a.publish.rstrip("/")
        if hub.is_private(uri):
            print(f"WARNING: {uri} is private, so the website cannot read it. Make it public on its Hugging Face "
                  "settings page (Settings -> Change repository visibility), or load the result file into the site.")
        tmp = Path(tempfile.mkdtemp()) / f"{result['id']}.json"
        shutil.copy(out, tmp)
        try:
            hub.push_file(tmp, f"{uri}/results/", private=False)
        except Exception as exc:  # e.g. a researcher without write access to the site's results repo
            print(f"Could not publish to {uri} ({type(exc).__name__}: {str(exc)[:160]}).\n"
                  f"The result is still in {out}: use 'Load a result file' on the BridgeAtlas page.", flush=True)
            return 5
        print(f"[request {result['id']}] published: the BridgeAtlas page shows it within a minute", flush=True)
    return 0


def cmd_request_id(ws, a):
    from .request import decode, request_id

    req = decode(a.code)
    print(json.dumps({"id": request_id(req["context"], req["genes"]), **req}))


# ------------------------------------------------------------------------------------------------ free cloud storage
def cmd_push(ws, a):
    """Upload a file to free private storage: --input <file> --output hf://[datasets/]<owner>/<repo>[/path]/"""
    from . import hub

    if not a.input or not hub.is_hub(a.output or ""):
        sys.exit("push needs --input <file> --output hf://[datasets/]<owner>/<repo>[/path]")
    src = Path(a.input)
    if src.stat().st_size > hub.PART_BYTES:
        hub.push_file_in_parts(src, a.output.rstrip("/"))
    else:
        hub.push_file(src, a.output.rstrip("/") + "/", private=not a.public)


def cmd_pull(ws, a):
    """Download from the Hub: --input hf://.../file[.zip|.tar.gz] --output <folder> (archives are extracted)."""
    import zipfile

    from . import hub

    if not hub.is_hub(a.input or "") or not a.output:
        sys.exit("pull needs --input hf://[datasets/]<owner>/<repo>/<path> --output <folder>")
    f = hub.pull_file_or_parts(a.input, a.output)
    if f.name.endswith(".zip"):
        with zipfile.ZipFile(f) as zf:
            zf.extractall(a.output)
        f.unlink()
    elif f.name.endswith(".tar.gz"):
        with tarfile.open(f) as tf:
            tf.extractall(a.output, filter="data")
        f.unlink()
    print(f"pulled {a.input} into {a.output}")


# ------------------------------------------------------------------------------------------------ cut-off-proof jobs
def _store(a):
    from .batch import open_store

    if not a.store:
        sys.exit("needs --store hf://datasets/<you>/bridgeatlas-jobs (or a local folder)")
    return open_store(a.store)


def _workspace_files(ws) -> dict[str, Path]:
    return {"gene_table.csv": ws.stage("genes") / "gene_table.csv",
            "gtex_v8_median.npz": ws.stage("contexts") / "gtex_v8_median.npz",
            "provenance.json": ws.provenance_path}


def cmd_submit(ws, a):
    """Seal a sharded job in the store. Needs only `fetch genes contexts` (CPU); the GPU work happens in `work`."""
    from .batch import submit
    from .influence import make_folds

    ctx = _contexts(ws)
    fold_of = make_folds(ctx.model_input.shape[1], a.folds, a.seed)
    model = {k: v for k, v in ws.provenance().get("model", {}).items()}
    if a.kind == "baseline":
        ts = _select_contexts(ctx, a.contexts)
        job = submit(_store(a), "baseline", [ctx.keys[t] for t in ts], ctx.model_input[ts], fold_of, model,
                     shard_size=a.shard_size, dtype=a.dtype, job=a.job, workspace=_workspace_files(ws))
    else:
        if not a.context:
            sys.exit("an influence job needs --context <key>")
        [t] = _select_contexts(ctx, a.context)
        x = ctx.model_input[t]
        if a.genes:
            units = _symbols_to_idx(ws, a.genes)
        else:
            # Most informative first, so a partial run is already useful: observed genes by expression in this tissue.
            observed = np.flatnonzero(x != -10.0)
            units = observed[np.argsort(-x[observed], kind="stable")].tolist()
        if a.limit:
            units = units[: a.limit]
        job = submit(_store(a), "influence", [ctx.keys[t]], ctx.model_input[[t]], fold_of, model, units=units,
                     shard_size=a.shard_size, dtype=a.dtype, job=a.job, workspace=_workspace_files(ws))
    print(json.dumps({"job": job}))


def cmd_work(ws, a):
    """Process waiting shards until done or out of time. Exit 3 = stopped with work left (run again to continue)."""
    from . import hub
    from .batch import work

    if hub.is_hub(a.store or ""):
        hub.check_writable(a.store)  # fail now, not after hours of GPU time
    resources.fetch_model(ws)
    state = {}

    def runner_factory(dtype: str):
        state["run"] = _runner(ws, a.device, a.batch_size, dtype)
        return state["run"]

    res = work(_store(a), runner_factory, jobs=[a.job] if a.job else None, max_minutes=a.max_minutes or None,
               lease_minutes=a.lease_minutes, workdir=a.workdir, log_fn=lambda m: print(m, flush=True))
    print(json.dumps(res, indent=2))
    return 3 if res["remaining"] else 0


def cmd_status(ws, a):
    from .batch import status

    print(json.dumps(status(_store(a), a.job), indent=2))


def cmd_merge(ws, a):
    """Merge sealed jobs into this workspace (.work/influence/...). Exit 4 = some units have no results yet."""
    from .batch import _jobs, merge

    store = _store(a)
    jobs = [a.job] if a.job else _jobs(store.list())
    jobs.sort(key=lambda j: not j.startswith("baseline"))  # baselines first: influence keeps the job's baseline
    reps = [merge(store, j, ws.stage("influence")) for j in jobs]
    print(json.dumps(reps, indent=2))
    return 0 if all(r["complete"] for r in reps) else 4


def cmd_clean(ws, a):
    from .batch import clean

    if not a.job:
        sys.exit("clean needs --job <id> (deletes its inputs and results from the store)")
    print(json.dumps(clean(_store(a), a.job), indent=2))


def cmd_build_site(ws, a):
    """Store -> site data: pull the submit-time workspace, merge every job, compute neighbors, export, and optionally
    publish one archive. Runs in the notebook (plenty of RAM) or anywhere else."""
    store = _store(a)
    with tempfile.TemporaryDirectory() as tmp:
        files = _workspace_files(ws)
        for name, dest in files.items():
            if f"_workspace/{name}" in store.list("_workspace/"):
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(store.get(f"_workspace/{name}", tmp), dest)
        missing = [n for n, p in files.items() if not p.exists()]
        if missing:
            sys.exit(f"workspace files missing locally and in the store: {missing}; run fetch/genes/contexts")
    rc = cmd_merge(ws, a)
    a.k, a.device = 100, a.device
    cmd_neighbors(ws, a)
    out = Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    a.out, a.k_nb, a.k_out, a.k_in = out, 50, 30, 30
    cmd_export(ws, a)
    if a.publish:
        from . import hub

        bundle = ws.root / SITE_BUNDLE
        with tarfile.open(bundle, "w:gz") as tf:
            tf.add(out, arcname="data")
        hub.push_file_in_parts(bundle, f"{a.publish.rstrip('/')}/{SITE_BUNDLE}")
        print(f"published {bundle.stat().st_size / 1e6:.1f} MB -> {a.publish.rstrip('/')}/{SITE_BUNDLE}")
    return rc


def cmd_pull_site(ws, a):
    """Replace web/public/data with a published site bundle (atomically: the old data stays until the new is ready)."""
    from . import hub

    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        try:
            f = hub.pull_file_or_parts(a.input, tmp)
        except Exception as exc:
            if type(exc).__name__ in ("EntryNotFoundError", "RemoteEntryNotFoundError", "RepositoryNotFoundError"):
                sys.exit(f"Nothing published at {a.input} yet. Run the notebook until its Build cell has uploaded the "
                         "site data (it does so at the end of every session), then pull again.")
            raise
        with tarfile.open(f) as tf:
            tf.extractall(tmp, filter="data")
        new = Path(tmp) / "data"
        if not (new / "meta.json").exists():
            sys.exit("bundle has no data/meta.json")
        old = out.with_name(out.name + ".old")
        if out.exists():
            out.rename(old)
        new.rename(out)
        shutil.rmtree(old, ignore_errors=True)
    meta = json.loads((out / "meta.json").read_text())
    inf = {c["key"]: c["influence"]["sources"] for c in meta["contexts"] if c.get("influence")}
    print(f"site data in {out}: {meta['num_genes']} genes, "
          f"{sum(c['baseline'] for c in meta['contexts'])} baselines, influence {inf}")


# ------------------------------------------------------------------------------------------------ argparse
def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s", datefmt="%H:%M:%S")
    p = argparse.ArgumentParser(prog="bridgeatlas", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--work", type=Path, default=DEFAULT_WORK, help="workspace for cache and intermediates")
    sub = p.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("fetch")
    f.add_argument("--local-model", type=Path, help="use an already-downloaded model bundle dir")
    f.add_argument("--local-gtex", type=Path)
    f.add_argument("--local-hgnc", type=Path)
    sub.add_parser("genes")
    sub.add_parser("contexts")

    def model_args(sp, batch=1):
        sp.add_argument("--device", default="auto", help="auto|cuda|mps|cpu")
        sp.add_argument("--batch-size", type=int, default=batch, help="forward passes per GPU call (halved on OOM)")
        sp.add_argument("--dtype", default="fp32", choices=["fp32", "bf16", "fp16"],
                        help="fp32 recommended: effects can be smaller than half-precision noise")
        sp.add_argument("--folds", type=int, default=7)
        sp.add_argument("--seed", type=int, default=20250101)

    b = sub.add_parser("baseline")
    b.add_argument("--contexts", default="all", help="'all' or comma-separated context keys")
    model_args(b)

    inf = sub.add_parser("influence")
    inf.add_argument("--context", required=True, help="one context key, e.g. whole_blood")
    g = inf.add_mutually_exclusive_group(required=True)
    g.add_argument("--genes", help="comma-separated symbols")
    g.add_argument("--all", action="store_true")
    inf.add_argument("--shard", default="0/1", help="i/n: take every n-th source starting at i")
    model_args(inf)

    nbp = sub.add_parser("neighbors")
    nbp.add_argument("--k", type=int, default=100)
    nbp.add_argument("--device", default="auto")

    e = sub.add_parser("export")
    e.add_argument("--out", type=Path, default=DEFAULT_OUT)
    e.add_argument("--k-nb", type=int, default=50)
    e.add_argument("--k-out", type=int, default=30)
    e.add_argument("--k-in", type=int, default=30)

    for name in ("push", "pull"):
        sp = sub.add_parser(name)
        sp.add_argument("--input", required=True)
        sp.add_argument("--output", required=True)
        if name == "push":
            sp.add_argument("--public", action="store_true",
                            help="create the repo public if it does not exist yet (the website's results repo)")

    rq = sub.add_parser("request", help="run a request code copied from the website")
    rq.add_argument("--code", required=True)
    rq.add_argument("--out", help="result JSON path (default <id>.json)")
    rq.add_argument("--publish", help="hf://datasets/<you>/bridgeatlas-results: public repo the website reads")
    rq.add_argument("--device", default="auto")
    rq.add_argument("--batch-size", type=int, default=7)
    rq.add_argument("--dtype", default="fp32", choices=["fp32", "bf16", "fp16"])
    rid = sub.add_parser("request-id", help="print the result id of a request code")
    rid.add_argument("--code", required=True)

    def store_arg(sp):
        sp.add_argument("--store", help="hf://datasets/<you>/bridgeatlas-jobs, or a local folder")
        sp.add_argument("--job", help="one job id (default: every sealed job)")

    s = sub.add_parser("submit")
    store_arg(s)
    s.add_argument("--kind", required=True, choices=["baseline", "influence"])
    s.add_argument("--contexts", default="all", help="baseline: 'all' or comma-separated context keys")
    s.add_argument("--context", help="influence: one context key, e.g. whole_blood")
    s.add_argument("--genes", help="influence: source genes, in order (default: every observed gene, highest TPM first)")
    s.add_argument("--limit", type=int, help="influence: only the first N source genes")
    s.add_argument("--shard-size", type=int, help="units per shard (default 6 tissues / 40 genes: a few GPU minutes)")
    s.add_argument("--dtype", default="fp32", choices=["fp32", "bf16", "fp16"])
    s.add_argument("--folds", type=int, default=7)
    s.add_argument("--seed", type=int, default=20250101)

    w = sub.add_parser("work")
    store_arg(w)
    w.add_argument("--max-minutes", type=float, default=0, help="stop before starting a shard that would overrun this")
    w.add_argument("--lease-minutes", type=float, default=30)
    w.add_argument("--workdir", type=Path)
    w.add_argument("--device", default="auto")
    w.add_argument("--batch-size", type=int, default=7, help="7 = all passes for one gene in one call")

    for name in ("status", "merge", "clean"):
        store_arg(sub.add_parser(name))

    bs = sub.add_parser("build-site")
    store_arg(bs)
    bs.add_argument("--out", type=Path, default=DEFAULT_OUT)
    bs.add_argument("--publish", help="hf://datasets/<you>/bridgeatlas-data/site: upload the site data archive")
    bs.add_argument("--device", default="auto")

    ps = sub.add_parser("pull-site")
    ps.add_argument("--input", required=True, help=f"hf://datasets/<you>/bridgeatlas-data/site/{SITE_BUNDLE}")
    ps.add_argument("--output", type=Path, default=DEFAULT_OUT)

    a = p.parse_args(argv)
    ws = resources.Workspace(a.work)
    handlers = {
        "fetch": cmd_fetch, "genes": cmd_genes, "contexts": cmd_contexts, "baseline": cmd_baseline,
        "influence": cmd_influence, "neighbors": cmd_neighbors, "export": cmd_export, "push": cmd_push,
        "pull": cmd_pull, "submit": cmd_submit, "work": cmd_work, "status": cmd_status, "merge": cmd_merge,
        "clean": cmd_clean, "build-site": cmd_build_site, "pull-site": cmd_pull_site,
        "request": cmd_request, "request-id": cmd_request_id,
    }
    rc = handlers[a.cmd](ws, a)
    sys.exit(rc if isinstance(rc, int) else 0)


if __name__ == "__main__":
    main()
