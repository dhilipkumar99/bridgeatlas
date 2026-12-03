"""On-demand model runs requested from the website.

The site cannot start Colab itself (Colab only runs code after a signed-in person presses Run), so the round trip is:

  site  -> request code (copy) -> notebooks/bridgeatlas_request.ipynb on a free Colab GPU -> this module
  this module -> results/<id>.json in a PUBLIC Hugging Face dataset repo -> the site polls and renders it

`<id>` is derived from what is computed (tissue + sorted genes + method version), never from who asked, so the site
can compute it in the browser before the result exists, and a result computed once is served to every later visitor.
The JS twin of `request_id` / `decode` lives in web/src/compute.ts; tests/test_request.py pins both to fixed values.
"""
from __future__ import annotations

import base64
import hashlib
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

METHOD = "v1"           # bump when the computation changes: old results then stop matching new requests
MAX_GENES = 60          # ~8 passes per gene: keeps a request to minutes on a free T4
TOP_OUT = 30            # effects listed per source gene
TOP_AGG = 40            # genes listed in the combined view
MIN_EFFECT = 1e-3       # Δ log1p TPM below this is never listed, even when the measured noise floor is 0 (batch size 1)


def request_id(context: str, genes: list[str]) -> str:
    canonical = f"{METHOD}|{context}|{','.join(sorted(set(genes)))}"
    return hashlib.sha256(canonical.encode()).hexdigest()[:16]


def encode(context: str, genes: list[str], label: str = "") -> str:
    raw = json.dumps({"v": 1, "context": context, "genes": genes, "label": label}, separators=(",", ":"))
    return base64.urlsafe_b64encode(raw.encode()).decode().rstrip("=")


def decode(code: str) -> dict:
    """The site's request code (base64url JSON). Also accepts the readable form `whole_blood:STAT1,IRF1`."""
    code = code.strip()
    if not code:
        raise ValueError("empty request: paste the request code from the BridgeAtlas page")
    if ":" in code and "{" not in code:
        context, genes = code.split(":", 1)
        req = {"v": 1, "context": context.strip(), "genes": [g.strip() for g in genes.split(",") if g.strip()], "label": ""}
    else:
        try:
            req = json.loads(base64.urlsafe_b64decode(code + "=" * (-len(code) % 4)))
        except Exception as exc:
            raise ValueError("this is not a BridgeAtlas request code (copy it again with the Copy button)") from exc
    if req.get("v") != 1 or not isinstance(req.get("genes"), list) or not req.get("context"):
        raise ValueError(f"unsupported request: {req}")
    genes = list(dict.fromkeys(str(g) for g in req["genes"]))  # dedupe, keep order
    if not 1 <= len(genes) <= MAX_GENES:
        raise ValueError(f"a request takes 1 to {MAX_GENES} genes, got {len(genes)}")
    return {"context": str(req["context"]), "genes": genes, "label": str(req.get("label", ""))[:200]}


def _device_name(device: str) -> str:
    if device.startswith("cuda"):
        import torch

        return torch.cuda.get_device_name(0)
    return device if device != "cpu" else f"cpu ({platform.machine()})"


def summarize(req: dict, symbols: list[str], context_name: str, x: np.ndarray, rows: dict[int, np.ndarray],
              noise: float, skipped: list[str]) -> dict:
    """Turn effect rows (one per source gene, length = vocabulary) into the compact JSON the site renders."""
    floor = max(2 * noise, MIN_EFFECT)
    members = [symbols.index(g) for g in req["genes"] if g in symbols]
    member_set = set(members)
    sources = []
    for s, row in rows.items():
        r = row.astype(np.float32)
        order = np.argsort(-np.abs(r))[: TOP_OUT * 2]
        out = [[int(j), round(float(r[j]), 5)] for j in order if j != s and abs(r[j]) >= floor][:TOP_OUT]
        sources.append({"gene": symbols[s], "i": s, "tpm": round(float(np.expm1(max(x[s], 0))), 3), "out": out})
    within = sorted(([s, t, round(float(rows[s][t]), 5)] for s in rows for t in members
                     if t != s and abs(float(rows[s][t])) >= floor), key=lambda e: -abs(e[2]))[:60]
    combined = []
    if len(rows) > 1:
        mat = np.stack([rows[s].astype(np.float32) for s in rows])
        total = mat.sum(0)
        hits = (np.abs(mat) >= floor).sum(0)
        total[list(member_set)] = 0
        for j in np.argsort(-np.abs(total))[:TOP_AGG]:
            if hits[j] and abs(total[j]) >= floor:
                combined.append([int(j), round(float(total[j]), 5), int(hits[j])])
    return {"min_effect": round(floor, 6), "sources": sources, "within": within, "combined": combined, "skipped": skipped}


def run_request(ws, code: str, device: str = "auto", batch_size: int = 7, dtype: str = "fp32", log=print) -> dict:
    """Prepare inputs if needed (first run on a fresh Colab: ~2 min of downloads), run the model, return the result."""
    from . import resources
    from .cli import _runner, pick_device, prepare
    from .influence import ContextRun, ensure_baseline, make_folds, run_sources

    req = decode(code)
    gene_table, ctx = prepare(ws)
    if req["context"] not in ctx.keys:
        raise ValueError(f"unknown tissue {req['context']!r}")
    t = ctx.keys.index(req["context"])
    symbols = list(gene_table["symbol"])
    unknown = [g for g in req["genes"] if g not in symbols]
    if unknown:
        raise ValueError(f"not in the model vocabulary: {unknown}")
    x = ctx.model_input[t]
    idx = [symbols.index(g) for g in req["genes"]]
    skipped = [symbols[s] for s in idx if x[s] < 0]  # not measured in this tissue: nothing to mask
    run_idx = [s for s in idx if x[s] >= 0]
    rid = request_id(req["context"], req["genes"])
    log(f"[request {rid}] {ctx.names[t]}: {len(run_idx)} genes"
        + (f" ({len(skipped)} not measured in this tissue: {', '.join(skipped)})" if skipped else ""))

    device = pick_device(device)
    run = _runner(ws, device, batch_size, dtype)
    folds, seed = 7, 20250101
    fold_of = make_folds(x.shape[0], folds, seed)
    cr = ContextRun(ws.stage("influence") / req["context"])
    t0 = time.time()
    base = ensure_baseline(cr, run, x, fold_of, {"context": ctx.names[t], "folds": folds, "seed": seed, "dtype": dtype})
    run_sources(cr, run, x, fold_of, base, run_idx, log=log)
    noise = float(json.loads(str(np.load(cr.baseline_path)["meta"]))["noise_floor"])
    rows = {s: np.load(cr.row_path(s)) for s in run_idx}

    result = {
        "schema": 1, "id": rid, "method": METHOD,
        "request": {"context": req["context"], "context_name": ctx.names[t], "genes": req["genes"], "label": req["label"]},
        "computed": {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "device": _device_name(device),
                     "seconds": round(time.time() - t0, 1), "dtype": dtype, "folds": folds, "seed": seed,
                     "model_sha256": resources.MODEL_SHA256},
        "noise_floor": noise,
        **summarize(req, symbols, ctx.names[t], x, rows, noise, skipped),
    }
    return result


def write_result(result: dict, out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, separators=(",", ":")))
    return out
