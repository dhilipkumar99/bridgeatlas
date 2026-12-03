"""Write the static artifact tree the web app reads.

out/
  meta.json        model + data provenance, contexts, coverage, calibration
  genes.json       search index; row i == model tensor position i
  g/<i>.json       per-gene payload: neighbors, tissue expression, influence
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from . import SCHEMA_VERSION
from .contexts import Contexts
from .influence import ContextRun, load_rows, top_in, top_out


def _r(x: float, digits: int = 4) -> float | None:
    if x is None or not math.isfinite(x):
        return None
    if x == 0:
        return 0.0
    return float(f"{x:.{digits}g}")


def _dump(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, separators=(",", ":"), allow_nan=False))


def export(out: Path, gene_table, ctx: Contexts, nb_idx: np.ndarray, nb_val: np.ndarray,
           calibration: dict, influence_root: Path, provenance: dict,
           k_nb: int = 50, k_out: int = 30, k_in: int = 30, log=print) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "g").mkdir(exist_ok=True)
    n = len(gene_table)

    # ---- search index
    rows = [[r.symbol, r.name, r.ensembl, r.entrez, r.aliases] for r in gene_table.itertuples()]
    _dump(out / "genes.json", {"schema": SCHEMA_VERSION,
                               "fields": ["symbol", "name", "ensembl", "entrez", "aliases"],
                               "rows": rows})

    # ---- per-context baselines (predictability) and influence
    pred = np.full_like(ctx.tpm, np.nan)
    context_meta = []
    influence = {}
    for t, (name, key) in enumerate(zip(ctx.names, ctx.keys)):
        cr = ContextRun(influence_root / key)
        entry = {"key": key, "name": name, "baseline": False, "influence": None}
        if cr.baseline_path.exists():
            z = np.load(cr.baseline_path)
            base = z["base"]
            pred[t] = np.expm1(np.clip(base, 0, None))
            obs = ctx.model_input[t] != -10
            r = np.corrcoef(base[obs], ctx.model_input[t][obs])[0, 1]
            bmeta = json.loads(str(z["meta"]))
            entry.update(baseline=True, recon_pearson_log1p=_r(r), noise_floor=_r(bmeta["noise_floor"], 3))
            sources, effects = load_rows(cr)
            if len(sources):
                observed = int(obs.sum())
                o_idx, o_val = top_out(effects, k_out)
                i_idx, i_val = top_in(sources, effects, k_in)
                floor = max(bmeta["noise_floor"] * 2, 1e-6)
                influence[key] = (sources, o_idx, o_val, i_idx, i_val, floor)
                entry["influence"] = {"sources": int(len(sources)), "observed_genes": observed,
                                      "coverage": _r(len(sources) / observed, 3),
                                      "folds": int(z["fold_of"].max()) + 1}
                log(f"[export] {key}: influence for {len(sources)} sources")
        context_meta.append(entry)

    # ---- per-gene payloads
    source_pos = {key: {int(s): j for j, s in enumerate(v[0])} for key, v in influence.items()}
    for g in range(n):
        payload: dict = {"i": g,
                         "nb": [[int(j), _r(float(c), 3)] for j, c in zip(nb_idx[g, :k_nb], nb_val[g, :k_nb])],
                         "tpm": [_r(float(v), 3) for v in ctx.tpm[:, g]],
                         "pred": [_r(float(v), 3) for v in pred[:, g]],
                         "src": str(ctx.matched_via[g])}
        inf = {}
        for key, (sources, o_idx, o_val, i_idx, i_val, floor) in influence.items():
            block = {"in": [[int(j), _r(float(v))] for j, v in zip(i_idx[g], i_val[g]) if abs(v) > floor and j != g]}
            if g in source_pos[key]:
                p = source_pos[key][g]
                block["out"] = [[int(j), _r(float(v))] for j, v in zip(o_idx[p], o_val[p]) if abs(v) > floor]
            inf[key] = block
        if inf:
            payload["inf"] = inf
        _dump(out / "g" / f"{g}.json", payload)

    resolved = gene_table["resolved_via"].value_counts().to_dict()
    matched = {k: int(v) for k, v in zip(*np.unique(ctx.matched_via, return_counts=True))}
    _dump(out / "meta.json", {
        "schema": SCHEMA_VERSION,
        "num_genes": n,
        "model": provenance.get("model", {}),
        "sources": {k: provenance[k] for k in ("gtex", "hgnc") if k in provenance},
        "contexts": context_meta,
        "neighbors": {"k": k_nb, "metric": "cosine",
                      "space": "masked-position final hidden states, per-tissue centered, concatenated",
                      "contexts": calibration.pop("contexts", []), "null": calibration},
        "gene_resolution": {"hgnc": resolved, "gtex": matched},
    })
    log(f"[export] wrote {n} gene files to {out}")
