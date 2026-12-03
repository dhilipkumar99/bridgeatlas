"""Expression contexts: GTEx v8 per-tissue median TPM in canonical model order.

The masking experiments need a realistic transcriptome for the model to condition
on. A tissue median profile is a defensible, public, reproducible choice. Genes
absent from GTEx (GENCODE v26) after Ensembl and symbol matching are given the
explicit mask token, which the model treats as "unobserved", never as zero.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

MASK = -10.0


@dataclass
class Contexts:
    names: list[str]
    keys: list[str]
    tpm: np.ndarray        # (tissues, genes) float32, NaN where unobserved
    model_input: np.ndarray  # (tissues, genes) float32 log1p(TPM) or MASK
    matched_via: np.ndarray  # (genes,) str: ensembl | symbol | missing


def context_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def build_contexts(gene_table: pd.DataFrame, gtex_path: Path) -> Contexts:
    gtex = pd.read_csv(gtex_path, sep="\t", skiprows=2)
    tissues = [c for c in gtex.columns if c not in ("Name", "Description")]
    gtex["ensembl"] = gtex["Name"].str.split(".").str[0]
    # PAR_Y rows share an Ensembl stem with their X copy; summing is the
    # gene-level aggregation consistent with TPM additivity.
    by_ens = gtex.groupby("ensembl")[tissues].sum()
    by_sym = gtex.groupby("Description")[tissues].sum()

    n = len(gene_table)
    tpm = np.full((len(tissues), n), np.nan, dtype=np.float32)
    via = np.full(n, "missing", dtype=object)
    for i, (symbol, ens) in enumerate(zip(gene_table["symbol"], gene_table["ensembl"])):
        if ens and ens in by_ens.index:
            tpm[:, i] = by_ens.loc[ens].to_numpy(np.float32)
            via[i] = "ensembl"
        elif symbol in by_sym.index:
            tpm[:, i] = by_sym.loc[symbol].to_numpy(np.float32)
            via[i] = "symbol"
    model_input = np.where(np.isnan(tpm), MASK, np.log1p(np.nan_to_num(tpm))).astype(np.float32)
    return Contexts(tissues, [context_key(t) for t in tissues], tpm, model_input, via.astype(str))


def save_contexts(ctx: Contexts, path: Path) -> None:
    np.savez_compressed(path, names=np.array(ctx.names), keys=np.array(ctx.keys),
                        tpm=ctx.tpm, model_input=ctx.model_input, matched_via=ctx.matched_via)


def load_contexts(path: Path) -> Contexts:
    z = np.load(path, allow_pickle=False)
    return Contexts(list(z["names"]), list(z["keys"]), z["tpm"], z["model_input"], z["matched_via"])
