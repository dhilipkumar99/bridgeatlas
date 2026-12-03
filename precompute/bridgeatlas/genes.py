"""Gene table: the model vocabulary annotated with HGNC identifiers.

Row i of the table is tensor position i of the model. That index is the primary
key everywhere downstream (artifact filenames, neighbor lists, influence lists).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

COLUMNS = ["symbol", "name", "ensembl", "entrez", "hgnc", "aliases", "resolved_via"]


def _split(cell) -> list[str]:
    if not isinstance(cell, str) or not cell:
        return []
    return [s for s in cell.split("|") if s]


def build_gene_table(vocab: list[str], hgnc_path: Path) -> pd.DataFrame:
    hgnc = pd.read_csv(hgnc_path, sep="\t", dtype=str, low_memory=False)
    hgnc = hgnc[hgnc["status"] == "Approved"].reset_index(drop=True)

    by_symbol = {s: i for i, s in enumerate(hgnc["symbol"])}

    def unique_index(column: str) -> dict[str, int]:
        """Map each previous/alias symbol to an HGNC row only when unambiguous."""
        seen: dict[str, int] = {}
        clash: set[str] = set()
        for i, cell in enumerate(hgnc[column]):
            for s in _split(cell):
                if s in seen and seen[s] != i:
                    clash.add(s)
                seen.setdefault(s, i)
        return {s: i for s, i in seen.items() if s not in clash}

    by_prev = unique_index("prev_symbol")
    by_alias = unique_index("alias_symbol")

    rows = []
    for symbol in vocab:
        via, hit = "unresolved", None
        for label, index in (("symbol", by_symbol), ("previous", by_prev), ("alias", by_alias)):
            if symbol in index:
                via, hit = label, index[symbol]
                break
        if hit is None:
            rows.append([symbol, "", "", "", "", "", via])
            continue
        r = hgnc.iloc[hit]
        aliases = sorted(set(_split(r["alias_symbol"]) + _split(r["prev_symbol"]) + [r["symbol"]]) - {symbol})
        entrez = r["entrez_id"] if isinstance(r["entrez_id"], str) else ""
        rows.append([
            symbol, r["name"], r["ensembl_gene_id"] if isinstance(r["ensembl_gene_id"], str) else "",
            entrez.split(".")[0], r["hgnc_id"], "|".join(aliases), via,
        ])
    table = pd.DataFrame(rows, columns=COLUMNS)
    table.index.name = "idx"
    return table


def write_gene_table(table: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path)


def read_gene_table(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, index_col="idx", dtype=str, keep_default_na=False)
