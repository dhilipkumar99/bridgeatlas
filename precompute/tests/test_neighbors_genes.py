import numpy as np

from bridgeatlas.genes import build_gene_table
from bridgeatlas.neighbors import ContextualSpace, topk_neighbors


def _write_tissues(tmp_path, blocks):
    paths = []
    for t, h in enumerate(blocks):
        p = tmp_path / f"{t}.npy"
        np.save(p, h.astype(np.float16))
        paths.append(p)
    return paths


def test_topk_excludes_self_and_finds_planted_pairs(tmp_path):
    rng = np.random.default_rng(0)
    blocks = [rng.normal(size=(300, 32)) for _ in range(3)]
    for b in blocks:
        b[1] = b[0] + 0.01 * rng.normal(size=32)  # gene 1 ~ gene 0 in every tissue
    idx, val, cal = topk_neighbors(_write_tissues(tmp_path, blocks), k=5, chunk=64)
    assert (idx != np.arange(300)[:, None]).all()
    assert idx[0, 0] == 1 and idx[1, 0] == 0 and val[0, 0] > 0.99
    assert np.all(np.diff(val, axis=1) <= 1e-6)  # sorted descending
    assert abs(cal["quantiles"]["0.5"]) < 0.05 and cal["dim"] == 96


def test_streamed_cosine_equals_explicit_concatenation(tmp_path):
    """The memory-light accumulation must give exactly the cosine of the centred, concatenated matrix."""
    rng = np.random.default_rng(1)
    blocks = [rng.normal(size=(50, 8)) + 100.0 for _ in range(3)]  # large shared offset must be centred away
    space = ContextualSpace(_write_tissues(tmp_path, blocks))
    cat = np.concatenate([b.astype(np.float16).astype(np.float32) - b.astype(np.float16).astype(np.float32).mean(0)
                          for b in blocks], axis=1)
    cat /= np.linalg.norm(cat, axis=1, keepdims=True)
    got = space.cosine_rows(slice(0, 50), "cpu").numpy()
    np.testing.assert_allclose(got, cat @ cat.T, atol=5e-3)
    a, b = np.arange(10), np.arange(10, 20)
    np.testing.assert_allclose(space.pair_cosines(a, b), (cat[a] * cat[b]).sum(1), atol=5e-3)


def test_gene_resolution_prefers_symbol_then_unique_previous(tmp_path):
    cols = ["hgnc_id", "symbol", "name", "status", "alias_symbol", "prev_symbol", "entrez_id", "ensembl_gene_id"]
    rows = [
        ["HGNC:1", "TP53", "tumor protein p53", "Approved", "p53|LFS1", "", "7157", "ENSG00000141510"],
        ["HGNC:2", "NEWNAME", "renamed gene", "Approved", "", "OLDNAME", "1", "ENSG1"],
        ["HGNC:3", "A", "a", "Approved", "", "AMBIG", "2", "ENSG2"],
        ["HGNC:4", "B", "b", "Approved", "", "AMBIG", "3", "ENSG3"],
    ]
    path = tmp_path / "hgnc.tsv"
    path.write_text("\n".join("\t".join(r) for r in [cols, *rows]) + "\n")
    t = build_gene_table(["TP53", "OLDNAME", "AMBIG", "NOPE"], path)
    assert t.loc[0, "ensembl"] == "ENSG00000141510" and "p53" in t.loc[0, "aliases"]
    assert t.loc[1, "resolved_via"] == "previous" and t.loc[1, "ensembl"] == "ENSG1"
    assert t.loc[2, "resolved_via"] == "unresolved"  # ambiguous previous symbol is not guessed
    assert t.loc[3, "resolved_via"] == "unresolved"
