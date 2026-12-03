"""The fold/sign bookkeeping is the part most likely to be silently wrong, so we
check it against a linear model whose true answer is known in closed form:
pred[t] = sum_j W[t, j] * x[j] over visible j  =>  effect[s, t] = W[t, s] * x[s].
"""

import numpy as np
import torch

from bridgeatlas.influence import (
    MASK, ContextRun, Runner, baseline, ensure_baseline, make_folds, run_sources,
    load_rows, top_in, top_out,
)


class Linear(torch.nn.Module):
    def __init__(self, W):
        super().__init__()
        self.W = torch.nn.Parameter(torch.as_tensor(W, dtype=torch.float32), requires_grad=False)

    def _encode_hidden(self, x):
        visible = torch.where(x == MASK, torch.zeros_like(x), x)
        return (visible @ self.W.T).unsqueeze(-1)

    def output_map(self, h):
        return h

    def forward(self, x):
        return self.output_map(self._encode_hidden(x)).squeeze(-1)


def setup(n=40, k=7, seed=1):
    rng = np.random.default_rng(seed)
    W = rng.normal(size=(n, n)).astype(np.float32)
    x = rng.uniform(0.5, 3, size=n).astype(np.float32)
    x[3] = MASK  # an unobserved gene in this context
    return W, x, make_folds(n, k, seed=seed)


def test_folds_partition_and_are_deterministic():
    f1, f2 = make_folds(15165), make_folds(15165)
    assert np.array_equal(f1, f2)
    counts = np.bincount(f1)
    assert len(counts) == 7 and counts.max() - counts.min() <= 1


def test_effects_match_closed_form(tmp_path):
    W, x, fold_of = setup()
    run = Runner(Linear(W), batch_size=3)
    cr = ContextRun(tmp_path / "ctx")
    base = ensure_baseline(cr, run, x, fold_of, {})
    sources = list(range(len(x)))
    run_sources(cr, run, x, fold_of, base, sources, log=lambda m: None)
    got_sources, rows = load_rows(cr)
    assert 3 not in got_sources  # unobserved source is skipped
    hidden = np.load(cr.hidden_path).astype(np.float32)[:, 0]
    np.testing.assert_allclose(hidden, base, rtol=2e-3, atol=2e-3)  # masked-position states
    for s, row in zip(got_sources, rows.astype(np.float32)):
        expected = W[:, s] * x[s]
        expected[s] = 0
        np.testing.assert_allclose(row, expected, rtol=2e-3, atol=2e-3)


def test_baseline_predicts_each_gene_masked():
    W, x, fold_of = setup()
    base = baseline(Runner(Linear(W)), x, fold_of)
    visible = np.where(x == MASK, 0, x)
    for g in range(len(x)):
        same_fold = fold_of == fold_of[g]
        expected = (W[g] * np.where(same_fold, 0, visible)).sum()
        np.testing.assert_allclose(base[g], expected, rtol=1e-5, atol=1e-4)


def test_topk_helpers():
    rows = np.array([[0.0, -5, 1, 2], [3, 0, -4, 0.5]], dtype=np.float16)
    idx, val = top_out(rows, 2)
    assert idx.tolist() == [[1, 3], [2, 0]] and val[0, 0] == -5
    i_idx, i_val = top_in(np.array([10, 20]), rows, 1)
    assert i_idx[:, 0].tolist() == [20, 10, 20, 10]
