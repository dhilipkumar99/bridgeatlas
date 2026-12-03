"""The free-GPU job system must survive what free notebooks do: die mid-shard, die silently, run two at once. And the
merged numbers must be exactly what a single uninterrupted local run produces (closed-form linear model, as in
test_influence)."""

import threading

import numpy as np
import pytest

from bridgeatlas.batch import LocalStore, _claim, clean, merge, status, submit, work
from bridgeatlas.influence import MASK, ContextRun, Runner, baseline, load_rows, make_folds

from test_influence import Linear

N = 40


class _Stop:
    """Pretends the platform asks us to stop after `after` checks (a Colab cut-off / SIGTERM)."""

    def __init__(self, after: int | None = None):
        self.after, self.n = after, 0

    @property
    def stop_requested(self) -> bool:
        self.n += 1
        return self.after is not None and self.n > self.after


def _setup():
    rng = np.random.default_rng(3)
    W = rng.normal(size=(N, N)).astype(np.float32)
    X = rng.uniform(0.5, 3, size=(3, N)).astype(np.float32)
    X[0, 5] = MASK  # unobserved in context 0: never a source
    return W, X, make_folds(N, 7, seed=1)


def _factory(W):
    return lambda dtype: Runner(Linear(W), batch_size=7, dtype=dtype)


def test_jobs_survive_cutoffs_parallel_workers_and_merge_exactly(tmp_path):
    W, X, fold_of = _setup()
    store = LocalStore(tmp_path / "store")
    model = {"sha256": "test"}
    ctx = ["ctx_a", "ctx_b", "ctx_c"]
    bjob = submit(store, "baseline", ctx, X, fold_of, model, shard_size=2)
    ijob = submit(store, "influence", ["ctx_a"], X[[0]], fold_of, model, units=list(range(N)), shard_size=7)
    assert submit(store, "influence", ["ctx_a"], X[[0]], fold_of, model, units=list(range(N)), shard_size=7) == ijob
    st = {s["job"]: s for s in status(store)}
    assert st[bjob]["shards"] == 2 and st[ijob]["shards"] == 6  # 39 observed sources / 7

    # session 1 is cut off mid-shard: that shard is released, nothing half-done is recorded
    r1 = work(store, _factory(W), stop=_Stop(after=4), workdir=tmp_path / "w1", worker="s1", log_fn=lambda m: None)
    assert r1["stopped"] and sum(r1["remaining"].values()) >= 6
    # two notebooks at once (Kaggle + Colab): every shard is processed exactly once
    out = []
    ts = [threading.Thread(target=lambda w=w: out.append(
        work(store, _factory(W), stop=_Stop(), workdir=tmp_path / w, worker=w, log_fn=lambda m: None)))
        for w in ("kaggle", "colab")]
    [t.start() for t in ts]
    [t.join() for t in ts]
    done = r1["shards_done"] + [s for r in out for s in r["shards_done"]]
    assert sorted(done) == sorted(set(done)) and len(done) == 8
    assert all(s["done"] == s["shards"] for s in status(store)) and not store.list(f"{ijob}/leases/")

    root = tmp_path / "influence"
    assert merge(store, bjob, root)["complete"]
    rep = merge(store, ijob, root)
    assert rep["complete"] and rep["merged"] == N - 1
    # baselines identical to a direct local run, for every context
    for t, key in enumerate(ctx):
        z = np.load(root / key / "_baseline.npz")
        np.testing.assert_allclose(z["base"], baseline(Runner(Linear(W)), X[t], fold_of), rtol=1e-5, atol=1e-4)
        assert np.load(root / key / "_hidden.npy").shape == (N, 1)
    # effects identical to the closed form, read back through the same loader `export` uses
    sources, rows = load_rows(ContextRun(root / "ctx_a"))
    assert 5 not in sources and len(sources) == N - 1
    for s, row in zip(sources, rows.astype(np.float32)):
        expected = W[:, s] * X[0, s]
        expected[s] = 0
        np.testing.assert_allclose(row, expected, rtol=2e-3, atol=2e-3)

    assert clean(store, ijob)["deleted_files"] > 0 and not store.list(f"{ijob}/")


def test_expired_lease_is_reclaimed_and_poison_shard_does_not_block(tmp_path):
    W, X, fold_of = _setup()
    store = LocalStore(tmp_path / "store")
    job = submit(store, "influence", ["ctx_b"], X[[1]], fold_of, {}, units=list(range(10)), shard_size=5)
    # a notebook claims a shard and dies without a word (no stop signal, lease never released)
    claim = _claim(store, None, "dead", lease_minutes=-1, max_attempts=3, meta_cache={})
    assert claim and status(store, job)[0]["running"] == 0  # already expired: available again
    r = work(store, _factory(W), stop=_Stop(), workdir=tmp_path / "w", log_fn=lambda m: None)
    assert len(r["shards_done"]) == 2 and not r["remaining"]
    assert merge(store, job, tmp_path / "m")["complete"]
    # a shard that kills its notebook every time is reported, not retried forever
    poison = submit(store, "influence", ["ctx_c"], X[[2]], fold_of, {}, units=[0, 1], job="poison")
    for _ in range(3):
        assert _claim(store, ["poison"], "crash", lease_minutes=-1, max_attempts=3, meta_cache={})
    assert status(store, poison)[0]["failed"] == ["shard_00000"]
    assert work(store, _factory(W), jobs=["poison"], stop=_Stop(), workdir=tmp_path / "w2", log_fn=lambda m: None)["shards_done"] == []
    rep = merge(store, poison, tmp_path / "m2")
    assert not rep["complete"] and rep["missing"] == 2 and rep["failed_shards"] == ["shard_00000"]


def test_influence_job_rejects_multiple_contexts_and_skips_unobserved_sources(tmp_path):
    _, X, fold_of = _setup()
    store = LocalStore(tmp_path / "s")
    with pytest.raises(ValueError):
        submit(store, "influence", ["a", "b"], X[:2], fold_of, {}, units=[0])
    job = submit(store, "influence", ["ctx_a"], X[[0]], fold_of, {}, units=[4, 5, 6])
    assert status(store, job)[0]["shards"] == 1
    import json
    meta = json.loads((store.root / job / "job.json").read_text())
    assert meta["units"] == [4, 6]
