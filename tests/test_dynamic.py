"""Correctness tests: every incremental result must equal a full DBSCAN rerun.

Exactness criterion (see baselines.compare): same core points, same partition
of the core points, same noise points.  Tests use float64 so that no pair of
points can flip across the eps boundary because of rounding.
"""
import numpy as np
import pytest
import torch

from dyndbscan import (CpuIncrementalDBSCAN, DynamicDBSCAN, compare, dbscan_cpu,
                       make_memories)

DEV = "cuda" if torch.cuda.is_available() else "cpu"
EPS, MINP, DIM = 0.03, 15, 32


def data(n, seed=0, **kw):
    X, topic, t = make_memories(n, dim=DIM, n_topics=kw.pop("n_topics", 6), seed=seed, **kw)
    return X


def check(model, label=""):
    ids, lab, core = model.snapshot()
    X = model.alive_vectors()
    rl, rc, _ = dbscan_cpu(X, EPS, MINP)
    res = compare(rl, rc, lab, core)
    assert res["exact"], f"{label}: {res}"
    return res


def new_gpu(**kw):
    return DynamicDBSCAN(EPS, MINP, DIM, device=DEV, dtype=torch.float64, capacity=64, **kw)


MODES = ["seeded", "rebuild", "auto"]


def test_auto_picks_seeded_when_thresholds_allow():
    X = data(2000, seed=4, noise_frac=0.05, n_topics=2)
    m = new_gpu(delete_mode="auto", auto_min_cores=1, auto_seed_frac=1.0)
    m.fit(X)
    ids, _, _ = m.snapshot()
    m.delete(ids[:5])
    assert m.last.get("mode") in ("seeded", None)   # None when no cluster was affected
    check(m, "auto -> seeded")
    m2 = new_gpu(delete_mode="auto", auto_min_cores=10**9)
    m2.fit(X); m2.delete(ids[:5])
    assert m2.last.get("mode") in ("rebuild", None)
    check(m2, "auto -> rebuild")


def test_batch_gpu_matches_sklearn():
    X = data(1500)
    m = new_gpu()
    m.fit(X)
    check(m, "fit")


def test_insert_batches_match_rerun():
    X = data(2400, seed=1)
    m = new_gpu()
    m.fit(X[:400])
    for i in range(400, 2400, 200):
        m.insert(X[i : i + 200])
        check(m, f"insert up to {i + 200}")


def test_insert_single_points_match_rerun():
    X = data(700, seed=2)
    m = new_gpu()
    m.fit(X[:300])
    for i in range(300, 340):
        m.insert(X[i])
    check(m, "single inserts")


@pytest.mark.parametrize("mode", MODES)
def test_delete_matches_rerun_and_splits_clusters(mode):
    X = data(2000, seed=3, noise_frac=0.05)
    m = new_gpu(delete_mode=mode)
    m.fit(X)
    rng = np.random.default_rng(0)
    splits = 0
    for step in range(12):
        before = m.n_clusters()
        ids, _, _ = m.snapshot()
        victims = rng.choice(ids, size=int(0.12 * len(ids)), replace=False)
        m.delete(victims)
        check(m, f"delete step {step}")
        if m.n_clusters() > before:
            splits += 1
    assert splits >= 1, "test never exercised a cluster split"


@pytest.mark.parametrize("mode", MODES)
def test_mixed_stream_many_seeds(mode):
    for seed in range(4):
        X = data(1800, seed=10 + seed)
        rng = np.random.default_rng(seed)
        m = new_gpu(delete_mode=mode)
        m.fit(X[:500])
        pos = 500
        for step in range(10):
            if rng.random() < 0.5 and pos < len(X):
                k = int(rng.integers(1, 150))
                m.insert(X[pos : pos + k])
                pos += k
            else:
                ids, _, _ = m.snapshot()
                k = int(rng.integers(1, max(2, len(ids) // 5)))
                m.delete(rng.choice(ids, size=k, replace=False))
            check(m, f"seed {seed} step {step}")


def test_delete_everything_then_insert():
    X = data(600, seed=5)
    m = new_gpu()
    ids = m.fit(X[:300]).cpu().numpy()
    m.delete(ids)
    assert m.n_alive == 0
    m.insert(X[300:])
    check(m, "after delete all")


def test_delete_unknown_id_raises():
    m = new_gpu()
    ids = m.fit(data(200)).cpu().numpy()
    m.delete(ids[:5])
    with pytest.raises(KeyError):
        m.delete(ids[:1])


def test_compaction_keeps_result():
    X = data(2500, seed=6)
    m = new_gpu()
    m.fit(X[:2000])
    ids, _, _ = m.snapshot()
    m.delete(ids[:1500])             # 75% dead slots
    m.insert(X[2000:2100])           # triggers compaction
    assert m.n == m.n_alive
    check(m, "after compaction")


def test_fallback_gives_same_clusters():
    X = data(1600, seed=7)
    m = new_gpu(fallback_frac=0.05)
    m.fit(X[:800])
    m.insert(X[800:1200])            # 50% of memory -> fallback
    assert m.last["fallback"]
    check(m, "insert fallback")
    ids, _, _ = m.snapshot()
    m.delete(ids[::2])               # half of memory -> fallback
    check(m, "delete fallback")


def test_cpu_incremental_matches_rerun():
    X = data(900, seed=8, noise_frac=0.05)
    c = CpuIncrementalDBSCAN(EPS, MINP, DIM, capacity=64)   # forces buffer growth
    c.insert(X[:300])
    c.insert(X[300:600])
    rng = np.random.default_rng(1)
    ids, _, _ = c.snapshot()
    c.delete(rng.choice(ids, size=150, replace=False))
    c.insert(X[600:700])
    ids, lab, core = c.snapshot()
    rl, rc, _ = dbscan_cpu(c.alive_vectors(), EPS, MINP)
    assert compare(rl, rc, lab, core)["exact"]


def test_gpu_equals_cpu_incremental_after_same_operations():
    X = data(1200, seed=9, noise_frac=0.05)
    g = new_gpu()
    c = CpuIncrementalDBSCAN(EPS, MINP, DIM, capacity=64)
    g.fit(X[:500]); c.insert(X[:500])
    rng = np.random.default_rng(2)
    ids, _, _ = g.snapshot()
    victims = rng.choice(ids, size=200, replace=False)
    g.delete(victims); c.delete(victims)
    g.insert(X[500:800]); c.insert(X[500:800])
    gi, gl, gc = g.snapshot()
    ci, cl, cc = c.snapshot()
    assert np.array_equal(gi, ci)
    assert compare(cl, cc, gl, gc)["exact"]
