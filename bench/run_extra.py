"""Extra experiments, same measurement code as run_bench.py.

1. real: real text embeddings (20 Newsgroups, all-MiniLM-L6-v2, 384-d), two DBSCAN
   settings; add / forget latency with exactness checks, scikit-learn reference,
   and a sliding-window stream.
2. dims: synthetic memories at 64, 128, 384 and 768 dimensions (jitter scaled so
   the geometry is the same), add / forget latency at N = 40,000.

    python scripts/embed_news20.py                       # once, makes data/real/news20_minilm.npz
    PYTHONPATH=src python bench/run_extra.py --out results/bench_extra.json
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_bench as rb  # noqa: E402
from dyndbscan import make_memories  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REAL = os.path.join(ROOT, "data", "real", "news20_minilm.npz")


def configure(dim, eps, minp, data):
    rb.DIM, rb.EPS, rb.MINP = dim, eps, minp
    rb.mk = data


def real(reps, quick):
    d = np.load(REAL)
    X = d["X"][np.random.default_rng(0).permutation(len(d["X"]))]   # random arrival order
    out = {}
    for name, eps, minp in (("main", 0.40, 10), ("dense", 0.45, 10)):
        configure(X.shape[1], eps, minp, lambda N, extra, seed=0, topics=None: X[: N + extra])
        batches = [1, 10, 100] if quick else [1, 10, 100, 1000]
        N = len(X) - max(batches)
        print(f"== real data, setting {name}: eps={eps} min_samples={minp}, N={N}, dim={X.shape[1]}", flush=True)
        ops = rb.bench_ops([N], batches, reps, with_cpu_up_to=0, with_sklearn_up_to=N)
        m = rb.new_model(); m.fit(X[:N])
        lab = m.snapshot()[1]
        stats = dict(clusters=int(m.n_clusters()), noise_frac=float((lab < 0).mean()),
                     largest=int(np.bincount(lab[lab >= 0]).max()))
        print("   ", stats, flush=True)
        # float32 can flip a point lying exactly on the eps boundary; float64 must match scikit-learn
        la, ca, _ = rb.dbscan_cpu(X[:N], eps, minp)
        m64 = rb.DynamicDBSCAN(eps, minp, X.shape[1], device=rb.DEV, dtype=torch.float64, capacity=1 << 15)
        m64.fit(X[:N])
        _, l64, c64 = m64.snapshot()
        stats["float64_vs_sklearn"] = rb.compare(la, ca, l64, c64)
        _, l32, _ = m.snapshot()
        stats["float32_noise_points_differing"] = int(((la < 0) != (l32 < 0)).sum())
        print("    float64 vs sklearn:", stats["float64_vs_sklearn"], "| float32 boundary flips:",
              stats["float32_noise_points_differing"], flush=True)
        W, b, steps = (12000, 200, 5) if quick else (15000, 200, 10)
        win = rb.bench_window(W, b, steps, fallback_frac=0.3)
        out[name] = dict(eps=eps, min_samples=minp, N=N, dim=int(X.shape[1]), stats=stats, ops=ops, window=win)
    return out


def dims(reps, quick):
    N = 10000 if quick else 40000
    batches = [1, 100] if quick else [1, 10, 100, 1000]
    out = {}
    for dim in (64, 128, 384, 768):
        jit = 0.01 * (64 / dim) ** 0.5
        configure(dim, 0.03, 15, lambda n, extra, seed=0, topics=None, dim=dim, jit=jit:
                  make_memories(n + extra, dim=dim, n_topics=topics or max(5, n // 400),
                                noise_frac=rb.NOISE, jitter=jit, seed=seed)[0])
        print(f"== dimension {dim}: N={N}, jitter={jit:.4f}", flush=True)
        out[str(dim)] = rb.bench_ops([N], batches, reps, with_cpu_up_to=0, with_sklearn_up_to=N)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/bench_extra.json")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", choices=["real", "dims"])
    args = ap.parse_args()
    reps = 2 if args.quick else 5
    info = dict(device=rb.DEV, gpu=torch.cuda.get_device_name(0) if rb.DEV == "cuda" else "cpu",
                torch=torch.__version__, embed_model="sentence-transformers/all-MiniLM-L6-v2")
    res = dict(info=info)
    if args.only != "dims":
        res["real"] = real(reps, args.quick)
    if args.only != "real":
        res["dims"] = dims(reps, args.quick)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)
    print("saved", args.out)
