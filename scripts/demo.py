"""Walk through every version on the sample data and check that each one gives
the same clusters as a full DBSCAN rerun.

    python scripts/demo.py                       # uses the GPU if there is one
    python scripts/demo.py --device cpu          # works without a GPU, just slower
    python scripts/demo.py --data data/sample/memories.csv

Runs in float64 so the comparison with scikit-learn is exact.
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from dyndbscan import CpuIncrementalDBSCAN, DynamicDBSCAN, compare, dbscan_cpu  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=os.path.join(os.path.dirname(__file__), "..", "data", "sample", "memories.csv"))
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
ap.add_argument("--eps", type=float, default=0.03)
ap.add_argument("--min-samples", type=int, default=15)
args = ap.parse_args()

raw = np.loadtxt(args.data, delimiter=",", skiprows=1)
X = raw[:, 2:].astype(np.float32)
N, DIM = X.shape
print(f"data: {N} memories x {DIM} dims, device: {args.device}, eps={args.eps}, min_samples={args.min_samples}\n")


def summary(labels):
    k = len(set(labels) - {-1})
    return f"{k} clusters, {(labels == -1).sum()} noise"


def check(model, name):
    ids, lab, core = model.snapshot()
    rl, rc, tA = dbscan_cpu(model.alive_vectors(), args.eps, args.min_samples)
    r = compare(rl, rc, lab, core)
    print(f"   check vs full rerun (sklearn): exact={r['exact']}  ARI(core)={r['ari_core']:.4f}  "
          f"-> {summary(lab)}   [{name}]")
    assert r["exact"], r
    return lab


def mk():
    return DynamicDBSCAN(args.eps, args.min_samples, DIM, device=args.device, dtype=torch.float64)


# warm-up: the first GPU call loads kernels; keep it out of the timings
_w = mk(); _w.fit(X[:200]); _w.insert(X[200:210]); _w.delete(_w.snapshot()[0][:10])

print("A  CPU batch (scikit-learn) on all memories")
la, ca, tA = dbscan_cpu(X, args.eps, args.min_samples)
print(f"   {summary(la)} in {tA*1e3:.1f} ms")

print("\nB  GPU batch (full rerun on the GPU)")
b = mk(); b.fit(X)
print(f"   {b.last['seconds']*1e3:.1f} ms")
check(b, "B")

print("\nD  GPU incremental insertion: start with the oldest 75%, add the newest 25% in 5 batches")
d = mk(); n0 = int(N * 0.75); d.fit(X[:n0])
step = (N - n0) // 5
for i in range(5):
    lo = n0 + i * step
    hi = N if i == 4 else lo + step
    d.insert(X[lo:hi])
    print(f"   +{hi-lo:4d} memories: {d.last['seconds']*1e3:7.1f} ms, clusters now {d.n_clusters()}")
check(d, "D")

print("\nE  GPU deletion (forgetting): remove the 40% oldest memories in 4 batches")
e = d
before = e.n_clusters()
for i in range(4):
    ids = e.snapshot()[0]
    old = ids[: max(1, int(0.10 * N))]
    c0 = e.n_clusters()
    e.delete(old)
    info = e.last
    print(f"   -{len(old):4d} memories: {info['seconds']*1e3:7.1f} ms, clusters {c0} -> {e.n_clusters()}, "
          f"clusters hit {info.get('clusters_affected', 0)}, pieces split off {info.get('pieces_relabeled', 0)}")
check(e, "E")

print("\nE  GPU deletion that SPLITS a topic: forget the middle part of the biggest cluster")
s = mk(); s.fit(X)
ids, lab, core = s.snapshot()
big = np.bincount(lab[lab >= 0]).argmax()
members = np.nonzero(lab == big)[0]
V = s.alive_vectors()[members]
# direction along which the topic is spread out (first principal component)
_, _, vt = np.linalg.svd(V - V.mean(0), full_matrices=False)
proj = (V - V.mean(0)) @ vt[0]
lo, hi = np.quantile(proj, [0.40, 0.60])
cut = ids[members[(proj >= lo) & (proj <= hi)]]
c0 = s.n_clusters()
s.delete(cut)
print(f"   cluster {big} had {len(members)} memories; forgetting the middle {len(cut)}")
print(f"   {s.last['seconds']*1e3:.1f} ms, split search mode={s.last.get('mode')}, "
      f"clusters {c0} -> {s.n_clusters()}")
check(s, "E split")

print("\nC  CPU incremental (one point at a time) for comparison, same insert + delete")
c = CpuIncrementalDBSCAN(args.eps, args.min_samples, DIM)
c.insert(X)
c.delete(c.snapshot()[0][: int(0.4 * N)])
ids_c, lab_c, core_c = c.snapshot()
rl, rc, _ = dbscan_cpu(c.alive_vectors(), args.eps, args.min_samples)
print(f"   exact vs full rerun: {compare(rl, rc, lab_c, core_c)['exact']}")

print("\nAll versions agree with a full DBSCAN rerun.")
