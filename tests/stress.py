"""Randomized stress run (not part of pytest).  Usage:
    PYTHONPATH=src python tests/stress.py [runs] [--break]

Applies random insert/delete batches, compares with scikit-learn after every
step (float64) and counts how many hard events were covered: cluster merges,
cluster splits, clusters vanishing, points turning noise.  --break injects a
deliberate bug into the border step to show that the checker catches it.
"""
import sys

import numpy as np
import torch

from dyndbscan import DynamicDBSCAN, compare, dbscan_cpu, make_memories
import dyndbscan.gpu as G

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def run(seed, eps, minp, dim, topics, noise_frac, n=1600, mode="seeded"):
    X, _, _ = make_memories(n, dim=dim, n_topics=topics, noise_frac=noise_frac, seed=seed)
    rng = np.random.default_rng(seed)
    m = DynamicDBSCAN(eps, minp, dim, device=DEV, dtype=torch.float64, capacity=64, delete_mode=mode)
    m.fit(X[:400])
    pos, ev = 400, dict(merge=0, split=0, vanish=0, to_noise=0, ok=0, bad=0)
    for step in range(14):
        c0 = m.n_clusters()
        if rng.random() < 0.45 and pos < len(X):
            k = int(rng.integers(1, 250))
            m.insert(X[pos : pos + k]); pos += k
        else:
            ids, _, _ = m.snapshot()
            k = int(rng.integers(1, max(2, len(ids) // 3)))
            m.delete(rng.choice(ids, size=k, replace=False))
        c1 = m.n_clusters()
        ids1, lab, core = m.snapshot()
        ref_l, ref_c, _ = dbscan_cpu(m.alive_vectors(), eps, minp)
        r = compare(ref_l, ref_c, lab, core)
        ev["ok" if r["exact"] else "bad"] += 1
        ev["merge"] += int(m.last["op"] == "insert" and c1 < c0)
        ev["split"] += int(m.last["op"] == "delete" and c1 > c0)
        ev["vanish"] += int(m.last["op"] == "delete" and c1 < c0)
        ev["to_noise"] += int(((lab == -1).sum() > 0))
        if not r["exact"]:
            print("MISMATCH", seed, eps, minp, step, m.last["op"], r)
    return ev


if __name__ == "__main__":
    runs = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 20
    if "--break" in sys.argv:
        # deliberate bug: border points never get a label after deletion
        G.DynamicDBSCAN._assign_border = lambda self, idx: self.label.__setitem__(idx, -1)
    tot = dict(merge=0, split=0, vanish=0, to_noise=0, ok=0, bad=0)
    configs = [(0.03, 15, 32, 6, 0.05), (0.03, 8, 32, 8, 0.1), (0.04, 20, 48, 5, 0.0), (0.025, 10, 24, 10, 0.2)]
    for s in range(runs):
        eps, minp, dim, topics, nf = configs[s % len(configs)]
        ev = run(s, eps, minp, dim, topics, nf, mode="rebuild" if "--rebuild" in sys.argv else "seeded")
        for k in tot:
            tot[k] += ev[k]
    print("steps checked:", tot["ok"] + tot["bad"], " exact:", tot["ok"], " MISMATCHES:", tot["bad"])
    print("coverage: cluster-count drops on insert (merges):", tot["merge"],
          "| splits on delete:", tot["split"], "| clusters vanished on delete:", tot["vanish"])
