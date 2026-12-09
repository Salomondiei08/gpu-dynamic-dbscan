"""Write the sample memory file used by scripts/demo.py.

    python scripts/make_sample_data.py            # data/sample/memories.csv
    python scripts/make_sample_data.py --n 20000 --out data/big.csv

CSV columns: id, topic, v0 ... v{dim-1}.  topic is the generating topic
(-1 = one-off note) and is only for information; the algorithms ignore it.
Vectors are unit length.  The id column is the arrival order (oldest = 0).
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from dyndbscan import make_memories  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=2000)
ap.add_argument("--dim", type=int, default=64)
ap.add_argument("--topics", type=int, default=8)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "data", "sample", "memories.csv"))
args = ap.parse_args()

X, topic, _ = make_memories(args.n, dim=args.dim, n_topics=args.topics, noise_frac=0.1, seed=args.seed)
os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
header = "id,topic," + ",".join(f"v{i}" for i in range(args.dim))
rows = np.column_stack([np.arange(len(X)), topic, X])
fmt = ["%d", "%d"] + ["%.6f"] * args.dim
np.savetxt(args.out, rows, delimiter=",", header=header, comments="", fmt=fmt)
print(f"wrote {args.out}: {len(X)} memories x {args.dim} dims")
