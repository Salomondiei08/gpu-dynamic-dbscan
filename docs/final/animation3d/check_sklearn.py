# python check_sklearn.py  -> compares the three states in check_data.json with scikit-learn DBSCAN (cosine)
import json, sys, os
import numpy as np
from sklearn.cluster import DBSCAN
d = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "check_data.json")))
P = np.array(d["P"]); ok = True
for name, s in d["states"].items():
    alive = np.array(s["alive"]); idx = np.where(alive)[0]
    m = DBSCAN(eps=d["eps"] + 1e-9, min_samples=d["minPts"], metric="cosine").fit(P[idx])
    core = np.zeros(len(idx), bool); core[m.core_sample_indices_] = True
    ours_core = np.array(s["core"])[idx]; ours = np.array(s["label"])[idx]; ref = m.labels_
    same_core = (core == ours_core).all()
    pairs = set(zip(ref[core], ours[core])); bij = len(pairs) == len(set(ref[core])) == len(set(ours[core]))
    noise = ((ref == -1) == (ours == -1)).all()
    print(f"{name:13s} points {len(idx)} clusters ours {len(set(ours[ours>=0]))} sklearn {len(set(ref[ref>=0]))} "
          f"cores equal {same_core} core partition equal {bij} noise equal {noise}")
    ok &= same_core and bij and noise
print("ALL MATCH" if ok else "MISMATCH"); sys.exit(0 if ok else 1)
