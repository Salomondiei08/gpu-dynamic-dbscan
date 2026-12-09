"""Version A (CPU batch, scikit-learn) and the exactness check used everywhere."""
from __future__ import annotations

import time

import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.metrics import adjusted_rand_score


def dbscan_cpu(X: np.ndarray, eps: float, min_samples: int):
    """Version A.  Returns (labels, core_mask, seconds).  Distances in float64."""
    X = np.asarray(X, dtype=np.float64)
    t0 = time.perf_counter()
    m = DBSCAN(eps=eps, min_samples=min_samples, metric="cosine", algorithm="brute", n_jobs=-1).fit(X)
    dt = time.perf_counter() - t0
    core = np.zeros(len(X), dtype=bool)
    core[m.core_sample_indices_] = True
    return m.labels_, core, dt


def compare(ref_labels, ref_core, labels, core) -> dict:
    """How close is a result to the reference?

    DBSCAN is only unique up to border points that touch two clusters, so the
    exactness criterion is: same core points, same partition of the core
    points (ARI on cores == 1), same noise points.  ARI on all points is also
    reported.
    """
    ref_labels, labels = np.asarray(ref_labels), np.asarray(labels)
    ref_core, core = np.asarray(ref_core, bool), np.asarray(core, bool)
    core_equal = bool(np.array_equal(ref_core, core))
    noise_equal = bool(np.array_equal(ref_labels == -1, labels == -1))
    if core_equal and ref_core.any():
        ari_core = float(adjusted_rand_score(ref_labels[ref_core], labels[core]))
    else:
        ari_core = 1.0 if core_equal else 0.0
    ari_all = float(adjusted_rand_score(ref_labels, labels)) if len(labels) else 1.0
    return dict(core_equal=core_equal, noise_equal=noise_equal, ari_core=ari_core,
                ari_all=ari_all, exact=bool(core_equal and noise_equal and ari_core == 1.0))
