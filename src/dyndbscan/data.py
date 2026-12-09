"""Synthetic agent-memory embeddings.

Real memories are text embeddings: unit vectors where related memories form
topics.  We imitate that with "chains": each topic is an arc on a great circle
of the unit sphere (a topic that drifts over time) plus small noise, and a
fraction of memories are unrelated one-off notes (uniform noise on the sphere).
Chains matter because their neighbor graph is thin, so deleting memories can
really cut a topic in two, which is the case deletion support has to get right.
"""
from __future__ import annotations

import numpy as np


def _unit(a: np.ndarray) -> np.ndarray:
    return a / np.linalg.norm(a, axis=-1, keepdims=True)


def make_memories(n: int, dim: int = 64, n_topics: int = 20, noise_frac: float = 0.1,
                  arc: float = 2.5, jitter: float = 0.01, seed: int = 0):
    """Return (X, topic, t): unit vectors, topic id (-1 = one-off note), position on arc."""
    rng = np.random.default_rng(seed)
    n_noise = int(n * noise_frac)
    n_topic = n - n_noise
    sizes = np.full(n_topics, n_topic // n_topics)
    sizes[: n_topic - sizes.sum()] += 1
    Xs, topics, ts = [], [], []
    for c, m in enumerate(sizes):
        a = _unit(rng.standard_normal(dim))
        b = rng.standard_normal(dim)
        b = _unit(b - (b @ a) * a)
        t = rng.uniform(0.0, arc, size=m)
        pts = np.cos(t)[:, None] * a + np.sin(t)[:, None] * b + jitter * rng.standard_normal((m, dim))
        Xs.append(_unit(pts))
        topics.append(np.full(m, c))
        ts.append(t)
    if n_noise:
        Xs.append(_unit(rng.standard_normal((n_noise, dim))))
        topics.append(np.full(n_noise, -1))
        ts.append(np.zeros(n_noise))
    X = np.concatenate(Xs).astype(np.float32)
    topic = np.concatenate(topics)
    t = np.concatenate(ts)
    perm = rng.permutation(len(X))      # arrival order is random
    return X[perm], topic[perm], t[perm]


def default_params(dim: int = 64):
    """eps / min_samples that give clear topics for make_memories defaults."""
    return dict(eps=0.03, min_samples=15)
