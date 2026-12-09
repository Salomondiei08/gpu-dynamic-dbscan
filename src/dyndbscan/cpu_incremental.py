"""Version C: CPU incremental DBSCAN, one point at a time (Ester et al., 1998 style).

Reference implementation used for correctness checks and as the CPU baseline
in the benchmarks.  Insert and delete follow the paper's idea: only the
neighborhood of the changed point is looked at, and only affected clusters are
touched.  Neighbor searches are brute force (numpy matrix-vector products).
"""
from __future__ import annotations

import time

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


class CpuIncrementalDBSCAN:
    def __init__(self, eps: float, min_samples: int, dim: int, capacity: int = 1024):
        self.eps, self.min_samples, self.dim = float(eps), int(min_samples), int(dim)
        self.cap = capacity
        self.X = np.zeros((capacity, dim), dtype=np.float64)
        self.alive = np.zeros(capacity, dtype=bool)
        self.core = np.zeros(capacity, dtype=bool)
        self.count = np.zeros(capacity, dtype=np.int64)
        self.label = np.full(capacity, -1, dtype=np.int64)
        self.ext = np.zeros(capacity, dtype=np.int64)
        self.n = 0
        self.next_ext = 0
        self.next_label = 0
        self.last: dict = {}

    def _grow(self):
        c = self.cap * 2
        for name, fill in (("X", 0), ("alive", False), ("core", False), ("count", 0), ("label", -1), ("ext", 0)):
            old = getattr(self, name)
            new = np.full((c,) + old.shape[1:], fill, dtype=old.dtype)
            new[: self.cap] = old
            setattr(self, name, new)
        self.cap = c

    def _neigh(self, x: np.ndarray) -> np.ndarray:
        n = self.n
        d = 1.0 - self.X[:n] @ x
        return np.nonzero(self.alive[:n] & (d <= self.eps))[0]

    # ------------------------------------------------------------------ insert
    def _insert_one(self, x: np.ndarray) -> int:
        if self.n == self.cap:
            self._grow()
        s = self.n
        self.X[s] = x
        self.alive[s] = True
        self.core[s] = False
        self.label[s] = -1
        self.ext[s] = self.next_ext
        self.next_ext += 1
        self.n += 1
        nb = self._neigh(x)
        others = nb[nb != s]
        self.count[s] = len(nb)
        self.count[others] += 1
        promoted = others[(~self.core[others]) & (self.count[others] >= self.min_samples)]
        U = list(promoted)
        if self.count[s] >= self.min_samples:
            U.append(s)
        if not U:
            cores = nb[self.core[nb]]
            self.label[s] = self.label[cores].max() if len(cores) else -1
            return s
        self.core[U] = True
        ids, nbrs = set(), []
        for u in U:
            nu = self._neigh(self.X[u])
            nbrs.append(nu)
            for lab in np.unique(self.label[nu[self.core[nu]]]):
                if lab >= 0:
                    ids.add(int(lab))
        if ids:
            new_id = min(ids)
            m = np.isin(self.label[: self.n], list(ids)) & self.alive[: self.n]
            self.label[: self.n][m] = new_id
        else:
            new_id = self.next_label
            self.next_label += 1
        for u, nu in zip(U, nbrs):
            self.label[u] = new_id
            self.label[nu[~self.core[nu]]] = new_id
        return s

    def insert(self, X) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, dtype=np.float64))
        X = X / np.linalg.norm(X, axis=1, keepdims=True)
        t0 = time.perf_counter()
        ids = []
        for x in X:
            s = self._insert_one(x)      # may grow the arrays, so index afterwards
            ids.append(self.ext[s])
        self.last = dict(op="insert", m=len(X), seconds=time.perf_counter() - t0)
        return np.array(ids)

    # ------------------------------------------------------------------ delete
    def _delete_one(self, s: int):
        nb = self._neigh(self.X[s])
        others = nb[nb != s]
        was_core, lab = self.core[s], self.label[s]
        self.count[others] -= 1
        self.alive[s] = False
        self.core[s] = False
        self.label[s] = -1
        demoted = others[self.core[others] & (self.count[others] < self.min_samples)]
        aff = set()
        if was_core and lab >= 0:
            aff.add(int(lab))
        aff |= {int(l) for l in self.label[demoted] if l >= 0}
        self.core[demoted] = False
        if not aff:
            return
        n = self.n
        for c in aff:
            members = np.nonzero(self.alive[:n] & (self.label[:n] == c))[0]
            cores = members[self.core[members]]
            if len(cores):
                S = (1.0 - self.X[cores] @ self.X[cores].T) <= self.eps
                k, comp = connected_components(csr_matrix(S), directed=False)
                self.label[cores] = self.next_label + comp
                self.next_label += k
            nc = members[~self.core[members]]
            if len(nc):
                allc = np.nonzero(self.alive[:n] & self.core[:n])[0]
                if len(allc):
                    M = (1.0 - self.X[nc] @ self.X[allc].T) <= self.eps
                    labs = np.where(M, self.label[allc][None, :], -1).max(axis=1)
                else:
                    labs = np.full(len(nc), -1)
                self.label[nc] = labs

    def delete(self, ext_ids):
        t0 = time.perf_counter()
        e = self.ext[: self.n]
        for i in np.asarray(ext_ids).reshape(-1):
            pos = int(np.searchsorted(e, i))
            if pos >= self.n or e[pos] != i or not self.alive[pos]:
                raise KeyError(f"memory id not alive: {i}")
            self._delete_one(pos)
        self.last = dict(op="delete", m=len(np.asarray(ext_ids).reshape(-1)), seconds=time.perf_counter() - t0)

    # ----------------------------------------------------------------- results
    def snapshot(self):
        idx = np.nonzero(self.alive[: self.n])[0]
        lab = self.label[idx]
        out = np.full(len(idx), -1, dtype=np.int64)
        pos = lab >= 0
        if pos.any():
            _, inv = np.unique(lab[pos], return_inverse=True)
            out[pos] = inv
        return self.ext[idx], out, self.core[idx]

    def alive_vectors(self) -> np.ndarray:
        return self.X[np.nonzero(self.alive[: self.n])[0]]
