"""GPU fully dynamic DBSCAN (cosine distance) for agent memory.

One class, DynamicDBSCAN, covers three of the project versions:

  B  full GPU rerun            -> recluster() / fit()
  D  GPU incremental insertion -> insert()
  E  GPU deletion (our work)   -> delete(), plus the optional fallback to B

Everything is written with plain PyTorch tensor operations, so it runs on an
NVIDIA GPU (device="cuda") and, for testing, on the CPU (device="cpu").

Definitions used everywhere (same as scikit-learn DBSCAN):
  neighbors(p)  = alive points q with cosine_distance(p, q) <= eps   (p included)
  core point    = has at least min_samples neighbors
  cluster       = connected component of core points in the neighbor graph
  border point  = non-core point with a core neighbor (gets that core's cluster)
  noise         = everything else (label -1)

Border points adjacent to two clusters may legally go to either one, so results
are compared on core points and noise exactly (see baselines.compare).
"""
from __future__ import annotations

import copy
import time

import numpy as np
import torch

torch.backends.cuda.matmul.allow_tf32 = False  # keep distances exact enough
torch.backends.cudnn.allow_tf32 = False


# --------------------------------------------------------------------------
# Parallel union-find (our building block for merging clusters)
# --------------------------------------------------------------------------
def uf_merge(parent: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Merge the node pairs (a[i], b[i]) into `parent`, all pairs in parallel.

    `parent` is a forest with parent[x] <= x and must be fully compressed on
    entry (roots point to themselves).  Each round hooks every root that has
    an edge to a smaller root onto the smallest one (scatter_reduce amin), then
    compresses all paths with pointer jumping.  The number of roots drops every
    round, so the loop ends.  Union-find only ever joins components: it cannot
    undo a join, which is why deletion needs the separate rebuild in delete().
    """
    while True:
        pa = parent[a]
        pb = parent[b]
        diff = pa != pb
        if not bool(diff.any()):
            break
        a, b, pa, pb = a[diff], b[diff], pa[diff], pb[diff]
        hi = torch.maximum(pa, pb)
        lo = torch.minimum(pa, pb)
        parent.scatter_reduce_(0, hi, lo, reduce="amin", include_self=True)
        while True:  # pointer jumping
            pp = parent[parent]
            if bool((pp == parent).all()):
                break
            parent.copy_(pp)
    return parent


class DynamicDBSCAN:
    def __init__(
        self,
        eps: float,
        min_samples: int,
        dim: int,
        device: str = "cuda",
        dtype: torch.dtype = torch.float32,
        capacity: int = 1024,
        tile_bytes: int = 256 * 1024 * 1024,
        fallback_frac: float | None = None,
        sync_timing: bool = True,
        delete_mode: str = "auto",
        auto_min_cores: int = 8000,
        auto_seed_frac: float = 0.3,
    ):
        if delete_mode not in ("auto", "seeded", "rebuild"):
            raise ValueError("delete_mode must be auto, seeded or rebuild")
        self.delete_mode = delete_mode
        self.auto_min_cores = int(auto_min_cores)
        self.auto_seed_frac = float(auto_seed_frac)
        self.eps = float(eps)
        self.min_samples = int(min_samples)
        self.dim = int(dim)
        self.device = torch.device(device)
        self.dtype = dtype
        self.itemsize = torch.tensor([], dtype=dtype).element_size()
        self.tile_bytes = int(tile_bytes)
        self.fallback_frac = fallback_frac
        self.sync_timing = sync_timing

        cap = max(16, int(capacity))
        self.cap = cap
        self.X = torch.zeros((cap, dim), dtype=dtype, device=self.device)
        self.ext = torch.zeros(cap, dtype=torch.int64, device=self.device)
        self.alive = torch.zeros(cap, dtype=torch.bool, device=self.device)
        self.core = torch.zeros(cap, dtype=torch.bool, device=self.device)
        self.count = torch.zeros(cap, dtype=torch.int32, device=self.device)
        self.label = torch.full((cap,), -1, dtype=torch.int64, device=self.device)
        self.n = 0              # used slots (alive + dead)
        self.n_alive = 0
        self.next_ext = 0       # next external memory id
        self.next_label = 0     # next fresh cluster id
        self.last: dict = {}
        self._steps: dict = {}

    # ------------------------------------------------------------------ utils
    _TENSORS = ("X", "ext", "alive", "core", "count", "label")

    def clone(self) -> "DynamicDBSCAN":
        o = copy.copy(self)
        for name in self._TENSORS:
            setattr(o, name, getattr(self, name).clone())
        o.last, o._steps = {}, {}
        return o

    def _sync(self):
        if self.sync_timing and self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _tic(self) -> float:
        self._sync()
        return time.perf_counter()

    def _toc(self, name: str, t0: float):
        self._sync()
        self._steps[name] = self._steps.get(name, 0.0) + (time.perf_counter() - t0)

    def _neigh(self, sim: torch.Tensor) -> torch.Tensor:
        return (1.0 - sim) <= self.eps

    def _rows(self, n_cols: int, extra: int = 0) -> int:
        per = max(1, n_cols) * (self.itemsize * 2 + 1 + extra)
        return max(1, int(self.tile_bytes // per))

    def _ensure(self, m: int):
        need = self.n + m
        if need <= self.cap:
            return
        new_cap = max(self.cap * 2, need)
        for name in self._TENSORS:
            old = getattr(self, name)
            shape = (new_cap,) + tuple(old.shape[1:])
            fill = -1 if name == "label" else 0
            new = torch.full(shape, fill, dtype=old.dtype, device=self.device)
            new[: self.n] = old[: self.n]
            setattr(self, name, new)
        self.cap = new_cap

    def compact(self):
        """Drop dead slots.  Labels do not depend on slots, so nothing else changes."""
        n = self.n
        idx = torch.nonzero(self.alive[:n]).squeeze(1)
        k = idx.numel()
        for name in self._TENSORS:
            t = getattr(self, name)
            t[:k] = t[idx]
        self.alive[:k] = True
        self.alive[k:n] = False
        self.core[k:n] = False
        self.label[k:n] = -1
        self.count[k:n] = 0
        self.n = k

    def _maybe_compact(self):
        if self.n > 1024 and (self.n - self.n_alive) > self.n_alive:
            self.compact()

    def _to_dev(self, X) -> torch.Tensor:
        t = torch.as_tensor(np.asarray(X) if not torch.is_tensor(X) else X)
        t = t.to(device=self.device, dtype=self.dtype)
        if t.ndim == 1:
            t = t.unsqueeze(0)
        return t / t.norm(dim=1, keepdim=True).clamp_min(1e-12)

    def _slots_of(self, ext_ids) -> torch.Tensor:
        ids = torch.as_tensor(np.asarray(ext_ids), dtype=torch.int64, device=self.device).reshape(-1)
        if ids.numel() == 0:
            return ids
        e = self.ext[: self.n]
        pos = torch.searchsorted(e, ids).clamp_(max=max(self.n - 1, 0))
        ok = (e[pos] == ids) & self.alive[pos]
        if not bool(ok.all()):
            bad = ids[~ok][:5].tolist()
            raise KeyError(f"memory ids not alive: {bad}")
        return torch.unique(pos)

    # ------------------------------------------------------- shared components
    def _components_and_label(self, core_idx: torch.Tensor):
        """Connected components among the given core points, from scratch.

        Streams tiles of the core-core distance matrix, extracts the edges of
        each tile and merges them in parallel into one union-find forest.
        Gives each component a fresh cluster id.
        """
        k = core_idx.numel()
        if k == 0:
            return
        XS = self.X[core_idx]
        parent = torch.arange(k, device=self.device)
        rows = self._rows(k)
        for a in range(0, k, rows):
            b = min(a + rows, k)
            mask = self._neigh(XS[a:b] @ XS.T)
            r, c = mask.nonzero(as_tuple=True)
            r = r + a
            keep = c > r
            if bool(keep.any()):
                uf_merge(parent, r[keep], c[keep])
        roots, inv = torch.unique(parent, return_inverse=True)
        self.label[core_idx] = self.next_label + inv
        self.next_label += int(roots.numel())

    def _assign_border(self, idx: torch.Tensor):
        """For non-core points `idx`: label of any core neighbor, else -1 (noise)."""
        if idx.numel() == 0:
            return
        n = self.n
        Xall = self.X[:n]
        alive_core = (self.alive[:n] & self.core[:n])[None, :]
        lab = self.label[:n][None, :]
        rows = self._rows(n, extra=8)
        for a in range(0, idx.numel(), rows):
            ch = idx[a : a + rows]
            mask = self._neigh(self.X[ch] @ Xall.T) & alive_core
            cand = torch.where(mask, lab, torch.full_like(lab, -1))
            self.label[ch] = cand.max(dim=1).values

    # ------------------------------------------------- B: full GPU rerun / fit
    @torch.no_grad()
    def recluster(self):
        """Version B: recompute counts, cores and clusters for all alive points."""
        t0 = self._tic()
        n = self.n
        alive = self.alive[:n]
        aidx = torch.nonzero(alive).squeeze(1)
        Xall = self.X[:n]
        rows = self._rows(n)
        for a in range(0, aidx.numel(), rows):
            ch = aidx[a : a + rows]
            mask = self._neigh(self.X[ch] @ Xall.T) & alive[None, :]
            self.count[ch] = mask.sum(1, dtype=torch.int32)
        self._toc("distances_counts", t0)

        t0 = self._tic()
        self.core[:n] = alive & (self.count[:n] >= self.min_samples)
        self.label[:n] = -1
        cidx = torch.nonzero(self.core[:n]).squeeze(1)
        self._components_and_label(cidx)
        self._toc("components", t0)

        t0 = self._tic()
        nidx = torch.nonzero(alive & ~self.core[:n]).squeeze(1)
        self._assign_border(nidx)
        self._toc("border_noise", t0)

    @torch.no_grad()
    def fit(self, X):
        """Load X as the whole memory and cluster it with a full rerun (version B)."""
        self._steps = {}
        t_all = self._tic()
        ids = self._append(X)
        self.recluster()
        self._toc("total", t_all)
        self.last = dict(op="fit", m=len(ids), seconds=self._steps["total"],
                         steps=dict(self._steps), n_alive=self.n_alive, fallback=False)
        return ids

    def _append(self, X) -> torch.Tensor:
        Xb = self._to_dev(X)
        m = Xb.shape[0]
        self._maybe_compact()
        self._ensure(m)
        s0, s1 = self.n, self.n + m
        self.X[s0:s1] = Xb
        ids = torch.arange(self.next_ext, self.next_ext + m, device=self.device)
        self.ext[s0:s1] = ids
        self.alive[s0:s1] = True
        self.core[s0:s1] = False
        self.count[s0:s1] = 0
        self.label[s0:s1] = -1
        self.n = s1
        self.n_alive += m
        self.next_ext += m
        return ids

    # --------------------------------------------------- D: incremental insert
    @torch.no_grad()
    def insert(self, X) -> np.ndarray:
        """Add a batch of memories and update clusters without a full rerun."""
        self._steps = {}
        t_all = self._tic()
        Xb = self._to_dev(X)
        m = Xb.shape[0]
        if m == 0:
            return np.zeros(0, dtype=np.int64)
        fallback = (self.fallback_frac is not None
                    and m > self.fallback_frac * max(self.n_alive, 1))
        if fallback:
            ids = self._append(Xb)
            self.recluster()
            self._finish("insert", m, t_all, affected=self.n_alive, fallback=True)
            return ids.cpu().numpy()

        self._maybe_compact()
        n0 = self.n
        ids = self._append(Xb)
        n = self.n
        s0 = n0
        alive = self.alive[:n]
        Xall = self.X[:n]
        minp = self.min_samples

        # 1. distances batch -> everything, neighbor counts
        t0 = self._tic()
        inc = torch.zeros(n0, dtype=torch.int32, device=self.device)
        rows = self._rows(n)
        for a in range(s0, n, rows):
            b = min(a + rows, n)
            mask = self._neigh(self.X[a:b] @ Xall.T) & alive[None, :]
            self.count[a:b] = mask.sum(1, dtype=torch.int32)
            if n0:
                inc += mask[:, :n0].sum(0, dtype=torch.int32)
        if n0:
            self.count[:n0] += inc
        self._toc("distances_counts", t0)

        # 2. which points are (newly) core
        t0 = self._tic()
        is_core_now = alive & (self.count[:n] >= minp)
        promoted = (is_core_now[:n0] & ~self.core[:n0]) if n0 else torch.zeros(0, dtype=torch.bool, device=self.device)
        newcore = is_core_now[n0:]
        self.core[:n0] |= promoted
        self.core[n0:n] = newcore
        p_idx = torch.nonzero(promoted).squeeze(1)
        u_idx = torch.cat([p_idx, n0 + torch.nonzero(newcore).squeeze(1)])
        r_idx = torch.cat([p_idx, torch.arange(n0, n, device=self.device)])
        self.label[u_idx] = self.next_label + torch.arange(u_idx.numel(), device=self.device)
        self.next_label += int(u_idx.numel())
        M = max(self.next_label, 1)
        self._toc("core_update", t0)

        # 3. edges from new cores to core neighbors, border assignment
        t0 = self._tic()
        edge_keys = []
        corem = self.core[:n]
        lab_all = self.label[:n]
        rows = self._rows(n, extra=8)
        for a in range(0, r_idx.numel(), rows):
            idx = r_idx[a : a + rows]
            mask = self._neigh(self.X[idx] @ Xall.T) & alive[None, :]
            is_u = self.core[idx]
            if bool(is_u.any()):
                mrow = mask[is_u]
                ridx = idx[is_u]
                lab_r = self.label[ridx]
                rr, cc = (mrow & corem[None, :]).nonzero(as_tuple=True)
                la, lb = lab_r[rr], lab_all[cc]
                keep = la != lb
                if bool(keep.any()):
                    la, lb = la[keep], lb[keep]
                    lo, hi = torch.minimum(la, lb), torch.maximum(la, lb)
                    edge_keys.append(torch.unique(lo * M + hi))
                r2, c2 = (mrow & ~corem[None, :]).nonzero(as_tuple=True)
                self.label[c2] = lab_r[r2]
            nc = ~is_u
            if bool(nc.any()):
                mrow = mask[nc]
                ridx = idx[nc]
                cand = torch.where(mrow & corem[None, :], lab_all[None, :],
                                   torch.full_like(lab_all[None, :], -1))
                self.label[ridx] = cand.max(dim=1).values
        self._toc("neighbors_edges", t0)

        # 4. merge clusters in parallel (union-find) and relabel
        t0 = self._tic()
        if edge_keys:
            keys = torch.unique(torch.cat(edge_keys))
            ea, eb = keys // M, keys % M
            nodes = torch.unique(torch.cat([ea, eb]))
            ia = torch.searchsorted(nodes, ea)
            ib = torch.searchsorted(nodes, eb)
            parent = torch.arange(nodes.numel(), device=self.device)
            uf_merge(parent, ia, ib)
            final = nodes[parent]
            lab = self.label[:n]
            pos = torch.searchsorted(nodes, lab).clamp_(max=nodes.numel() - 1)
            hit = (lab >= 0) & (nodes[pos] == lab)
            lab[hit] = final[pos[hit]]
        self._toc("merge", t0)
        self._finish("insert", m, t_all, affected=int(r_idx.numel()), fallback=False)
        return ids.cpu().numpy()

    # ------------------------------------------- E: deletion (our contribution)
    @torch.no_grad()
    def delete(self, ext_ids, mode: str | None = None):
        """Forget memories.

        1. subtract the deleted points from the neighbor counts of the others
        2. find demoted cores (count fell below min_samples)
        3. affected clusters = clusters of deleted cores and demoted cores
        4. decide which affected clusters split, two ways:
           mode="seeded"  parallel search from the seeds, stops early
                          (see _delete_seeded)
           mode="rebuild" recompute components of the whole affected clusters
                          from scratch; simpler, used as comparison
           mode="auto"    (default) picks one of the two per batch
        5. re-attach border points that touched a removed or relabelled core
        Union-find alone cannot do step 4: it only joins, it never splits.
        If too much is affected the optional fallback does a full rerun (version B).
        """
        self._steps = {}
        t_all = self._tic()
        slots = self._slots_of(ext_ids)
        m = int(slots.numel())
        if m == 0:
            return
        n = self.n
        alive = self.alive[:n]
        Xall = self.X[:n]
        minp = self.min_samples

        # Fallback: forgetting a large part of memory at once is cheaper as a
        # full rerun (measured crossover: about 30-40% of memory, fig5).
        if self.fallback_frac is not None and m > self.fallback_frac * max(self.n_alive, 1):
            self.alive[slots] = False
            self.core[slots] = False
            self.label[slots] = -1
            self.count[slots] = 0
            self.n_alive -= m
            self.recluster()
            self._finish("delete", m, t_all, affected=self.n_alive, fallback=True, mode="full_rerun")
            return

        t0 = self._tic()
        isdel = torch.zeros(n, dtype=torch.bool, device=self.device)
        isdel[slots] = True
        dead_core_labels = self.label[slots][self.core[slots]]
        dead_core_slots = slots[self.core[slots]]
        dec = torch.zeros(n, dtype=torch.int32, device=self.device)
        rows = self._rows(n)
        for a in range(0, m, rows):
            ch = slots[a : a + rows]
            mask = self._neigh(self.X[ch] @ Xall.T) & alive[None, :]
            dec += mask.sum(0, dtype=torch.int32)
        dec[isdel] = 0
        self.count[:n] -= dec
        self.alive[slots] = False
        self.core[slots] = False
        self.label[slots] = -1
        self.count[slots] = 0
        self.n_alive -= m
        self._toc("distances_counts", t0)

        t0 = self._tic()
        corem = self.core[:n]
        demoted = corem & (self.count[:n] < minp)
        dem_labels = self.label[:n][demoted]
        corem &= ~demoted           # in-place on the view
        aff = torch.unique(torch.cat([dead_core_labels, dem_labels]))
        aff = aff[aff >= 0]
        self._toc("find_affected", t0)

        if aff.numel() == 0:
            self._finish("delete", m, t_all, affected=0, fallback=False)
            return

        in_aff = torch.isin(self.label[:n], aff) & self.alive[:n]
        n_aff = int(in_aff.sum())
        mode = mode or self.delete_mode
        removed_cores = torch.cat([dead_core_slots, torch.nonzero(demoted).squeeze(1)])

        # Choose how to find the splits.  "auto" decides from two numbers we
        # already have: k = remaining cores of the affected clusters and
        # T = seeds (cores next to a removed core).  Rebuild costs about k*k,
        # seeded costs about T*k per round plus a few ms of fixed overhead, so
        # seeded only pays off when the affected clusters are big and the
        # seeds are a small part of them.  Thresholds come from the benchmark
        # (results/bench_full.json, topic-size sweep).
        s_core = seed_cols = None
        if mode == "auto":
            t0 = self._tic()
            s_core = torch.nonzero(in_aff & self.core[:n]).squeeze(1)
            seed_cols = self._find_seeds(s_core, removed_cores)
            self._toc("find_seeds", t0)
            k, T = int(s_core.numel()), int(seed_cols.numel())
            mode = "seeded" if (k >= self.auto_min_cores and T <= self.auto_seed_frac * k) else "rebuild"
            self._auto_kT = (k, T)
        chosen = mode

        if mode == "rebuild":
            t0 = self._tic()
            core_idx = torch.nonzero(in_aff & self.core[:n]).squeeze(1)
            self._components_and_label(core_idx)
            self._toc("components", t0)

            t0 = self._tic()
            nc_idx = torch.nonzero(in_aff & ~self.core[:n]).squeeze(1)
            self._assign_border(nc_idx)
            self._toc("border_noise", t0)
            self._finish("delete", m, t_all, affected=n_aff, fallback=False, clusters_affected=int(aff.numel()),
                         mode=chosen)
            return

        info = self._delete_seeded(in_aff, removed_cores, s_core, seed_cols)
        self._finish("delete", m, t_all, affected=info["visited"] + info["seeds"], fallback=False,
                     clusters_affected=int(aff.numel()), mode=chosen, **info)

    def _find_seeds(self, s_core: torch.Tensor, removed_cores: torch.Tensor) -> torch.Tensor:
        """Positions (into s_core) of remaining cores within eps of a removed core."""
        k = int(s_core.numel())
        seedflag = torch.zeros(k, dtype=torch.bool, device=self.device)
        if k and removed_cores.numel():
            cols = self.X[s_core]
            XR = self.X[removed_cores]
            rows = self._rows(k)
            for a in range(0, XR.shape[0], rows):
                seedflag |= self._neigh(XR[a : a + rows] @ cols.T).any(0)
        return torch.nonzero(seedflag).squeeze(1)

    # ---- seeded parallel search (the part we designed) -------------------------
    def _delete_seeded(self, in_aff: torch.Tensor, removed_cores: torch.Tensor,
                       s_core: torch.Tensor | None = None, seed_cols: torch.Tensor | None = None) -> dict:
        """Find which clusters really split, touching as few points as possible.

        Only cores within eps of a removed core ("seeds") can have lost a path.
        All remaining cores of an affected cluster connect to a seed, so the new
        components are the groups of seeds that still reach each other.

        We start one search per seed and expand all frontiers in parallel with
        one matrix product per round.  When two searches reach the same point
        their seeds are merged (parallel union-find on the seeds).  Per cluster:
          1. one group left      -> no split, stop (usually after 1 or 2 rounds)
          2. at most one group still growing -> every other group is complete:
             it is a finished piece that gets a new label, the growing group
             keeps the old label.  The big side is never traversed.
        Border and noise points are only re-assigned if they touch a removed or
        relabelled core.
        """
        n = self.n
        dev = self.device
        t0 = self._tic()
        if s_core is None:
            s_core = torch.nonzero(in_aff & self.core[:n]).squeeze(1)  # remaining cores of affected clusters
        k = int(s_core.numel())
        relabeled = torch.zeros(0, dtype=torch.int64, device=dev)
        info = dict(seeds=0, visited=0, rounds=0, split_clusters=0, pieces_relabeled=0)
        if k > 0 and removed_cores.numel() > 0:
            cols = self.X[s_core]
            # 1. seeds = remaining cores within eps of a removed core
            if seed_cols is None:
                seed_cols = self._find_seeds(s_core, removed_cores)
            T = int(seed_cols.numel())
            self._toc("find_seeds", t0)
            info["seeds"] = T
            if T > 0:
                t0 = self._tic()
                sc_lab = self.label[s_core[seed_cols]]
                _, sc_idx = torch.unique(sc_lab, return_inverse=True)
                C = int(sc_idx.max()) + 1
                owner = torch.full((k,), -1, dtype=torch.int64, device=dev)
                owner[seed_cols] = torch.arange(T, device=dev)
                parent = torch.arange(T, device=dev)
                frontier = seed_cols.clone()
                done = torch.zeros(C, dtype=torch.bool, device=dev)
                final_keep = torch.full((C,), -1, dtype=torch.int64, device=dev)
                final_k = torch.zeros(C, dtype=torch.int64, device=dev)
                BIG = torch.iinfo(torch.int64).max
                rounds = 0
                while True:
                    # --- status of every cluster: how many groups, how many still growing
                    fcount = torch.bincount(parent[owner[frontier]], minlength=T) if frontier.numel() else \
                        torch.zeros(T, dtype=torch.int64, device=dev)
                    pair = torch.unique(sc_idx * T + parent)
                    cl, rt = pair // T, pair % T
                    K = torch.bincount(cl, minlength=C)
                    active = fcount[rt] > 0
                    A = torch.bincount(cl[active], minlength=C)
                    resolved = (~done) & ((K == 1) | (A <= 1))
                    if bool(resolved.any()):
                        size = torch.bincount(parent[owner[owner >= 0]], minlength=T)
                        best = torch.full((C,), -1, dtype=torch.int64, device=dev)
                        # prefer the still-growing group; if none, the largest finished group
                        score = torch.where(active, size[rt] + (1 << 40), size[rt]) * T + rt
                        best.scatter_reduce_(0, cl, score, reduce="amax", include_self=True)
                        keep_root = best % T
                        final_keep = torch.where(resolved, keep_root, final_keep)
                        final_k = torch.where(resolved, K, final_k)
                        done |= resolved
                    if bool(done.all()):
                        break
                    if frontier.numel():
                        frontier = frontier[~done[sc_idx[owner[frontier]]]]
                    if frontier.numel() == 0:
                        break
                    # --- expand every frontier point one hop, all searches at once
                    rounds += 1
                    claim = torch.full((k,), BIG, dtype=torch.int64, device=dev)
                    ea, eb, cq, co = [], [], [], []
                    rows = self._rows(k, extra=16)
                    for a in range(0, frontier.numel(), rows):
                        fr = frontier[a : a + rows]
                        r, q = self._neigh(cols[fr] @ cols.T).nonzero(as_tuple=True)
                        po = owner[fr][r]
                        oq = owner[q]
                        seen = oq >= 0
                        met = seen & (parent[oq.clamp(min=0)] != parent[po])   # different groups touching
                        if bool(met.any()):
                            ea.append(po[met]); eb.append(oq[met])
                        new = ~seen
                        if bool(new.any()):
                            qn, on = q[new], po[new]
                            claim.scatter_reduce_(0, qn, on, reduce="amin", include_self=True)
                            cq.append(qn); co.append(on)
                    newly = claim < BIG
                    if cq:
                        qn, on = torch.cat(cq), torch.cat(co)
                        ea.append(on); eb.append(claim[qn])
                    owner[newly] = claim[newly]
                    if ea:
                        uf_merge(parent, torch.cat(ea), torch.cat(eb))
                    frontier = torch.nonzero(newly).squeeze(1)
                self._toc("parallel_search", t0)
                info["rounds"] = rounds

                # --- relabel the finished pieces of split clusters
                t0 = self._tic()
                pair = torch.unique(sc_idx * T + parent)
                cl, rt = pair // T, pair % T
                to_new = (final_k[cl] >= 2) & (rt != final_keep[cl])
                new_roots = rt[to_new]
                fresh = torch.full((T,), -1, dtype=torch.int64, device=dev)
                fresh[new_roots] = self.next_label + torch.arange(new_roots.numel(), device=dev)
                self.next_label += int(new_roots.numel())
                vis = torch.nonzero(owner >= 0).squeeze(1)
                info["visited"] = int(vis.numel())
                f = fresh[parent[owner[vis]]]
                sel = f >= 0
                relabeled = s_core[vis[sel]]
                self.label[relabeled] = f[sel]
                info["split_clusters"] = int(((final_k >= 2) & (final_keep >= 0)).sum())
                info["pieces_relabeled"] = int(new_roots.numel())
                self._toc("relabel", t0)
        else:
            self._toc("find_seeds", t0)

        # --- border and noise: only points touching a removed or relabelled core
        t0 = self._tic()
        Y = self.X[torch.cat([removed_cores, relabeled])]
        nc_idx = torch.nonzero(self.alive[:n] & ~self.core[:n]).squeeze(1)
        if nc_idx.numel() and Y.shape[0]:
            hit = torch.zeros(nc_idx.numel(), dtype=torch.bool, device=dev)
            rows = self._rows(Y.shape[0])
            for a in range(0, nc_idx.numel(), rows):
                ch = nc_idx[a : a + rows]
                hit[a : a + rows] = self._neigh(self.X[ch] @ Y.T).any(1)
            self._assign_border(nc_idx[hit])
        self._toc("border_noise", t0)
        return info

    def _finish(self, op, m, t_all, **extra):
        self._toc("total", t_all)
        if getattr(self, "_auto_kT", None) is not None:
            extra.setdefault("affected_cores", self._auto_kT[0])
            extra.setdefault("seeds", self._auto_kT[1])
            self._auto_kT = None
        self.last = dict(op=op, m=m, seconds=self._steps["total"],
                         steps=dict(self._steps), n_alive=self.n_alive, **extra)

    # --------------------------------------------------------------- results
    def snapshot(self):
        """(external ids, compact labels with -1 = noise, core flags) of alive points."""
        n = self.n
        idx = torch.nonzero(self.alive[:n]).squeeze(1)
        lab = self.label[idx]
        out = torch.full_like(lab, -1)
        pos = lab >= 0
        if bool(pos.any()):
            _, inv = torch.unique(lab[pos], return_inverse=True)
            out[pos] = inv
        return (self.ext[idx].cpu().numpy(), out.cpu().numpy(), self.core[idx].cpu().numpy())

    def alive_vectors(self) -> np.ndarray:
        idx = torch.nonzero(self.alive[: self.n]).squeeze(1)
        return self.X[idx].cpu().numpy()

    def n_clusters(self) -> int:
        lab = self.label[: self.n][self.alive[: self.n]]
        lab = lab[lab >= 0]
        return int(torch.unique(lab).numel()) if lab.numel() else 0
