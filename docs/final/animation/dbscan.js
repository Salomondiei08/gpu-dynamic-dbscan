/* Real algorithm logic for the explainer animation.
 *
 * Same definitions as src/dyndbscan/gpu.py, on small 2D toy data so every frame
 * of the animation is an actual result, not a drawing:
 *   neighbors(p) = points within eps of p (p included), core = >= minPts neighbors,
 *   cluster = connected component of cores, border = non-core next to a core, noise = rest.
 * insertTrace() follows DynamicDBSCAN.insert, deleteTrace() follows
 * DynamicDBSCAN.delete with mode "seeded" (_delete_seeded), round by round.
 * Runs in the browser (window.DB) and in Node (module.exports) for checking.
 */
(function (root) {
  "use strict";

  function rng(seed) {                       // mulberry32: deterministic data
    let a = seed >>> 0;
    return function () {
      a = (a + 0x6d2b79f5) >>> 0;
      let t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function gauss(r) {
    const u = Math.max(r(), 1e-12), v = r();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  }

  const d2 = (a, b) => (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2;

  function neighbors(P, alive, eps) {
    const e2 = eps * eps, n = P.length, nb = [];
    for (let i = 0; i < n; i++) {
      const row = [];
      if (alive[i]) for (let j = 0; j < n; j++) if (alive[j] && d2(P[i], P[j]) <= e2) row.push(j);
      nb.push(row);
    }
    return nb;
  }

  /* Full DBSCAN (version A/B semantics). Border points take the largest
   * neighboring core label, like _assign_border (max over core-neighbor labels). */
  function dbscan(P, alive, eps, minPts) {
    const n = P.length, nb = neighbors(P, alive, eps);
    const core = nb.map((r, i) => alive[i] && r.length >= minPts);
    const label = new Array(n).fill(-1);
    let next = 0;
    for (let i = 0; i < n; i++) {
      if (!core[i] || label[i] >= 0) continue;
      const stack = [i]; label[i] = next;
      while (stack.length) {
        const p = stack.pop();
        for (const q of nb[p]) if (core[q] && label[q] < 0) { label[q] = next; stack.push(q); }
      }
      next++;
    }
    for (let i = 0; i < n; i++) {
      if (!alive[i] || core[i]) continue;
      let best = -1;
      for (const q of nb[i]) if (core[q]) best = Math.max(best, label[q]);
      label[i] = best;
    }
    return { core, label, count: nb.map((r) => r.length), nb, nClusters: next };
  }

  /* Same clustering? Cores must be partitioned identically, noise must be equal,
   * borders must sit in a cluster that one of their core neighbors belongs to. */
  function sameClustering(a, b, alive, nb) {
    const map = new Map(), back = new Map();
    for (let i = 0; i < alive.length; i++) {
      if (!alive[i]) continue;
      if (a.core[i] !== b.core[i]) return "core flags differ at " + i;
      if ((a.label[i] < 0) !== (b.label[i] < 0)) return "noise differs at " + i;
      if (!a.core[i]) continue;
      const x = a.label[i], y = b.label[i];
      if (map.has(x) && map.get(x) !== y) return "core partition differs at " + i;
      if (back.has(y) && back.get(y) !== x) return "core partition differs at " + i;
      map.set(x, y); back.set(y, x);
    }
    for (let i = 0; i < alive.length; i++) {
      if (!alive[i] || a.core[i] || a.label[i] < 0) continue;
      if (map.get(a.label[i]) !== b.label[i]) {
        const ok = nb[i].some((q) => b.core[q] && b.label[q] === b.label[i]);
        if (!ok) return "border " + i + " in a cluster it does not touch";
      }
    }
    return null;
  }

  // ------------------------------------------------------------------ data
  function blob(r, cx, cy, sd, m, out) { for (let k = 0; k < m; k++) out.push([cx + sd * gauss(r), cy + sd * gauss(r)]); }

  /* Insertion scene: clusters P (left) and Q (right) with a gap, a far cluster S,
   * some noise.  The new batch fills the gap (a two-row strip) plus two loners. */
  function insertData() {
    const r = rng(7), old = [];
    blob(r, 3.4, 4.7, 0.42, 34, old);        // P
    blob(r, 8.6, 4.6, 0.42, 34, old);        // Q
    blob(r, 12.9, 6.3, 0.38, 26, old);       // S, far away: never re-examined
    for (const p of [[1.3, 2.0], [6.0, 7.6], [10.8, 2.2], [14.6, 3.3], [5.8, 1.9], [11.4, 7.9]]) old.push(p);
    const nw = [];
    for (let k = 0; k < 9; k++) {
      const x = 3.95 + k * 0.48;
      nw.push([x, 4.52 + 0.1 * gauss(r)], [x + 0.2, 4.82 + 0.1 * gauss(r)]);
    }
    nw.push([6.3, 2.6], [13.9, 1.8]);
    return { eps: 0.6, minPts: 5, old, nw };
  }

  /* Deletion scene: one dumbbell cluster: small blob left, big blob right,
   * a two-row bridge.  Forgetting one bridge column cuts it. */
  function deleteData() {
    const r = rng(11), P = [];
    blob(r, 2.6, 4.7, 0.36, 24, P);          // small side
    const bridge = [];
    for (let k = 0; k < 15; k++) {
      const x = 3.35 + k * 0.38;
      bridge.push(P.length); P.push([x, 4.62]);
      bridge.push(P.length); P.push([x, 4.84]);
    }
    blob(r, 9.75, 4.7, 0.55, 80, P);          // big side
    for (const p of [[1.2, 7.4], [6.2, 2.0], [7.6, 7.7], [13.8, 2.3], [14.4, 7.3]]) P.push(p);
    const col = 3;                            // forget bridge column 3 (both rows)
    const del = [bridge[2 * col], bridge[2 * col + 1]];
    return { eps: 0.45, minPts: 5, P, del, bridge };
  }

  // ------------------------------------------------------------ insertion (D)
  function insertTrace(data) {
    const { eps, minPts, old, nw } = data;
    const P = old.concat(nw), n0 = old.length, n = P.length;
    const aliveOld = P.map((_, i) => i < n0);
    const before = dbscan(P, aliveOld, eps, minPts);
    const alive = P.map(() => true);
    const nb = neighbors(P, alive, eps);
    // 1. affected = old points within eps of a new point
    const affected = [];
    for (let i = 0; i < n0; i++) if (nb[i].some((q) => q >= n0)) affected.push(i);
    // 2. counts and cores
    const count = nb.map((r) => r.length);
    const core = count.map((c) => c >= minPts);
    const promoted = affected.filter((i) => core[i] && !before.core[i]);
    const newCore = [];
    for (let i = n0; i < n; i++) if (core[i]) newCore.push(i);
    // 3. merge: labels joined by edges between new/promoted cores and any core
    const label = before.label.slice();
    let next = before.nClusters;
    const fresh = promoted.concat(newCore);
    for (const i of fresh) label[i] = next++;
    const parent = new Map();
    const find = (x) => { while (parent.has(x) && parent.get(x) !== x) x = parent.get(x); return x; };
    const union = (a, b) => { a = find(a); b = find(b); if (a !== b) parent.set(Math.max(a, b), Math.min(a, b)); };
    for (const i of fresh) for (const q of nb[i]) if (core[q]) union(label[i], label[q]);
    for (let i = 0; i < n; i++) if (label[i] >= 0 && core[i]) label[i] = find(label[i]);
    for (let i = 0; i < n; i++) {
      if (core[i]) continue;
      let best = -1;
      for (const q of nb[i]) if (core[q]) best = Math.max(best, label[q]);
      label[i] = best;
    }
    const after = { core, label };
    const full = dbscan(P, alive, eps, minPts);
    return { P, n0, eps, minPts, before, affected, promoted, newCore, after, full,
             check: sameClustering(after, full, alive, nb) };
  }

  // ------------------------------------------------------------- deletion (E)
  function deleteTrace(data) {
    const { eps, minPts, P, del } = data;
    const n = P.length;
    const alive0 = P.map(() => true);
    const before = dbscan(P, alive0, eps, minPts);
    const alive = alive0.slice();
    for (const i of del) alive[i] = false;
    const nb = neighbors(P, alive, eps);
    const count = nb.map((r) => r.length);
    // lost cores: deleted cores + demoted cores
    const delCores = del.filter((i) => before.core[i]);
    const demoted = [];
    for (let i = 0; i < n; i++) if (alive[i] && before.core[i] && count[i] < minPts) demoted.push(i);
    const lost = delCores.concat(demoted);
    const core = before.core.map((c, i) => alive[i] && c && count[i] >= minPts);
    const affLabels = new Set(lost.map((i) => before.label[i]));
    const sCore = [];
    for (let i = 0; i < n; i++) if (core[i] && affLabels.has(before.label[i])) sCore.push(i);
    // seeds: remaining cores of affected clusters within eps of a lost core
    const e2 = eps * eps;
    const seeds = sCore.filter((i) => lost.some((p) => d2(P[i], P[p]) <= e2));
    // seeded parallel search, one hop per round, all searches at once
    const owner = new Map(), parent = seeds.map((_, k) => k);
    seeds.forEach((s, k) => owner.set(s, k));
    const find = (x) => { while (parent[x] !== x) x = parent[x]; return x; };
    const union = (a, b) => { a = find(a); b = find(b); if (a !== b) parent[Math.max(a, b)] = Math.min(a, b); };
    const clusterOf = (k) => before.label[seeds[k]];
    let frontier = seeds.slice();
    const rounds = [];
    const snap = (resolvedNow) => rounds.push({
      owner: new Map([...owner].map(([p, k]) => [p, find(k)])), frontier: frontier.slice(), resolvedNow });
    const done = new Set(), keep = new Map(), groupsAtEnd = new Map();
    snap(false);
    for (let round = 1; round < 500; round++) {
      // status per cluster: groups K, growing groups A
      const groups = new Map(), active = new Map();
      for (let k = 0; k < seeds.length; k++) {
        const c = clusterOf(k), g = find(k);
        if (!groups.has(c)) groups.set(c, new Set());
        groups.get(c).add(g);
      }
      for (const p of frontier) {
        const k = owner.get(p), c = clusterOf(k);
        if (!active.has(c)) active.set(c, new Set());
        active.get(c).add(find(k));
      }
      for (const [c, gs] of groups) {
        if (done.has(c)) continue;
        const A = active.has(c) ? active.get(c).size : 0;
        if (gs.size === 1 || A <= 1) {
          done.add(c);
          groupsAtEnd.set(c, gs.size);
          // keep the still-growing group, else the largest one
          const size = new Map();
          for (const [, k] of owner) { const g = find(k); size.set(g, (size.get(g) || 0) + 1); }
          let best = null, bestScore = -1;
          for (const g of gs) {
            const grow = active.has(c) && active.get(c).has(g);
            const score = (grow ? 1e9 : 0) + (size.get(g) || 0);
            if (score > bestScore) { bestScore = score; best = g; }
          }
          keep.set(c, best);
        }
      }
      if (done.size === affLabels.size) { rounds[rounds.length - 1].resolvedNow = true; break; }
      frontier = frontier.filter((p) => !done.has(clusterOf(owner.get(p))));
      if (!frontier.length) break;
      // expand every frontier point one hop
      const claim = new Map();
      for (const p of frontier) {
        const po = owner.get(p);
        for (const q of nb[p]) {
          if (!core[q] || !affLabels.has(before.label[q])) continue;
          if (owner.has(q)) { if (find(owner.get(q)) !== find(po)) union(po, owner.get(q)); }
          else {
            if (!claim.has(q)) claim.set(q, []);
            claim.get(q).push(po);
          }
        }
      }
      for (const [q, os] of claim) {
        const m = Math.min(...os);
        owner.set(q, m);
        for (const o of os) union(o, m);
      }
      frontier = [...claim.keys()];
      snap(false);
    }
    // relabel finished pieces of split clusters
    const label = before.label.slice();
    for (const i of del) label[i] = -1;
    let next = before.nClusters;
    const newLabelOf = new Map(), relabeled = [];
    for (const [p, k] of owner) {
      const c = clusterOf(k), g = find(k);
      if ((groupsAtEnd.get(c) || 1) >= 2 && g !== keep.get(c)) {
        if (!newLabelOf.has(g)) newLabelOf.set(g, next++);
        label[p] = newLabelOf.get(g);
        relabeled.push(p);
      }
    }
    // border repair: non-cores next to a lost or relabelled core
    const Y = lost.concat(relabeled), repaired = [];
    for (let i = 0; i < n; i++) {
      if (!alive[i] || core[i]) continue;
      if (!Y.some((y) => d2(P[i], P[y]) <= e2)) continue;
      let best = -1;
      for (const q of nb[i]) if (core[q]) best = Math.max(best, label[q]);
      label[i] = best;
      repaired.push(i);
    }
    const after = { core, label };
    const full = dbscan(P, alive, eps, minPts);
    const visited = owner.size;
    return { P, del, eps, minPts, before, demoted, lost, sCore, seeds, rounds, keep, after, full,
             relabeled, repaired, visited, alive,
             splits: [...groupsAtEnd.values()].filter((k) => k >= 2).length,
             check: sameClustering(after, full, alive, nb) };
  }

  // ------------------------------------------------------- sphere (scene 1)
  /* Topics as arcs on great circles of the unit sphere, like data.make_memories. */
  function sphereData() {
    const r = rng(3), pts = [], topic = [];
    const unit = (v) => { const l = Math.hypot(...v); return v.map((x) => x / l); };
    for (let c = 0; c < 7; c++) {
      const a = unit([gauss(r), gauss(r), gauss(r)]);
      let b = [gauss(r), gauss(r), gauss(r)];
      const dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
      b = unit(b.map((x, i) => x - dot * a[i]));
      for (let k = 0; k < 46; k++) {
        const t = r() * 0.9;
        pts.push(unit(a.map((x, i) => Math.cos(t) * x + Math.sin(t) * b[i] + 0.035 * gauss(r))));
        topic.push(c);
      }
    }
    for (let k = 0; k < 40; k++) { pts.push(unit([gauss(r), gauss(r), gauss(r)])); topic.push(-1); }
    return { pts, topic };
  }

  const api = { rng, dbscan, neighbors, sameClustering, insertData, deleteData, insertTrace, deleteTrace, sphereData };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.DB = api;
})(typeof window !== "undefined" ? window : globalThis);
