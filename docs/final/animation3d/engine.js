// Real algorithm for the 3D explainer. Points are unit vectors (memories), distance is cosine distance.
// Same rules as src/dyndbscan/gpu.py: batched insert (count update + union-find merge) and the
// seeded parallel split search for deletion. Everything shown in the animation comes from here.
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.ENG = factory();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  function rng(seed) {
    return function () {
      seed |= 0; seed = (seed + 0x6D2B79F5) | 0;
      let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function gauss(r) { let u = 0, v = 0; while (u === 0) u = r(); while (v === 0) v = r();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const norm = (a) => { const l = Math.hypot(a[0], a[1], a[2]); return [a[0] / l, a[1] / l, a[2] / l]; };
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  function dir(lonDeg, latDeg) {           // y is up, z points to the viewer at lon 0
    const lo = lonDeg * Math.PI / 180, la = latDeg * Math.PI / 180;
    return [Math.cos(la) * Math.sin(lo), Math.sin(la), Math.cos(la) * Math.cos(lo)];
  }
  function basis(c) {                      // two tangent vectors at c
    const up = Math.abs(c[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0];
    const u = norm(cross(up, c)), v = cross(c, u);
    return [u, v];
  }
  function offset(c, a, b) {               // move a (along u) and b (along v) radians from c
    const [u, v] = basis(c);
    return norm([c[0] + a * u[0] + b * v[0], c[1] + a * u[1] + b * v[1], c[2] + a * u[2] + b * v[2]]);
  }
  function blob(r, c, n, sd) { const out = []; for (let i = 0; i < n; i++) out.push(offset(c, gauss(r) * sd, gauss(r) * sd)); return out; }
  function arcPoint(a, b, t) {             // point at fraction t on the great circle from a to b
    const om = Math.acos(Math.max(-1, Math.min(1, dot(a, b)))), s = Math.sin(om);
    const ka = Math.sin((1 - t) * om) / s, kb = Math.sin(t * om) / s;
    return norm([ka * a[0] + kb * b[0], ka * a[1] + kb * b[1], ka * a[2] + kb * b[2]]);
  }

  // ---------------- the data story ----------------
  // stored memories: topics A (small) and B (big), five other topics C to G, scattered noise.
  // insert batch: a strip of new memories between A and B (they merge).
  // forget: one column in the middle of that strip (the cluster splits again).
  const THETA = 0.16;                      // neighbourhood angle in radians
  const EPS = 1 - Math.cos(THETA);         // cosine distance threshold
  const MINPTS = 5;
  const COLS = 6, START = 0.12, STEP = 0.1, CUT = 2;   // the strip of new memories, and which column is forgotten
  const CENTERS = { A: dir(-30, 8), B: dir(30, -6), C: dir(-8, 44), D: dir(95, 18), E: dir(-120, -30), F: dir(170, 35), G: dir(-75, -50) };

  function makeData() {
    const r = rng(20261210);
    const P = [], group = [];
    const add = (pts, g) => pts.forEach((p) => { P.push(p); group.push(g); });
    add(blob(r, CENTERS.A, 26, 0.055), "A");
    add(blob(r, CENTERS.B, 200, 0.2), "B");
    add(blob(r, CENTERS.C, 40, 0.08), "C");
    add(blob(r, CENTERS.D, 55, 0.11), "D");
    add(blob(r, CENTERS.E, 45, 0.1), "E");
    add(blob(r, CENTERS.F, 40, 0.09), "F");
    add(blob(r, CENTERS.G, 35, 0.085), "G");
    // scattered noise, kept away from the A-B corridor so the story stays clean
    let tries = 0;
    while (P.filter((_, i) => group[i] === "noise").length < 70 && tries < 5000) {
      tries++;
      const p = norm([gauss(r), gauss(r), gauss(r)]);
      const mid = arcPoint(CENTERS.A, CENTERS.B, 0.5);
      if (Math.acos(dot(p, mid)) < 0.75) continue;
      let near = false; for (const q of P) if (dot(p, q) > Math.cos(THETA * 1.05)) { near = true; break; }
      if (near) continue;
      P.push(p); group.push("noise");
    }
    const n0 = P.length;
    // new memories: two rows along the great circle from A to B, one column every STEP radians
    const a = CENTERS.A, b = CENTERS.B, ang = Math.acos(dot(a, b));
    const nrm = norm(cross(a, b));         // perpendicular to the path
    const ins = [];
    for (let k = 0; k < COLS; k++) {
      const m = arcPoint(a, b, (START + STEP * k) / ang);
      for (const s of [-1, 1]) {
        const w = 0.026 * s;
        ins.push(norm([m[0] + w * nrm[0], m[1] + w * nrm[1], m[2] + w * nrm[2]]));
      }
    }
    ins.push(offset(arcPoint(a, b, 0.45), 0.0, 0.34));   // two loners in the batch (they stay noise)
    ins.push(offset(arcPoint(a, b, 0.3), 0.0, -0.38));
    add(ins, "new");
    // forget: one column of the strip
    return { P, group, n0, del: [n0 + 2 * CUT, n0 + 2 * CUT + 1], cols: COLS };
  }

  // ---------------- DBSCAN ----------------
  function neighbours(P, alive) {
    const n = P.length, nb = Array.from({ length: n }, () => []), c = Math.cos(THETA);
    for (let i = 0; i < n; i++) { if (!alive[i]) continue;
      for (let j = i + 1; j < n; j++) { if (!alive[j]) continue;
        if (1 - dot(P[i], P[j]) <= EPS + 1e-12 && dot(P[i], P[j]) >= c - 1e-12) { nb[i].push(j); nb[j].push(i); } } }
    return nb;
  }
  function dbscan(P, alive) {
    const n = P.length, nb = neighbours(P, alive);
    const count = nb.map((l, i) => (alive[i] ? l.length + 1 : 0));
    const core = count.map((c) => c >= MINPTS);
    const label = new Array(n).fill(-1); let L = 0;
    for (let i = 0; i < n; i++) {
      if (!core[i] || label[i] >= 0) continue;
      label[i] = L; const st = [i];
      while (st.length) { const p = st.pop(); for (const q of nb[p]) if (core[q] && label[q] < 0) { label[q] = L; st.push(q); } }
      L++;
    }
    for (let i = 0; i < n; i++) if (alive[i] && !core[i]) for (const q of nb[i]) if (core[q]) { label[i] = label[q]; break; }
    return { nb, count, core, label };
  }
  // same clustering: same cores, same core partition, same noise, borders attached to an adjacent core's cluster
  function sameClustering(P, alive, a, b) {
    const ref = dbscan(P, alive);
    for (const s of [a, b]) {
      const map = new Map(), back = new Map();
      for (let i = 0; i < P.length; i++) {
        if (!alive[i]) continue;
        if (s.core[i] !== ref.core[i]) return "core mismatch at " + i;
        if (!ref.core[i]) continue;
        const x = ref.label[i], y = s.label[i];
        if (map.has(x) && map.get(x) !== y) return "core partition mismatch at " + i;
        if (back.has(y) && back.get(y) !== x) return "core partition mismatch at " + i;
        map.set(x, y); back.set(y, x);
      }
      for (let i = 0; i < P.length; i++) {
        if (!alive[i] || ref.core[i]) continue;
        const coreNb = ref.nb[i].filter((q) => ref.core[q]);
        if (coreNb.length === 0) { if (s.label[i] !== -1) return "noise mismatch at " + i; continue; }
        if (!coreNb.some((q) => s.label[q] === s.label[i])) return "border mismatch at " + i;
      }
    }
    return null;
  }

  // ---------------- incremental insert (version D) ----------------
  function insertTrace(D) {
    const N = D.P.length;
    const aliveB = D.P.map((_, i) => i < D.n0), aliveA = D.P.map(() => true);
    const before = dbscan(D.P, aliveB);
    const newIdx = []; for (let i = D.n0; i < N; i++) newIdx.push(i);
    // step 1: distances new x stored (and new x new)
    const nbAll = neighbours(D.P, aliveA);
    const affected = new Set();
    for (const i of newIdx) for (const j of nbAll[i]) if (j < D.n0) affected.add(j);
    // step 2: counts
    const count = before.count.slice();
    for (const i of newIdx) count[i] = nbAll[i].length + 1;
    for (const j of affected) count[j] = nbAll[j].length + 1;
    const core = count.map((c, i) => c >= MINPTS && aliveA[i]);
    const promoted = [...affected].filter((j) => core[j] && !before.core[j]);
    const newCore = newIdx.filter((i) => core[i]);
    // step 3: union-find on cluster labels
    const label = before.label.slice(); let L = Math.max(-1, ...label) + 1;
    for (const i of [...newCore, ...promoted]) if (label[i] < 0 || !before.core[i]) label[i] = L++;
    const par = []; for (let k = 0; k < L; k++) par[k] = k;
    const find = (x) => { while (par[x] !== x) { par[x] = par[par[x]]; x = par[x]; } return x; };
    const merges = [];
    for (const i of [...newCore, ...promoted]) for (const j of nbAll[i]) if (core[j]) {
      const a = find(label[i]), b = find(label[j]); if (a !== b) {
        // keep the label of the bigger old cluster as root (like keeping the existing id)
        const sz = (r) => label.filter((l, k) => core[k] && find(l) === r).length;
        const [keep, gone] = sz(a) >= sz(b) ? [a, b] : [b, a];
        par[gone] = keep; merges.push([gone, keep]);
      } }
    const out = new Array(N).fill(-1);
    for (let i = 0; i < N; i++) if (core[i]) out[i] = find(label[i]);
    for (let i = 0; i < N; i++) if (!core[i]) {
      const c = nbAll[i].find((q) => core[q]);
      out[i] = c === undefined ? -1 : out[c];
    }
    // borders that were not affected keep their old core's cluster (mapped through the merge)
    for (let i = 0; i < D.n0; i++) if (!core[i] && !affected.has(i) && before.label[i] >= 0) out[i] = find(before.label[i]);
    const after = { nb: nbAll, count, core, label: out };
    return { before, after, newIdx, affected: [...affected], promoted, newCore, merges,
             check: sameClustering(D.P, aliveA, after, after) };
  }

  // ---------------- seeded delete (version E) ----------------
  function deleteTrace(D, S) {             // S = state after insert
    const N = D.P.length, del = new Set(D.del);
    const alive = D.P.map((_, i) => !del.has(i));
    const nb = S.nb.map((l, i) => (alive[i] ? l.filter((q) => alive[q]) : []));
    const count = nb.map((l, i) => (alive[i] ? l.length + 1 : 0));
    const core = count.map((c) => c >= MINPTS);
    const deletedCores = D.del.filter((i) => S.core[i]);
    const demoted = []; for (let i = 0; i < N; i++) if (alive[i] && S.core[i] && !core[i]) demoted.push(i);
    const lost = [...deletedCores, ...demoted];
    const lostSet = new Set(lost);
    const affClusters = new Set(lost.map((i) => S.label[i]));
    // seeds: remaining cores within eps of a lost core
    const seedSet = new Set();
    for (const l of lost) for (const q of S.nb[l]) if (alive[q] && core[q] && affClusters.has(S.label[q])) seedSet.add(q);
    const seeds = [...seedSet].sort((a, b) => a - b);
    // remaining cores of the affected clusters (what a rerun of those clusters would touch)
    const sCore = []; for (let i = 0; i < N; i++) if (alive[i] && core[i] && affClusters.has(S.label[i])) sCore.push(i);
    // parallel search: one group per seed, union-find on groups
    const T = seeds.length, par = seeds.map((_, k) => k);
    const find = (x) => { while (par[x] !== x) { par[x] = par[par[x]]; x = par[x]; } return x; };
    const owner = new Map(); seeds.forEach((s, k) => owner.set(s, k));
    let frontier = seeds.slice();
    const snap = (resolvedNow) => ({ owner: new Map([...owner].map(([p, g]) => [p, find(g)])), frontier: frontier.slice(), resolvedNow });
    const rounds = [snap(false)];
    const label = S.label.slice();
    let nextLabel = Math.max(-1, ...S.label) + 1;
    const done = new Set(); const relabeled = []; let splits = 0; const keepGroup = new Map(); const finishedGroups = [];
    let growing = new Set(seeds.map((_, k) => k));
    const status = () => {                  // per affected cluster: groups and growing groups
      const st = new Map();
      for (const [p, g] of owner) { const c = S.label[p], r = find(g);
        if (!st.has(c)) st.set(c, { groups: new Set(), grow: new Set() });
        st.get(c).groups.add(r); }
      for (const g of growing) { const r = find(g), s0 = seeds[g]; const c = S.label[s0]; if (st.has(c)) st.get(c).grow.add(r); }
      return st;
    };
    for (let guard = 0; guard < 200; guard++) {
      // check resolution before expanding (round 0 = only seeds)
      const st = status(); let any = false;
      for (const [c, s] of st) {
        if (done.has(c)) continue;
        if (s.groups.size === 1 || s.grow.size <= 1) {
          done.add(c); any = true;
          const keep = s.grow.size === 1 ? [...s.grow][0] : [...s.groups].sort((x, y) =>
            [...owner].filter(([, g]) => find(g) === y).length - [...owner].filter(([, g]) => find(g) === x).length)[0];
          keepGroup.set(c, keep);
          for (const g of s.groups) if (g !== keep) {
            splits++; const nl = nextLabel++; finishedGroups.push({ group: g, label: nl, cluster: c });
            for (const [p, gg] of owner) if (find(gg) === g) { label[p] = nl; relabeled.push(p); }
          }
        }
      }
      if (any) rounds[rounds.length - 1].resolvedNow = true;
      const active = frontier.filter((p) => !done.has(S.label[p]));
      if (active.length === 0) break;
      // one round: expand all frontiers at once (one matrix product on the GPU)
      const next = [], grewNow = new Set();
      for (const p of active) { const g = find(owner.get(p));
        for (const q of nb[p]) { if (!core[q] || !affClusters.has(S.label[q])) continue;
          if (!owner.has(q)) { owner.set(q, g); next.push(q); grewNow.add(g); }
          else { const a = find(owner.get(q)), b = find(g); if (a !== b) { par[a] = b; } } } }
      // a group is growing if it (or a group merged into it) found new points
      growing = new Set(); for (let k = 0; k < T; k++) if (grewNow.has(k) || [...grewNow].some((g) => find(g) === find(k))) growing.add(k);
      frontier = next;
      rounds.push(snap(false));
    }
    // demoted cores and borders near lost / relabelled cores get repaired
    const repairSet = new Set(demoted);
    const touch = new Set([...lost, ...relabeled]);
    for (const t of touch) for (const q of S.nb[t]) if (alive[q] && !core[q]) repairSet.add(q);
    for (const q of repairSet) { const c = nb[q].find((x) => core[x]); label[q] = c === undefined ? -1 : label[c]; }
    for (const i of del) label[i] = -1;
    const after = { nb, count, core, label };
    return { alive, del: D.del, deletedCores, demoted, lost, seeds, sCore, rounds, owner,
             visited: owner.size, splits, finishedGroups, keepGroup, relabeled, repaired: [...repairSet],
             affClusters: [...affClusters], after, check: sameClustering(D.P, alive, after, after) };
  }

  function build() {
    const D = makeData();
    const ins = insertTrace(D);
    const de = deleteTrace(D, ins.after);
    return { D, ins, de, THETA, EPS, MINPTS, CENTERS, dot, norm, cross, arcPoint, basis, rng };
  }
  return { build, dbscan, sameClustering, THETA, EPS, MINPTS, dot, norm, cross, arcPoint, basis, rng, dir };
});
