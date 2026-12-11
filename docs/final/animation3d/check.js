// node check.js -> prints the story facts, fails if the story or the exactness check breaks,
// and writes check_data.json (points + labels) for the scikit-learn comparison in check_sklearn.py
const fs = require("fs"), path = require("path");
const E = require("./engine.js");
const W = E.build(), { D, ins, de } = W;
const cl = (lab, core, alive) => new Set(lab.filter((l, i) => (!alive || alive[i]) && l >= 0)).size;
const g = (i) => D.group[i];
const byGroup = (idx) => { const m = {}; idx.forEach((i) => (m[g(i)] = (m[g(i)] || 0) + 1)); return JSON.stringify(m); };
const nNew = D.P.length - D.n0;
console.log("points", D.P.length, "stored", D.n0, "new", nNew, "theta", W.THETA, "eps", W.EPS.toFixed(5), "minPts", W.MINPTS);
// cluster membership of A and B before insert
const lb = ins.before.label;
const labsOf = (grp, lab) => [...new Set(D.P.map((_, i) => i).filter((i) => g(i) === grp).map((i) => lab[i]))];
for (const k of ["A", "B", "C", "D", "E", "F", "G"]) console.log("  before", k, "labels", JSON.stringify(labsOf(k, lb)));
console.log("  noise labels before", JSON.stringify(labsOf("noise", lb).slice(0, 10)));
console.log("INSERT clusters", cl(lb.slice(0, D.n0)), "->", cl(ins.after.label),
  "| affected", ins.affected.length, byGroup(ins.affected), "| promoted", ins.promoted.length, byGroup(ins.promoted),
  "| new cores", ins.newCore.length, "of", nNew, "| merges", JSON.stringify(ins.merges), "| exact:", ins.check || "OK");
console.log("  after A labels", JSON.stringify(labsOf("A", ins.after.label)), "B", JSON.stringify(labsOf("B", ins.after.label)),
  "new", JSON.stringify(labsOf("new", ins.after.label)));
console.log("DELETE forgotten", de.del.length, "deleted cores", de.deletedCores.length, "demoted", de.demoted.length, byGroup(de.demoted),
  "| lost", de.lost.length, "| seeds", de.seeds.length, "| affected clusters", JSON.stringify(de.affClusters),
  "| rounds", de.rounds.length - 1, "| visited", de.visited, "of", de.sCore.length, "remaining cores",
  "| splits", de.splits, "| relabelled", de.relabeled.length, "| repaired", de.repaired.length, "| exact:", de.check || "OK");
de.rounds.forEach((r, i) => console.log("   round", i, "visited", r.owner.size, "frontier", r.frontier.length,
  "groups", new Set(r.owner.values()).size, r.resolvedNow ? "RESOLVED" : ""));
console.log("  after delete A labels", JSON.stringify(labsOf("A", de.after.label)), "B", JSON.stringify(labsOf("B", de.after.label)));
const aliveA = D.P.map(() => true);
console.log("clusters after delete", cl(de.after.label, null, de.alive));
fs.writeFileSync(path.join(__dirname, "check_data.json"), JSON.stringify({
  P: D.P, n0: D.n0, del: D.del, eps: W.EPS, minPts: W.MINPTS,
  states: {
    before: { alive: D.P.map((_, i) => i < D.n0), label: ins.before.label, core: ins.before.core },
    after_insert: { alive: aliveA, label: ins.after.label, core: ins.after.core },
    after_delete: { alive: de.alive, label: de.after.label, core: de.after.core },
  },
}));
const bad = ins.check || de.check || de.splits !== 1 || ins.merges.length < 1 ||
  labsOf("A", ins.after.label).filter((l) => l >= 0).join() !== labsOf("B", ins.after.label).filter((l) => l >= 0).join();
if (bad) { console.log("STORY CHECK FAILED"); process.exit(1); }
console.log("story OK");
