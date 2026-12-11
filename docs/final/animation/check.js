// node docs/final/animation/check.js  -> prints the story facts and writes check_data.json for sklearn
const fs = require("fs");
const path = require("path");
const DB = require("./dbscan.js");

const ins = DB.insertTrace(DB.insertData());
const before = ins.before, after = ins.after;
const clustersBefore = new Set(before.label.slice(0, ins.n0).filter((l) => l >= 0)).size;
const clustersAfter = new Set(after.label.filter((l) => l >= 0)).size;
console.log("INSERT  points", ins.P.length, "new", ins.P.length - ins.n0,
  "| clusters", clustersBefore, "->", clustersAfter,
  "| affected", ins.affected.length, "promoted", ins.promoted.length, "new cores", ins.newCore.length,
  "| check vs full rerun:", ins.check || "OK");

const de = DB.deleteTrace(DB.deleteData());
const cb = new Set(de.before.label.filter((l) => l >= 0)).size;
const ca = new Set(de.after.label.filter((l, i) => de.alive[i] && l >= 0)).size;
const coresAff = de.sCore.length;
console.log("DELETE  points", de.P.length, "forgotten", de.del.length, "| clusters", cb, "->", ca,
  "| lost cores", de.lost.length, "(demoted", de.demoted.length + ")", "seeds", de.seeds.length,
  "| rounds", de.rounds.length - 1, "visited", de.visited, "of", coresAff, "remaining cores",
  "| splits", de.splits, "relabelled", de.relabeled.length, "border repaired", de.repaired.length,
  "| check vs full rerun:", de.check || "OK");
de.rounds.forEach((r, i) => console.log("   round", i, "visited", r.owner.size, "frontier", r.frontier.length,
  "groups", new Set(r.owner.values()).size, r.resolvedNow ? "RESOLVED" : ""));

fs.writeFileSync(path.join(__dirname, "check_data.json"), JSON.stringify({
  insert: { P: ins.P, n0: ins.n0, eps: ins.eps, minPts: ins.minPts, labels: ins.after.label, core: ins.after.core,
            labels_before: ins.before.label, core_before: ins.before.core },
  delete: { P: de.P, del: de.del, eps: de.eps, minPts: de.minPts, labels: de.after.label, core: de.after.core,
            labels_before: de.before.label, core_before: de.before.core },
}));
if (ins.check || de.check || clustersAfter >= clustersBefore || de.splits !== 1) { console.log("STORY CHECK FAILED"); process.exit(1); }
console.log("story OK: insertion merges clusters, deletion splits one, both equal a full rerun");
