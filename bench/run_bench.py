"""Benchmarks for versions A (CPU batch), B (GPU rerun), C (CPU incremental),
D (GPU insert) and E (GPU delete).

    PYTHONPATH=src python bench/run_bench.py --out results/bench.json
    PYTHONPATH=src python bench/run_bench.py --quick          # small, a few minutes

Timing uses float32 on the GPU.  Incremental results are checked against a
full GPU rerun on the same final memory (ARI on core points, noise equality).
Exactness against scikit-learn (float64) is covered by tests/.
"""
import argparse
import copy
import json
import statistics as st
import time

import numpy as np
import torch

from dyndbscan import CpuIncrementalDBSCAN, DynamicDBSCAN, compare, dbscan_cpu, make_memories

DIM, EPS, MINP, NOISE = 64, 0.03, 15, 0.1
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def mk(N, extra, seed=0, topics=None):
    X, topic, t = make_memories(N + extra, dim=DIM, n_topics=topics or max(5, N // 400),
                                noise_frac=NOISE, seed=seed)
    return X


def new_model(**kw):
    return DynamicDBSCAN(EPS, MINP, DIM, device=DEV, dtype=torch.float32, capacity=1 << 12,
                         tile_bytes=1 << 30, **kw)


def sync():
    if DEV == "cuda":
        torch.cuda.synchronize()


def peak_mem_mb(fn):
    """Run fn(); return (result, extra peak GPU memory in MB during fn)."""
    if DEV != "cuda":
        return fn(), 0.0
    sync(); base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    out = fn(); sync()
    return out, (torch.cuda.max_memory_allocated() - base) / 2**20


def full_rerun(model_with_points):
    """Version B on a model whose points are loaded; returns (seconds, steps)."""
    sync(); t0 = time.perf_counter()
    model_with_points._steps = {}
    model_with_points.recluster()
    sync()
    return time.perf_counter() - t0, dict(model_with_points._steps)


def agree(a_model, b_model):
    ia, la, ca = a_model.snapshot()
    ib, lb, cb = b_model.snapshot()
    assert np.array_equal(ia, ib)
    return compare(lb, cb, la, ca)


def med(xs):
    return float(st.median(xs))


def bench_ops(sizes, batches, reps, with_cpu_up_to, with_sklearn_up_to, rng_seed=1):
    rows = []
    for N in sizes:
        extra = max(batches)
        X = mk(N, extra)
        base = new_model()
        base.fit(X[:N])
        warm = base.clone(); warm.insert(X[N : N + 10]); warm.delete(base.snapshot()[0][:10])
        base_clusters = base.n_clusters()
        print(f"[N={N}] clusters={base_clusters}  fit {base.last['seconds']:.3f}s", flush=True)

        tA = None
        if N <= with_sklearn_up_to:
            la, ca, tA = dbscan_cpu(X[:N], EPS, MINP)
            ib, lb, cb = base.snapshot()
            ref = compare(la, ca, lb, cb)
            print(f"   A sklearn {tA:.2f}s ; B vs A: {ref}", flush=True)
            rows.append(dict(kind="base_check", N=N, tA=tA, **ref))
        cpu_base = None
        if N <= with_cpu_up_to:
            t0 = time.perf_counter()
            cpu_base = CpuIncrementalDBSCAN(EPS, MINP, DIM)
            for i in range(0, N, 500):
                cpu_base.insert(X[i : min(i + 500, N)])
            print(f"   C built in {time.perf_counter() - t0:.1f}s", flush=True)

        rng = np.random.default_rng(rng_seed)
        for b in batches:
            if b > N // 2:
                continue
            for op in ("insert", "delete"):
                tD, tB, mems, aff, fb_steps, ex, tR, seeds, rounds = [], [], [], [], [], [], [], [], []
                tS, modes, kcores = [], [], []
                steps = {}
                for r in range(reps):
                    m = base.clone()
                    if op == "insert":
                        newX = X[N : N + b]
                        _, mem = peak_mem_mb(lambda: m.insert(newX))
                        ref = base.clone(); ref._append(newX)
                    else:
                        ids = base.snapshot()[0]
                        victims = rng.choice(ids, size=b, replace=False)
                        _, mem = peak_mem_mb(lambda: m.delete(victims))
                        seeds.append(m.last.get("seeds", 0)); rounds.append(m.last.get("rounds", 0))
                        modes.append(m.last.get("mode", "none")); kcores.append(m.last.get("affected_cores", 0))
                        m2 = base.clone(); m2.delete(victims, mode="rebuild"); tR.append(m2.last["seconds"])
                        m3 = base.clone(); m3.delete(victims, mode="seeded"); tS.append(m3.last["seconds"])
                        rounds[-1] = m3.last.get("rounds", 0)
                        assert agree(m2, m)["exact"] and agree(m3, m)["exact"]
                        ref = base.clone()
                        ref.alive[ref._slots_of(victims)] = False   # same points removed, no incremental work
                        ref.n_alive -= b
                    tD.append(m.last["seconds"]); mems.append(mem); aff.append(m.last.get("affected", 0))
                    for k, v in m.last["steps"].items():
                        steps.setdefault(k, []).append(v)
                    tb, bsteps = full_rerun(ref)
                    tB.append(tb)
                    ex.append(agree(m, ref))
                rec = dict(kind=op, N=N, b=b, t_inc=med(tD), t_inc_all=tD, t_gpu_rerun=med(tB),
                           speedup_vs_gpu_rerun=med(tB) / med(tD), peak_mb=med(mems),
                           affected=med(aff), steps={k: med(v) for k, v in steps.items()},
                           rerun_steps=bsteps,
                           exact_all=all(e["exact"] for e in ex),
                           min_ari_core=min(e["ari_core"] for e in ex),
                           min_ari_all=min(e["ari_all"] for e in ex))
                if tR:
                    rec["t_rebuild_mode"] = med(tR); rec["t_seeded_mode"] = med(tS)
                    rec["seeds"] = med(seeds); rec["rounds"] = med(rounds); rec["affected_cores"] = med(kcores)
                    rec["auto_modes"] = modes
                    rec["t_best_fixed_mode"] = min(med(tR), med(tS))
                if tA is not None:
                    rec["t_cpu_rerun_sklearn"] = tA
                    rec["speedup_vs_sklearn"] = tA / med(tD)
                if cpu_base is not None and b <= 1000:
                    c = copy.deepcopy(cpu_base)
                    if op == "insert":
                        c.insert(X[N : N + b])
                    else:
                        ids = c.snapshot()[0]
                        c.delete(rng.choice(ids, size=b, replace=False))
                    rec["t_cpu_incremental"] = c.last["seconds"]
                    rec["speedup_vs_cpu_inc"] = c.last["seconds"] / med(tD)
                rows.append(rec)
                print(f"   {op:6s} b={b:5d}  inc {med(tD)*1e3:9.2f} ms | gpu rerun {med(tB)*1e3:9.2f} ms "
                      f"| x{rec['speedup_vs_gpu_rerun']:6.1f} | affected {rec['affected']:.0f} "
                      f"| exact {rec['exact_all']} (ARIcore {rec['min_ari_core']:.4f}) | peak {med(mems):.0f} MB"
                      + (f" | auto chose {max(set(modes), key=modes.count)} | seeded {rec['t_seeded_mode']*1e3:.1f} ms"
                         f" | rebuild {rec['t_rebuild_mode']*1e3:.1f} ms | k {rec['affected_cores']:.0f} seeds {rec['seeds']:.0f}"
                         f" rounds {rec['rounds']:.0f}" if tR else "")
                      + (f" | sklearn x{rec['speedup_vs_sklearn']:.0f}" if tA else "")
                      + (f" | cpu-inc x{rec['speedup_vs_cpu_inc']:.0f}" if 'speedup_vs_cpu_inc' in rec else ""),
                      flush=True)
    return rows


def bench_fraction(N, fracs, reps):
    """Where does incremental stop paying off?  Delete / insert a growing fraction of memory."""
    rows = []
    X = mk(N, int(N * max(fracs)) + 10)
    base = new_model(); base.fit(X[:N])
    warm = base.clone(); warm.delete(base.snapshot()[0][:10])
    rng = np.random.default_rng(3)
    for f in fracs:
        b = max(1, int(N * f))
        for op in ("delete", "insert"):
            tI, tB, aff, tR, tF, fbs = [], [], [], [], [], []
            for r in range(reps):
                m = base.clone()
                if op == "insert":
                    m.insert(X[N : N + b]); ref = base.clone(); ref._append(X[N : N + b])
                else:
                    victims = rng.choice(base.snapshot()[0], size=b, replace=False)
                    m.delete(victims)
                    m2 = base.clone(); m2.delete(victims, mode="rebuild"); tR.append(m2.last["seconds"])
                    mf = base.clone(); mf.fallback_frac = 0.3; mf.delete(victims)
                    tF.append(mf.last["seconds"]); fbs.append(bool(mf.last.get("fallback")))
                    ref = base.clone(); ref.alive[ref._slots_of(victims)] = False; ref.n_alive -= b
                tI.append(m.last["seconds"]); aff.append(m.last.get("affected", 0))
                tB.append(full_rerun(ref)[0])
            rows.append(dict(kind="fraction", op=op, N=N, frac=f, b=b, t_inc=med(tI), t_rerun=med(tB),
                             t_rebuild_mode=med(tR) if tR else None,
                             t_with_fallback=med(tF) if tF else None, fallback_used=any(fbs) if fbs else None,
                             ratio=med(tB) / med(tI), affected=med(aff), affected_frac=med(aff) / N))
            print(f"   {op:6s} {f*100:5.1f}% of memory (b={b}): inc {med(tI)*1e3:8.1f} ms | rerun {med(tB)*1e3:8.1f} ms "
                  f"| x{rows[-1]['ratio']:.2f} | touched {med(aff)/N*100:.0f}%"
                  + (f" | rebuild-mode {med(tR)*1e3:.1f} ms | with fallback(0.3) {med(tF)*1e3:.1f} ms"
                     f" used={any(fbs)}" if tR else ""), flush=True)
    return rows


def bench_topic_size(N, topic_counts, batches, reps):
    """Deletion cost against topic size: few big topics vs many small ones."""
    rows = []
    rng = np.random.default_rng(5)
    for T in topic_counts:
        X = mk(N, 10, topics=T)
        base = new_model(); base.fit(X[:N])
        warm = base.clone(); warm.delete(base.snapshot()[0][:10])
        size = int(N * (1 - NOISE) / T)
        for b in batches:
            tS, tR, tB, tA, seeds, rounds, aff, kc, modes = [], [], [], [], [], [], [], [], []
            for r in range(reps):
                victims = rng.choice(base.snapshot()[0], size=b, replace=False)
                ma = base.clone(); ma.delete(victims)                       # auto (default)
                m = base.clone(); m.delete(victims, mode="seeded")
                m2 = base.clone(); m2.delete(victims, mode="rebuild")
                ref = base.clone(); ref.alive[ref._slots_of(victims)] = False; ref.n_alive -= b
                tA.append(ma.last["seconds"]); tS.append(m.last["seconds"]); tR.append(m2.last["seconds"])
                tB.append(full_rerun(ref)[0])
                seeds.append(ma.last.get("seeds", 0)); rounds.append(m.last.get("rounds", 0))
                aff.append(m2.last.get("affected", 0)); kc.append(ma.last.get("affected_cores", 0))
                modes.append(ma.last.get("mode", "none"))
                assert agree(m, ref)["exact"] and agree(m2, ref)["exact"] and agree(ma, ref)["exact"]
            rows.append(dict(kind="topic_size", N=N, topics=T, topic_size=size, b=b, t_auto=med(tA), t_seeded=med(tS),
                             t_rebuild=med(tR), t_rerun=med(tB), seeds=med(seeds), rounds=med(rounds),
                             affected_cores=med(kc), rebuild_affected=med(aff), auto_modes=modes))
            print(f"   topics={T:4d} (~{size:5d} each) delete b={b:5d}: auto[{max(set(modes), key=modes.count)}] "
                  f"{med(tA)*1e3:7.1f} ms | seeded {med(tS)*1e3:7.1f} | rebuild {med(tR)*1e3:7.1f} | "
                  f"full rerun {med(tB)*1e3:7.1f} | k {med(kc):.0f} seeds {med(seeds):.0f}, rounds {med(rounds):.0f}",
                  flush=True)
    return rows


def bench_window(N, b, steps, fallback_frac):
    """Agent memory stream: forget the oldest b, learn b new, repeat."""
    X = mk(N, steps * b + 10)
    out = {}
    for name, fb in (("incremental", None), ("incremental+fallback", fallback_frac)):
        m = new_model(fallback_frac=fb); m.fit(X[:N])
        warm = m.clone(); warm.delete(m.snapshot()[0][:5]); warm.insert(X[N : N + 5])
        per, fbs = [], 0
        for s in range(steps):
            old = m.snapshot()[0][:b]          # oldest = smallest memory ids
            m.delete(old); t_del = m.last["seconds"]; fbs += int(m.last.get("fallback", False))
            m.insert(X[N + s * b : N + (s + 1) * b]); t_ins = m.last["seconds"]; fbs += int(m.last.get("fallback", False))
            per.append(t_del + t_ins)
        ref = m.clone(); tb, _ = full_rerun(ref)
        ex = agree(m, ref)
        out[name] = dict(per_step_s=per, mean_s=float(np.mean(per)), full_rerun_s=tb, exact=ex["exact"],
                         ari_core=ex["ari_core"], fallbacks=fbs, N=N, b=b, steps=steps)
        print(f"   window {name}: mean {np.mean(per)*1e3:.1f} ms/step vs full rerun {tb*1e3:.1f} ms | "
              f"final exact={ex['exact']} fallbacks={fbs}", flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/bench.json")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--sizes", type=int, nargs="*")
    ap.add_argument("--batches", type=int, nargs="*")
    ap.add_argument("--reps", type=int)
    ap.add_argument("--only-ops", action="store_true", help="skip fraction sweep and window stream")
    ap.add_argument("--no-cpu", action="store_true")
    args = ap.parse_args()

    if args.quick:
        sizes, batches, reps = [3000, 6000], [1, 10, 100, 1000], 3
        cpu_up, skl_up, frac_N, win = 6000, 6000, 6000, (6000, 200, 10)
    else:
        sizes, batches, reps = args.sizes or [5000, 10000, 20000, 40000, 100000], [1, 10, 100, 1000, 5000], 5
        cpu_up, skl_up, frac_N, win = 20000, 40000, 20000, (20000, 500, 30)
    if args.batches:
        batches = args.batches
    if args.reps:
        reps = args.reps
    if args.no_cpu:
        cpu_up = 0
    fracs = [0.0005, 0.002, 0.01, 0.03, 0.1, 0.2, 0.4, 0.7]

    info = dict(device=DEV, gpu=torch.cuda.get_device_name(0) if DEV == "cuda" else "cpu",
                torch=torch.__version__, eps=EPS, min_samples=MINP, dim=DIM, noise_frac=NOISE)
    print(info)
    res = dict(info=info)
    print("== latency vs batch size"); res["ops"] = bench_ops(sizes, batches, reps, cpu_up, skl_up)
    if not args.only_ops:
        print("== topic size sweep (deletion)")
        res["topic_size"] = bench_topic_size(*((6000, [60, 15, 5], [1, 10, 100], 3) if args.quick
                                               else (40000, [100, 20, 5, 2], [1, 10, 100, 1000], 5)))
        print("== fraction sweep (crossover)"); res["fraction"] = bench_fraction(frac_N, fracs, reps)
        print("== sliding window stream"); res["window"] = bench_window(*win, fallback_frac=0.3)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)
    print("saved", args.out)
