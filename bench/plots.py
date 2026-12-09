"""Make the figures from results/bench_full.json.

    python bench/plots.py results/bench_full.json results/figures
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

src = sys.argv[1] if len(sys.argv) > 1 else "results/bench_full.json"
out = sys.argv[2] if len(sys.argv) > 2 else "results/figures"
os.makedirs(out, exist_ok=True)
R = json.load(open(src))
ops = [r for r in R["ops"] if r["kind"] in ("insert", "delete")]

COL = {"A": "#7f7f7f", "B": "#1f77b4", "C": "#d98e04", "D": "#2a9d4b", "E": "#d62728", "E2": "#9467bd"}
plt.rcParams.update({"figure.dpi": 130, "axes.grid": True, "grid.alpha": 0.25, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 9})
ms = 1e3
info = R["info"]
sub = f"{info['gpu']}, {info['dim']}-d cosine, eps={info['eps']}, min_samples={info['min_samples']}"


def pick(kind, N):
    return sorted([r for r in ops if r["kind"] == kind and r["N"] == N], key=lambda r: r["b"])


Ns = sorted({r["N"] for r in ops})
show = [n for n in (20000, 100000) if n in Ns] or Ns[-2:]


def latency_fig(kind, fname, title, inc_label, inc_color):
    fig, axes = plt.subplots(1, len(show), figsize=(5.2 * len(show), 3.6), sharey=False)
    axes = [axes] if len(show) == 1 else axes
    for ax, N in zip(axes, show):
        rows = pick(kind, N)
        b = [r["b"] for r in rows]
        ax.plot(b, [r["t_inc"] * ms for r in rows], "o-", color=inc_color, label=inc_label, lw=2)
        if kind == "delete" and rows and "t_rebuild_mode" in rows[0]:
            ax.plot(b, [r["t_rebuild_mode"] * ms for r in rows], "s--", color=COL["E2"], label="E, rebuild mode")
        ax.plot(b, [r["t_gpu_rerun"] * ms for r in rows], "o-", color=COL["B"], label="B: full GPU rerun")
        if rows and "t_cpu_rerun_sklearn" in rows[0]:
            ax.plot(b, [r["t_cpu_rerun_sklearn"] * ms for r in rows], ":", color=COL["A"], lw=2, label="A: CPU rerun (scikit-learn)")
        c = [(r["b"], r["t_cpu_incremental"] * ms) for r in rows if "t_cpu_incremental" in r]
        if c:
            ax.plot(*zip(*c), "^-", color=COL["C"], label="C: CPU incremental")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("batch size (memories)"); ax.set_ylabel("time per update (ms)")
        ax.set_title(f"{N:,} memories")
    axes[0].legend(fontsize=7.5, frameon=False)
    fig.suptitle(f"{title}\n{sub}", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(out, fname)); plt.close(fig)


latency_fig("insert", "fig1_insert_latency.png", "Adding memories: update time", "D: GPU incremental insert", COL["D"])
latency_fig("delete", "fig2_delete_latency.png", "Forgetting memories: update time", "E: GPU delete (auto mode)", COL["E"])

# speedup against N for a fixed batch
fig, ax = plt.subplots(figsize=(5.2, 3.6))
for kind, color in (("insert", COL["D"]), ("delete", COL["E"])):
    for b, ls in ((10, "--"), (100, "-"), (1000, ":")):
        pts = sorted([(r["N"], r["speedup_vs_gpu_rerun"]) for r in ops if r["kind"] == kind and r["b"] == b])
        if pts:
            ax.plot(*zip(*pts), "o" + ls, color=color, label=f"{kind}, batch {b}", alpha=0.9)
ax.axhline(1, color="k", lw=0.8)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("memories stored"); ax.set_ylabel("speedup over full GPU rerun (x)")
ax.set_title("Incremental update vs full GPU rerun\n" + sub, fontsize=9)
ax.legend(fontsize=7, frameon=False, ncol=2)
fig.tight_layout(); fig.savefig(os.path.join(out, "fig3_speedup_vs_N.png")); plt.close(fig)

# step profile at the largest N, batch 100
N = max(Ns)
fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4))
for ax, kind in zip(axes, ("insert", "delete")):
    rows = [r for r in ops if r["kind"] == kind and r["N"] == N and r["b"] == 100]
    if not rows:
        continue
    st = {k: v * ms for k, v in rows[0]["steps"].items() if k != "total"}
    ax.barh(list(st.keys())[::-1], list(st.values())[::-1], color=COL["D"] if kind == "insert" else COL["E"])
    ax.set_xlabel("ms"); ax.set_title(kind)
fig.suptitle(f"Where the time goes (N={N:,}, batch 100)", fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(out, "fig4_step_profile.png")); plt.close(fig)

# crossover
fr = R.get("fraction", [])
if fr:
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for op, color in (("insert", COL["D"]), ("delete", COL["E"])):
        pts = sorted([(r["frac"] * 100, r["ratio"]) for r in fr if r["op"] == op])
        ax.plot(*zip(*pts), "o-", color=color, label=f"{op}: rerun time / incremental time")
    ax.axhline(1, color="k", lw=0.8)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("batch size (% of memory)"); ax.set_ylabel("speedup of incremental (x)")
    ax.set_title(f"Where incremental stops paying off (N={fr[0]['N']:,})", fontsize=9)
    ax.legend(fontsize=7.5, frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig5_crossover.png")); plt.close(fig)

# topic size
ts = R.get("topic_size", [])
if ts:
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4), sharey=True)
    for ax, b in zip(axes, (10, 100)):
        rows = sorted([r for r in ts if r["b"] == b], key=lambda r: r["topic_size"])
        if not rows:
            continue
        xs = [str(r["topic_size"]) for r in rows]
        w = 0.27
        pos = range(len(rows))
        ax.bar([p - w for p in pos], [r["t_seeded"] * ms for r in rows], w, color=COL["E"], label="E seeded search")
        ax.bar(list(pos), [r["t_rebuild"] * ms for r in rows], w, color=COL["E2"], label="E rebuild mode")
        ax.bar([p + w for p in pos], [r["t_rerun"] * ms for r in rows], w, color=COL["B"], label="B full rerun")
        ax.set_xticks(list(pos)); ax.set_xticklabels(xs)
        ax.set_xlabel("memories per topic"); ax.set_title(f"delete {b} memories, N={rows[0]['N']:,}")
    axes[0].set_ylabel("ms"); axes[0].legend(fontsize=7.5, frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig6_topic_size.png")); plt.close(fig)

# sliding window
w = R.get("window", {})
if w:
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for name, d in w.items():
        ax.plot([t * ms for t in d["per_step_s"]], label=f"{name} (mean {d['mean_s']*ms:.1f} ms)")
    first = next(iter(w.values()))
    ax.axhline(first["full_rerun_s"] * ms, color=COL["B"], ls="--", label=f"full GPU rerun ({first['full_rerun_s']*ms:.1f} ms)")
    ax.set_xlabel("step (forget oldest, learn newest)"); ax.set_ylabel("ms per step")
    ax.set_title(f"Sliding window of {first['N']:,} memories, batch {first['b']}", fontsize=9)
    ax.legend(fontsize=7.5, frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig7_sliding_window.png")); plt.close(fig)

print("figures in", out)
