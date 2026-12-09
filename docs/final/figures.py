"""Figures for the final deck (illustrative, monochrome + one red accent).

Run:  .venv-slides/Scripts/python docs/final/figures.py
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import DBSCAN

HERE = os.path.dirname(os.path.abspath(__file__))
IMG = os.path.join(HERE, "img")
SKILL = os.path.expanduser(
    "~/.claude/skills/synced/1c07c958-6554-4f45-a85c-03720a8fd10b_8f8ceb56-0ade-4bfc-a2ec-79402f2f4a49/"
    "lab-research-slides/scripts")
sys.path.insert(0, SKILL)
from eq_render import render  # noqa: E402

INK, GREY, FAINT, RED = "#1F1F1F", "#6B6B6B", "#C4C4C4", "#8D021F"
plt.rcParams.update({"font.family": "Arial", "font.size": 15})


def split_example():
    """Two dense groups joined by a thin bridge; forgetting 3 bridge memories splits the cluster."""
    rng = np.random.default_rng(3)
    a = rng.normal([0.0, 0.0], 0.35, (45, 2))
    b = rng.normal([4.6, 0.3], 0.35, (45, 2))
    bridge = np.column_stack([np.linspace(0.9, 3.7, 13), np.linspace(0.05, 0.25, 13)])
    noise = rng.uniform([-1.2, -1.6], [5.8, 1.9], (9, 2))
    X = np.vstack([a, b, bridge, noise])
    eps, minp = 0.5, 3
    remove = np.arange(90 + 5, 90 + 8)          # three memories in the middle of the bridge
    keep = np.setdiff1d(np.arange(len(X)), remove)

    lab0 = DBSCAN(eps=eps, min_samples=minp).fit(X).labels_
    lab1 = np.full(len(X), -2)
    lab1[keep] = DBSCAN(eps=eps, min_samples=minp).fit(X[keep]).labels_
    n0 = len(set(lab0) - {-1})
    n1 = len(set(lab1[keep]) - {-1})
    assert n0 == 1 and n1 == 2, (n0, n1)

    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2), dpi=200)
    for ax, lab, title in ((axs[0], lab0, "Before: one cluster"),
                           (axs[1], lab1, "After forgetting 3 memories: two clusters")):
        ids = sorted(set(lab[lab >= 0]))
        styles = {}
        if len(ids) == 1:
            styles[ids[0]] = dict(c=INK, marker="o")
        else:   # left cluster black, right cluster hollow
            left = min(ids, key=lambda c: X[lab == c, 0].mean())
            for c in ids:
                styles[c] = dict(c=INK, marker="o") if c == left else dict(facecolors="white", edgecolors=INK, marker="o")
        for c in ids:
            m = lab == c
            ax.scatter(X[m, 0], X[m, 1], s=34, linewidths=1.2, **styles[c])
        m = lab == -1
        ax.scatter(X[m, 0], X[m, 1], s=18, c=FAINT, marker="o")
        if lab is lab1:
            ax.scatter(X[remove, 0], X[remove, 1], s=120, c=RED, marker="x", linewidths=2.6)
        ax.set_title(title, fontsize=17, color=INK, pad=10)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color(FAINT)
        ax.set_xlim(-1.5, 6.1); ax.set_ylim(-1.9, 2.2)
    fig.tight_layout(w_pad=2.5)
    fig.savefig(os.path.join(IMG, "split_example.png"), bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def search_rounds():
    """One chain cluster, one lost core.  Two searches start at its neighbors (the seeds)."""
    nl, nr = 3, 14                      # remaining cores left / right of the lost core
    xs = np.arange(-nl, nr + 1)         # 0 = lost core
    rows = [("Round 0", 0), ("Round 1", 1), ("Round 3: stop", 3)]
    fig, ax = plt.subplots(figsize=(12, 3.6), dpi=200)
    for r, (name, k) in enumerate(rows):
        y = -r * 1.0
        ax.plot([xs[0], xs[-1]], [y, y], color=FAINT, lw=1.2, zorder=0)
        left_seen = [x for x in xs if -1 - min(k, nl - 1) <= x <= -1]
        right_seen = [x for x in xs if 1 <= x <= 1 + k]
        for x in xs:
            if x == 0:
                ax.scatter([x], [y], s=150, c=RED, marker="x", linewidths=2.8, zorder=3)
            elif x in left_seen:
                ax.scatter([x], [y], s=110, c=INK, marker="o", zorder=3)
            elif x in right_seen:
                ax.scatter([x], [y], s=110, facecolors=GREY, edgecolors=GREY, marker="o", zorder=3)
            else:
                ax.scatter([x], [y], s=110, facecolors="white", edgecolors=GREY, linewidths=1.3, marker="o", zorder=3)
        # frontier rings
        if k < 3:
            for x in (-1 - k, 1 + k):
                ax.scatter([x], [y], s=380, facecolors="none", edgecolors=INK, linewidths=1.4, zorder=2)
        else:
            ax.scatter([1 + k], [y], s=380, facecolors="none", edgecolors=INK, linewidths=1.4, zorder=2)
        ax.text(-nl - 1.0, y, name, ha="right", va="center", fontsize=16, color=INK)
    ax.text(-2, -2.62, "left search: complete piece → new label", ha="center", va="top", fontsize=14, color=INK)
    ax.text(5.5, -2.62, "right search: still growing → keeps the old label; the rest is never visited",
            ha="left", va="top", fontsize=14, color=GREY)
    ax.text(0, 0.42, "lost core", ha="center", va="bottom", fontsize=14, color=RED)
    ax.set_xlim(-nl - 5.2, nr + 0.6); ax.set_ylim(-3.1, 0.9)
    ax.axis("off")
    fig.savefig(os.path.join(IMG, "search_rounds.png"), bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def window_fig():
    """Sliding window: each step adds the newest b memories and forgets the oldest b."""
    fig, ax = plt.subplots(figsize=(12, 1.9), dpi=200)
    n = 22
    for i in range(n):
        if i < 3:
            fc, ec = "white", RED
        elif i >= n - 3:
            fc, ec = INK, INK
        else:
            fc, ec = "#E6E6E6", GREY
        ax.add_patch(plt.Rectangle((i, 0), 0.86, 0.86, facecolor=fc, edgecolor=ec, lw=1.6))
    ax.add_patch(plt.Rectangle((3 - 0.12, -0.14), (n - 3) + 0.1, 1.14, facecolor="none", edgecolor=INK, lw=1.2, ls="--"))
    ax.text(1.4, -0.35, r"forget oldest $b$  ($R_t$)", ha="center", va="top", fontsize=14, color=RED)
    ax.text(n - 1.6, -0.35, r"add newest $b$  ($\Delta M_t$)", ha="center", va="top", fontsize=14, color=INK)
    ax.text((n + 3) / 2 - 0.5, 1.12, "memory bank B keeps the last W memories", ha="center", va="bottom", fontsize=14, color=GREY)
    ax.annotate("", xy=(n + 0.9, 0.43), xytext=(n - 0.05, 0.43), arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.5))
    ax.text(n + 1.05, 0.43, "time", va="center", fontsize=14, color=GREY)
    ax.set_xlim(-0.3, n + 2.6); ax.set_ylim(-1.0, 1.6); ax.axis("off")
    fig.savefig(os.path.join(IMG, "window.png"), bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def equations():
    render([(r"$L_t$", "lost cores", True), (r"$=$",),
            (r"$\{x \in \mathrm{Core}:$", "core before the update"),
            (r"$x \in R_t$", "forgotten"), (r"$\mathrm{or}$",),
            (r"$|N_\varepsilon(x)| < \mathrm{MinPts}\}$", "too few neighbors left")],
           os.path.join(IMG, "eq_lost.png"))
    render([(r"$Z_t$", "seeds"), (r"$=$",),
            (r"$\{y \in \mathrm{Core} \setminus L_t:$", "remaining cores"),
            (r"$\min_{p \in L_t}\, d(y,p) \leq \varepsilon\}$", "next to a lost core")],
           os.path.join(IMG, "eq_seed.png"))


# ------------------------------------------------------------ results (real runs)
BENCH = os.path.join(os.path.dirname(os.path.dirname(HERE)), "results", "bench_full.json")


def _style(ax, xlabel, ylabel):
    ax.set_xlabel(xlabel, color=INK); ax.set_ylabel(ylabel, color=INK)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GREY)
    ax.tick_params(colors=INK)
    ax.grid(True, which="major", color="#E6E6E6", lw=0.8)
    ax.set_axisbelow(True)


def _save(fig, name):
    fig.savefig(os.path.join(IMG, name), bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def results_figs():
    import json
    d = json.load(open(BENCH, encoding="utf-8"))
    ops = [r for r in d["ops"] if r["kind"] in ("insert", "delete")]

    # 1. latency vs batch size at N = 40,000
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.0), dpi=200, sharey=True)
    for ax, kind, name, ver in ((axs[0], "insert", "Add a batch", "D"), (axs[1], "delete", "Forget a batch", "E")):
        rs = sorted([r for r in ops if r["kind"] == kind and r["N"] == 40000], key=lambda r: r["b"])
        b = [r["b"] for r in rs]
        inc = [r["t_inc"] * 1e3 for r in rs]
        rer = [r["t_gpu_rerun"] * 1e3 for r in rs]
        ax.plot(b, rer, color=GREY, ls="--", marker="s", ms=6, lw=2, label="B: full GPU rerun")
        ax.plot(b, inc, color=INK, marker="o", ms=7, lw=2.4, label=f"{ver}: incremental")
        for x, y1, y2 in zip(b, inc, rer):
            ax.text(x, y1 / 1.45, f"{y2 / y1:.0f}×" if y2 / y1 >= 10 else f"{y2 / y1:.1f}×",
                    ha="center", va="top", fontsize=13, color=INK)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_title(name, fontsize=17, color=INK)
        _style(ax, "batch size b (memories)", "time per update (ms)" if kind == "insert" else "")
        ax.set_ylim(1, 1500)
        ax.legend(frameon=False, fontsize=13, loc="upper left", ncol=2)
    fig.tight_layout(w_pad=2.5)
    _save(fig, "res_latency.png")

    # 2. speedup vs memory size
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.0), dpi=200, sharey=True)
    shades = {1: INK, 10: "#4A4A4A", 100: "#8A8A8A", 1000: "#BDBDBD"}
    marks = {1: "o", 10: "s", 100: "^", 1000: "D"}
    for ax, kind, name in ((axs[0], "insert", "Add (D vs B)"), (axs[1], "delete", "Forget (E vs B)")):
        for bb in (1, 10, 100, 1000):
            rs = sorted([r for r in ops if r["kind"] == kind and r["b"] == bb], key=lambda r: r["N"])
            ax.plot([r["N"] for r in rs], [r["speedup_vs_gpu_rerun"] for r in rs], color=shades[bb],
                    marker=marks[bb], ms=7, lw=2.2, label=f"b = {bb:,}")
        ax.axhline(1, color=RED, lw=1.2, ls=":")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xticks([5000, 10000, 20000, 40000, 100000])
        ax.set_xticklabels(["5k", "10k", "20k", "40k", "100k"])
        ax.minorticks_off()
        ax.set_title(name, fontsize=17, color=INK)
        _style(ax, "memories in the bank N", "speedup over full GPU rerun" if kind == "insert" else "")
        ax.set_ylim(0.5, 400)
    axs[1].text(100000, 0.93, "break-even", color=RED, fontsize=13, va="top", ha="right")
    axs[0].legend(frameon=False, fontsize=13, loc="upper left")
    fig.tight_layout(w_pad=2.5)
    _save(fig, "res_speedup.png")

    # 3. crossover: fraction of memory updated at once (N = 20,000)
    fig, ax = plt.subplots(figsize=(12, 3.9), dpi=200)
    for op, col, mk, lab in (("insert", GREY, "s", "add (D)"), ("delete", INK, "o", "forget (E)")):
        rs = sorted([r for r in d["fraction"] if r["op"] == op], key=lambda r: r["frac"])
        ax.plot([r["frac"] * 100 for r in rs], [r["ratio"] for r in rs], color=col, marker=mk, ms=7, lw=2.4, label=lab)
    ax.axhline(1, color=RED, lw=1.2, ls=":")
    ax.axvline(30, color=GREY, lw=1.2, ls="--")
    ax.text(28, 13, "fallback threshold f = 0.3", color=GREY, fontsize=13, va="top", ha="right")
    ax.text(0.3, 1.06, "break-even: slower than a full rerun below this line", color=RED, fontsize=13, va="bottom")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks([0.1, 1, 10, 30, 70]); ax.set_xticklabels(["0.1%", "1%", "10%", "30%", "70%"])
    ax.set_yticks([0.5, 1, 2, 5, 10]); ax.set_yticklabels(["0.5×", "1×", "2×", "5×", "10×"])
    ax.minorticks_off()
    ax.set_ylim(0.4, 16)
    _style(ax, "share of the bank updated in one batch", "speedup over full GPU rerun")
    ax.legend(frameon=False, fontsize=14, loc="lower left")
    _save(fig, "res_crossover.png")

    # 4. split search vs rebuild of the affected clusters (N = 40,000)
    ts = d["topic_size"]
    fig, axs = plt.subplots(1, 2, figsize=(12, 3.9), dpi=200, sharey=True)
    for ax, bb in ((axs[0], 1), (axs[1], 10)):
        rs = sorted([r for r in ts if r["b"] == bb], key=lambda r: r["topic_size"])
        x = np.arange(len(rs)); w = 0.38
        ax.bar(x - w / 2, [r["t_seeded"] * 1e3 for r in rs], w, color=INK, label="seeded split search")
        ax.bar(x + w / 2, [r["t_rebuild"] * 1e3 for r in rs], w, color="#BDBDBD", label="rebuild affected clusters")
        for i, r in enumerate(rs):
            if r["t_seeded"] < r["t_rebuild"]:
                ax.text(i, r["t_rebuild"] * 1e3 + 3, f"seeded\n{r['t_rebuild'] / r['t_seeded']:.1f}× faster",
                        ha="center", va="bottom", fontsize=12, color=RED)
        ax.set_xticks(x); ax.set_xticklabels([f"{r['topic_size']:,}" for r in rs])
        ax.set_title(f"Forget b = {bb}", fontsize=17, color=INK)
        _style(ax, "memories per topic", "time per deletion (ms)" if bb == 1 else "")
        ax.grid(False, axis="x")
    axs[0].legend(frameon=False, fontsize=13, loc="upper left")
    axs[0].set_ylim(0, 105)
    fig.tight_layout(w_pad=2.5)
    _save(fig, "res_split.png")

    # 5. sliding-window stream (N = 20,000, b = 500 per step)
    w = d["window"]["incremental"]
    fig, ax = plt.subplots(figsize=(7.2, 3.9), dpi=200)
    steps = np.arange(1, len(w["per_step_s"]) + 1)
    ax.plot(steps, np.array(w["per_step_s"]) * 1e3, color=INK, marker="o", ms=5, lw=2.2,
            label="E + D: forget 500, add 500")
    ax.axhline(w["full_rerun_s"] * 1e3, color=GREY, ls="--", lw=2, label="B: one full GPU rerun")
    ax.set_ylim(0, 60)
    _style(ax, "step of the stream", "time per step (ms)")
    ax.legend(frameon=False, fontsize=13, loc="lower right")
    _save(fig, "res_stream.png")


def extra_figs():
    import json
    d = json.load(open(BENCH.replace("bench_full", "bench_extra"), encoding="utf-8"))

    # real text embeddings: speedup over a full GPU rerun, main setting
    fig, axs = plt.subplots(1, 2, figsize=(12, 3.9), dpi=200, sharey=True)
    for ax, name, title in ((axs[0], "main", "20 Newsgroups, ε = 0.40 (50 topics)"),
                            (axs[1], "dense", "20 Newsgroups, ε = 0.45 (42 topics, larger)")):
        ops = d["real"][name]["ops"]
        bs = sorted({r["b"] for r in ops if r["kind"] in ("insert", "delete")})
        x = np.arange(len(bs)); w = 0.38
        for off, kind, col, lab in ((-w / 2, "insert", INK, "add (D)"), (w / 2, "delete", RED, "forget (E)")):
            v = [next(r["speedup_vs_gpu_rerun"] for r in ops if r["kind"] == kind and r["b"] == b) for b in bs]
            ax.bar(x + off, v, w, color=col, label=lab)
            for xi, vi in zip(x + off, v):
                ax.text(xi, vi + 0.8, f"{vi:.0f}×" if vi >= 10 else f"{vi:.1f}×", ha="center", va="bottom",
                        fontsize=12, color=INK)
        ax.set_xticks(x); ax.set_xticklabels([f"b = {b:,}" for b in bs])
        ax.set_title(title, fontsize=16, color=INK)
        _style(ax, "batch size", "speedup over full GPU rerun" if name == "main" else "")
        ax.grid(False, axis="x")
    axs[0].legend(frameon=False, fontsize=13, loc="upper right")
    axs[0].set_ylim(0, 56)
    fig.tight_layout(w_pad=2.5)
    _save(fig, "res_real.png")

    # embedding dimension: speedup at N = 40,000
    fig, ax = plt.subplots(figsize=(12, 3.9), dpi=200)
    dims = sorted(int(k) for k in d["dims"])
    for kind, col, nm in (("insert", INK, "add"), ("delete", RED, "forget")):
        for b, ls, mk in ((1, "-", "o"), (100, "--", "s")):
            v = [next(r["speedup_vs_gpu_rerun"] for r in d["dims"][str(k)] if r["kind"] == kind and r["b"] == b)
                 for k in dims]
            ax.plot(dims, v, color=col, ls=ls, marker=mk, ms=7, lw=2.4, label=f"{nm}, b = {b}")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks(dims); ax.set_xticklabels([str(k) for k in dims]); ax.minorticks_off()
    ax.set_yticks([5, 10, 20, 50, 100]); ax.set_yticklabels(["5×", "10×", "20×", "50×", "100×"])
    _style(ax, "embedding dimension", "speedup over full GPU rerun")
    ax.legend(frameon=False, fontsize=13, ncol=2, loc="upper left")
    _save(fig, "res_dims.png")


if __name__ == "__main__":
    os.makedirs(IMG, exist_ok=True)
    if "--results" not in sys.argv:
        split_example(); search_rounds(); window_fig(); equations()
    results_figs()
    extra_figs()
    print(sorted(os.listdir(IMG)))
