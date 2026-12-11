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
    ax.text(0, 0.42, "forgotten core", ha="center", va="bottom", fontsize=14, color=RED)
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


# ------------------------------------------------------------ colour figures (final deck v2)
# One colour code on every slide: blue = adding, orange = forgetting, grey = start over (full rerun).
ADD, FORGET, RERUN = "#2563EB", "#EA580C", "#9CA3AF"
TOPIC = ["#2563EB", "#EA580C", "#16A34A", "#9333EA", "#0891B2"]
LOST, SEED, NOISE = "#DC2626", "#111827", "#C9CDD4"


def _clean(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def _cluster_scatter(ax, X, lab, colors, s=46, core=None):
    for c in sorted(set(lab[lab >= 0])):
        m = lab == c
        ax.scatter(X[m, 0], X[m, 1], s=s, c=colors[c], edgecolors="white", linewidths=0.6, zorder=3)
    m = lab == -1
    ax.scatter(X[m, 0], X[m, 1], s=s * 0.55, c=NOISE, zorder=2)


def c_dbscan():
    """Neighbourhood, core, border, noise; two topics. Computed with scikit-learn."""
    rng = np.random.default_rng(11)
    a = rng.normal([0, 0], 0.32, (26, 2)); b = rng.normal([3.2, 0.6], 0.36, (30, 2))
    noise = np.array([[1.6, 1.9], [-1.4, 1.5], [4.9, -1.2], [1.5, -1.5]])
    X = np.vstack([a, b, noise]); eps, minp = 0.5, 4
    m = DBSCAN(eps=eps, min_samples=minp).fit(X); lab = m.labels_
    core = np.zeros(len(X), bool); core[m.core_sample_indices_] = True
    fig, ax = plt.subplots(figsize=(6.4, 4.6), dpi=200)
    _cluster_scatter(ax, X, lab, {0: TOPIC[0], 1: TOPIC[1]}, s=70)
    # one core point with its circle
    i = int(np.argmin(((X[:26] - [0.05, 0.05]) ** 2).sum(1)))
    ax.add_patch(plt.Circle(X[i], eps, fill=True, fc="#2563EB14", ec=INK, lw=1.4, ls="--", zorder=1))
    ax.scatter(*X[i], s=120, c=TOPIC[0], edgecolors=INK, linewidths=1.6, zorder=4)
    ax.annotate("", xy=X[i] + [eps * 0.71, eps * 0.71], xytext=X[i], arrowprops=dict(arrowstyle="-", color=INK, lw=1.2))
    ax.text(*(X[i] + [eps * 0.2, eps * 0.55]), "ε", fontsize=18, color=INK, style="italic")
    # a border point
    bord = [j for j in range(len(X)) if lab[j] >= 0 and not core[j]]
    if bord:
        j = max(bord, key=lambda j: X[j, 0])
        ax.annotate("border", X[j], X[j] + [0.6, 0.9], fontsize=14, color=GREY, arrowprops=dict(arrowstyle="-", color=GREY))
    ax.annotate("noise", noise[0], noise[0] + [0.5, 0.25], fontsize=14, color=GREY, arrowprops=dict(arrowstyle="-", color=GREY))
    ax.annotate("core", X[i], X[i] + [-1.3, -1.25], fontsize=14, color=INK, arrowprops=dict(arrowstyle="-", color=INK))
    ax.text(0.0, 1.35, "topic 1", color=TOPIC[0], fontsize=15, ha="center", weight="bold")
    ax.text(3.2, 1.75, "topic 2", color=TOPIC[1], fontsize=15, ha="center", weight="bold")
    ax.set_xlim(-1.6, 5.2); ax.set_ylim(-1.5, 2.3); ax.set_aspect("equal"); _clean(ax)
    _save(fig, "c_dbscan.png")


def c_insert():
    """Adding a few memories between two topics joins them (scikit-learn before and after)."""
    rng = np.random.default_rng(5)
    a = rng.normal([0, 0], 0.33, (30, 2)); b = rng.normal([4.0, 0.2], 0.33, (30, 2))
    far = rng.normal([2.0, 2.6], 0.3, (18, 2))
    noise = np.array([[2.0, -1.6], [-1.5, 1.6], [5.6, 1.8]])
    X0 = np.vstack([a, b, far, noise])
    new = np.column_stack([np.linspace(0.75, 3.25, 8), np.linspace(0.04, 0.17, 8)])
    eps, minp = 0.5, 3
    lab0 = DBSCAN(eps=eps, min_samples=minp).fit(X0).labels_
    X1 = np.vstack([X0, new]); lab1 = DBSCAN(eps=eps, min_samples=minp).fit(X1).labels_
    assert len(set(lab0) - {-1}) == 3 and len(set(lab1) - {-1}) == 2
    near = np.array([np.min(np.linalg.norm(new - x, axis=1)) <= eps for x in X0])
    fig, axs = plt.subplots(1, 2, figsize=(12, 3.9), dpi=200)
    def cmap(lab, X):  # colour topics by where they are: left blue, right orange, top green
        out = {}
        for c in set(lab[lab >= 0]):
            cx, cy = X[lab == c].mean(0)
            out[c] = TOPIC[2] if cy > 1.5 else (TOPIC[0] if cx < 1.0 else TOPIC[1])
        return out
    ax = axs[0]
    _cluster_scatter(ax, X0, lab0, cmap(lab0, X0))
    for p in new:
        ax.add_patch(plt.Circle(p, eps, fill=True, fc="#11182710", ec="#11182760", lw=1, zorder=1))
    ax.scatter(new[:, 0], new[:, 1], s=90, marker="*", c=INK, zorder=5, label="new memory")
    ax.scatter(X0[near, 0], X0[near, 1], s=120, facecolors="none", edgecolors=INK, linewidths=1.6, zorder=4)
    ax.set_title(f"Before: 3 topics. Only {near.sum()} stored memories are close to a new one", fontsize=15, color=INK)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker="*", ls="", color=INK, ms=13, label="new memory"),
                       Line2D([], [], marker="o", ls="", mfc="#11182714", mec="#11182760", ms=16, label="its ε circle"),
                       Line2D([], [], marker="o", ls="", mfc="none", mec=INK, mew=1.6, ms=10, label="stored memory close to a new one")],
              loc="lower center", bbox_to_anchor=(0.5, -0.02), ncol=3, frameon=False, fontsize=11, handletextpad=0.3, columnspacing=1.0)
    ax = axs[1]
    cm = cmap(lab1, X1)
    merged = lab1[len(X0)]
    cm[merged] = TOPIC[1]
    _cluster_scatter(ax, X1, lab1, cm)
    ax.set_title("After adding: the left and right topics joined", fontsize=15, color=INK)
    for ax in axs:
        ax.set_xlim(-1.9, 6.0); ax.set_ylim(-2.0, 3.4); ax.set_aspect("equal"); _clean(ax)
    fig.tight_layout(w_pad=3)
    _save(fig, "c_insert.png")
    return int(near.sum())


def _bridge():
    rng = np.random.default_rng(3)
    a = rng.normal([0.0, 0.0], 0.35, (45, 2)); b = rng.normal([4.6, 0.3], 0.35, (45, 2))
    bridge = np.column_stack([np.linspace(0.9, 3.7, 13), np.linspace(0.05, 0.25, 13)])
    noise = rng.uniform([-1.2, -1.6], [5.8, 1.9], (9, 2))
    X = np.vstack([a, b, bridge, noise]); remove = np.arange(95, 98)
    return X, remove, 0.5, 3


def c_split():
    X, remove, eps, minp = _bridge()
    keep = np.setdiff1d(np.arange(len(X)), remove)
    lab0 = DBSCAN(eps=eps, min_samples=minp).fit(X).labels_
    lab1 = np.full(len(X), -2); lab1[keep] = DBSCAN(eps=eps, min_samples=minp).fit(X[keep]).labels_
    fig, axs = plt.subplots(1, 2, figsize=(12, 3.9), dpi=200)
    _cluster_scatter(axs[0], X, lab0, {c: TOPIC[1] for c in set(lab0)})
    axs[0].set_title("Before: one topic", fontsize=16, color=INK)
    ids = sorted(set(lab1[lab1 >= 0]))
    left = min(ids, key=lambda c: X[lab1 == c, 0].mean())
    _cluster_scatter(axs[1], X[keep], lab1[keep], {c: (TOPIC[0] if c == left else TOPIC[1]) for c in ids})
    axs[1].scatter(X[remove, 0], X[remove, 1], s=140, c=LOST, marker="x", linewidths=3, zorder=5)
    axs[1].set_title("After forgetting 3 memories (red crosses): two topics", fontsize=16, color=INK)
    for ax in axs:
        ax.set_xlim(-1.5, 6.1); ax.set_ylim(-1.9, 2.2); _clean(ax)
    fig.tight_layout(w_pad=3)
    _save(fig, "c_split.png")


def c_seeds():
    """Close-up of the hole: forgotten memories, lost cores, seeds (computed from the same data)."""
    X, remove, eps, minp = _bridge()
    keep = np.setdiff1d(np.arange(len(X)), remove)
    m0 = DBSCAN(eps=eps, min_samples=minp).fit(X); core0 = np.zeros(len(X), bool); core0[m0.core_sample_indices_] = True
    alive = np.ones(len(X), bool); alive[remove] = False
    m1 = DBSCAN(eps=eps, min_samples=minp).fit(X[keep]); core1 = np.zeros(len(X), bool); core1[keep[m1.core_sample_indices_]] = True
    lost = [i for i in range(len(X)) if core0[i] and (not alive[i] or not core1[i])]
    D = np.linalg.norm(X[:, None] - X[None], axis=2)
    seeds = [i for i in range(len(X)) if alive[i] and core1[i] and any(D[i, l] <= eps for l in lost)]
    fig, ax = plt.subplots(figsize=(12, 3.6), dpi=200)
    m = alive & (m0.labels_ >= 0)
    ax.scatter(X[m, 0], X[m, 1], s=70, c=TOPIC[1], alpha=0.6, edgecolors="none", zorder=2)
    for l in lost:
        if alive[l]:
            ax.scatter(*X[l], s=150, facecolors="none", edgecolors=LOST, linewidths=2.4, zorder=4)
        else:
            ax.scatter(*X[l], s=160, c=LOST, marker="x", linewidths=3, zorder=4)
    ax.scatter(X[seeds, 0], X[seeds, 1], s=170, c="white", edgecolors=SEED, linewidths=2.6, zorder=5)
    hole = X[remove].mean(0)
    ax.annotate("forgotten", X[remove[1]], hole + [0.0, -0.95], fontsize=20, color=LOST, ha="center", arrowprops=dict(arrowstyle="-", color=LOST))
    dem = [l for l in lost if alive[l]]
    if dem:
        ax.annotate("lost core:\ntoo few neighbours now", X[dem[0]], X[dem[0]] + [-0.9, -1.25], fontsize=14, color=LOST,
                    ha="center", arrowprops=dict(arrowstyle="-", color=LOST))
    sl = min(seeds, key=lambda i: X[i, 0]); sr = max(seeds, key=lambda i: X[i, 0])
    ax.annotate("seed", X[sl], X[sl] + [-0.5, 0.9], fontsize=20, color=SEED, weight="bold", arrowprops=dict(arrowstyle="-", color=SEED))
    ax.annotate("seed", X[sr], X[sr] + [0.6, 0.75], fontsize=20, color=SEED, weight="bold", arrowprops=dict(arrowstyle="-", color=SEED))
    ax.set_xlim(0.55, 4.05); ax.set_ylim(-1.15, 1.35); _clean(ax)
    _save(fig, "c_seeds.png")
    return len(lost), len(seeds), sum(1 for l in lost if alive[l])


def c_search():
    """One chain topic, one lost core; the left search (blue) and the right search (orange) grow each round."""
    nl, nr = 3, 14
    xs = np.arange(-nl, nr + 1)
    rows = [("Round 0: the seeds", 0), ("Round 1", 1), ("Round 2", 2), ("Round 3: stop", 3)]
    fig, ax = plt.subplots(figsize=(12, 4.3), dpi=200)
    for r, (name, k) in enumerate(rows):
        y = -r * 1.0
        ax.plot([xs[0], xs[-1]], [y, y], color="#E5E7EB", lw=1.5, zorder=0)
        left = [x for x in xs if -1 - min(k, nl - 1) <= x <= -1]
        right = [x for x in xs if 1 <= x <= 1 + k]
        for x in xs:
            if x == 0:
                ax.scatter([x], [y], s=170, c=LOST, marker="x", linewidths=3, zorder=3)
            elif x in left:
                ax.scatter([x], [y], s=130, c=TOPIC[0], zorder=3)
            elif x in right:
                ax.scatter([x], [y], s=130, c=FORGET, zorder=3)
            else:
                ax.scatter([x], [y], s=110, c="white", edgecolors=NOISE, linewidths=1.5, zorder=3)
        ax.text(-nl - 1.0, y, name, ha="right", va="center", fontsize=16, color=INK)
    ax.text(-2, -3.6, "left search ended alone\n→ a new topic", ha="center", va="top", fontsize=15, color=TOPIC[0])
    ax.text(5.6, -3.6, "right search still growing → keeps its name.\nWhite memories are never visited.",
            ha="left", va="top", fontsize=15, color=FORGET)
    ax.text(0, 0.42, "forgotten core", ha="center", va="bottom", fontsize=14, color=LOST)
    ax.set_xlim(-nl - 6.4, nr + 0.6); ax.set_ylim(-4.4, 0.9); ax.axis("off")
    _save(fig, "c_search.png")


def c_results():
    import json
    d = json.load(open(BENCH, encoding="utf-8"))
    ops = [r for r in d["ops"] if r["kind"] in ("insert", "delete")]
    # 1. speedup vs memory size, one memory at a time
    fig, ax = plt.subplots(figsize=(11, 4.0), dpi=200)
    for kind, col, name in (("insert", ADD, "add 1 memory"), ("delete", FORGET, "forget 1 memory")):
        rs = sorted([r for r in ops if r["kind"] == kind and r["b"] == 1], key=lambda r: r["N"])
        xs = [r["N"] for r in rs]; ys = [r["speedup_vs_gpu_rerun"] for r in rs]
        ax.plot(xs, ys, color=col, marker="o", ms=8, lw=3, label=name)
        ax.text(xs[-1] * 1.08, ys[-1] * (1.25 if kind == "insert" else 0.8), f"{ys[-1]:.0f}× faster", color=col, fontsize=16, va="center", weight="bold")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks([5000, 10000, 20000, 40000, 100000]); ax.set_xticklabels(["5,000", "10,000", "20,000", "40,000", "100,000"])
    ax.set_yticks([1, 3, 10, 30, 100, 300]); ax.set_yticklabels(["1×", "3×", "10×", "30×", "100×", "300×"]); ax.minorticks_off()
    ax.set_xlim(4000, 190000); ax.set_ylim(0.8, 400)
    _style(ax, "memories stored (log scale)", "times faster than starting over (log scale)")
    ax.legend(frameon=False, fontsize=15, loc="upper left")
    _save(fig, "c_scaling.png")

    # 2. batch size at N = 100,000, with the method the auto rule used for forgetting
    fig, ax = plt.subplots(figsize=(11, 4.0), dpi=200)
    bs = [1, 10, 100, 1000]; x = np.arange(len(bs)); w = 0.36
    for off, kind, col, name in ((-w / 2, "insert", ADD, "adding"), (w / 2, "delete", FORGET, "forgetting")):
        v = [next(r["speedup_vs_gpu_rerun"] for r in ops if r["kind"] == kind and r["N"] == 100000 and r["b"] == b) for b in bs]
        ax.bar(x + off, v, w, color=col, label=name)
        for xi, vi in zip(x + off, v):
            ax.text(xi, vi * 1.12, f"{vi:.0f}×" if vi >= 10 else f"{vi:.1f}×", ha="center", va="bottom", fontsize=14, color=col, weight="bold")
    ax.set_yscale("log"); ax.set_ylim(1, 900); ax.set_yticks([1, 10, 100]); ax.set_yticklabels(["1×", "10×", "100×"]); ax.minorticks_off()
    ax.set_xticks(x); ax.set_xticklabels([f"{b:,}" for b in bs])
    _style(ax, "memories added or forgotten at once (100,000 stored)", "times faster (log scale)"); ax.grid(False, axis="x")
    ax.legend(frameon=False, fontsize=15, loc="upper right")
    _save(fig, "c_batch.png")

    # 3. agent stream
    wv = d["window"]["incremental"]
    fig, ax = plt.subplots(figsize=(7.4, 4.0), dpi=200)
    steps = np.arange(1, len(wv["per_step_s"]) + 1)
    ax.axhline(wv["full_rerun_s"] * 1e3, color=RERUN, ls="--", lw=3, label="start over")
    ax.plot(steps, np.array(wv["per_step_s"]) * 1e3, color=TOPIC[3], marker="o", ms=5, lw=3, label="mine: forget 500 + add 500 together")
    ax.set_ylim(0, 62)
    ax.text(len(steps) / 2, (wv["full_rerun_s"] * 1e3 + np.mean(wv["per_step_s"]) * 1e3) / 2, f"{wv['full_rerun_s'] / np.mean(wv['per_step_s']):.1f}× faster", ha="center", va="center", fontsize=18, color=TOPIC[3], weight="bold")
    _style(ax, "step of the agent's memory stream", "time per step (ms)")
    ax.legend(frameon=False, fontsize=14, loc="lower right")
    _save(fig, "c_stream.png")


def c_real():
    import json
    d = json.load(open(BENCH.replace("bench_full", "bench_extra"), encoding="utf-8"))
    ops = d["real"]["main"]["ops"]
    bs = [1, 10, 100, 1000]; x = np.arange(len(bs)); w = 0.36
    fig, ax = plt.subplots(figsize=(11, 3.9), dpi=200)
    for off, kind, col, name in ((-w / 2, "insert", ADD, "adding"), (w / 2, "delete", FORGET, "forgetting")):
        v = [next(r["speedup_vs_gpu_rerun"] for r in ops if r["kind"] == kind and r["b"] == b) for b in bs]
        ax.bar(x + off, v, w, color=col, label=name)
        for xi, vi in zip(x + off, v):
            ax.text(xi, vi + 0.8, f"{vi:.0f}×" if vi >= 10 else f"{vi:.1f}×", ha="center", va="bottom", fontsize=14, color=col, weight="bold")
    ax.annotate("a random post is usually noise:\nnothing to check", (w / 2, 49), (0.9, 44), fontsize=13, color=GREY,
                arrowprops=dict(arrowstyle="-", color=GREY))
    ax.set_xticks(x); ax.set_xticklabels([f"{b:,} post{'s' if b > 1 else ''} at once" for b in bs])
    ax.set_ylim(0, 56)
    _style(ax, "", "times faster than starting over"); ax.grid(False, axis="x")
    ax.legend(frameon=False, fontsize=15, loc="upper right")
    _save(fig, "c_real.png")


def c_problem():
    """Stored memories in topics; some new ones arrive (blue), some old ones are forgotten (orange)."""
    rng = np.random.default_rng(8)
    cs = [[0, 0], [3.2, 0.5], [1.2, 2.6], [4.2, 2.9]]
    X = np.vstack([rng.normal(c, 0.33, (28, 2)) for c in cs] + [rng.uniform([-1, -1], [5, 3.8], (8, 2))])
    new = np.vstack([rng.normal(cs[0], 0.4, (4, 2)), rng.normal(cs[2], 0.4, (3, 2)), [[2.1, 1.3], [4.9, 1.4]]])
    gone = rng.choice(np.arange(28, 56), 5, replace=False)
    fig, ax = plt.subplots(figsize=(5.6, 4.4), dpi=200)
    keep = np.setdiff1d(np.arange(len(X)), gone)
    ax.scatter(X[keep, 0], X[keep, 1], s=34, c="#9CA3AF", label="stored memories", zorder=2)
    ax.scatter(new[:, 0], new[:, 1], s=110, marker="^", c=ADD, label="new memories", zorder=3)
    ax.scatter(X[gone, 0], X[gone, 1], s=110, marker="x", c=FORGET, linewidths=2.6, label="forgotten memories", zorder=3)
    ax.legend(frameon=False, fontsize=13, loc="lower right", handletextpad=0.2)
    ax.set_xlim(-1.3, 5.5); ax.set_ylim(-2.6, 3.9); ax.set_aspect("equal"); _clean(ax)
    _save(fig, "c_problem.png")


def c_window():
    """Agent memory over time: the newest memories are added, the oldest are forgotten."""
    fig, ax = plt.subplots(figsize=(12, 1.9), dpi=200)
    n = 22
    for i in range(n):
        fc, ec = ("white", FORGET) if i < 3 else ((ADD, ADD) if i >= n - 3 else ("#E5E7EB", "#9CA3AF"))
        ax.add_patch(plt.Rectangle((i, 0), 0.86, 0.86, facecolor=fc, edgecolor=ec, lw=2))
        if i < 3:
            ax.plot([i + 0.18, i + 0.68], [0.18, 0.68], color=FORGET, lw=2.4)
            ax.plot([i + 0.18, i + 0.68], [0.68, 0.18], color=FORGET, lw=2.4)
    ax.add_patch(plt.Rectangle((2.88, -0.14), n - 2.78, 1.14, facecolor="none", edgecolor=INK, lw=1.3, ls="--"))
    ax.text(1.4, -0.32, "forget the oldest", ha="center", va="top", fontsize=15, color=FORGET, weight="bold")
    ax.text(n - 1.6, -0.32, "add the newest", ha="center", va="top", fontsize=15, color=ADD, weight="bold")
    ax.text((n + 3) / 2 - 0.5, 1.12, "the memory bank keeps the last W memories", ha="center", va="bottom", fontsize=15, color=GREY)
    ax.annotate("", xy=(n + 0.9, 0.43), xytext=(n - 0.05, 0.43), arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.6))
    ax.text(n + 1.05, 0.43, "time", va="center", fontsize=15, color=GREY)
    ax.set_xlim(-0.3, n + 2.7); ax.set_ylim(-0.95, 1.6); ax.axis("off")
    _save(fig, "c_window.png")


def c_gpu():
    """The distance step on the GPU: one matrix product between the batch and the stored memories."""
    rng = np.random.default_rng(4)
    b, n = 5, 16
    hit = rng.random((b, n)) < 0.18
    hit[0, 2] = hit[1, 2] = hit[3, 9] = hit[4, 9] = hit[2, 13] = True
    fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=200)
    for i in range(b):
        for j in range(n):
            ax.add_patch(plt.Rectangle((j, -i), 0.92, 0.92, facecolor=ADD if hit[i, j] else "#F3F4F6",
                                       edgecolor="#D1D5DB", lw=0.8))
    ax.text(n / 2, 1.35, "N stored memories", ha="center", fontsize=14, color=INK)
    ax.text(-0.35, -b / 2 + 1.45, "b new\nmemories", ha="right", va="center", fontsize=14, color=INK)
    ax.text(-0.35, 0.95, "one GPU thread per cell", ha="right", va="bottom", fontsize=11, color=GREY)
    cnt = hit.sum(0)
    for j in range(n):
        ax.text(j + 0.46, -b + 0.35, f"+{cnt[j]}" if cnt[j] else "·", ha="center", va="center", fontsize=12,
                color=ADD if cnt[j] else GREY, weight="bold" if cnt[j] else "normal")
    ax.text(n + 0.2, -b + 0.35, "← each stored memory\n    adds its column to its count", va="center", fontsize=12, color=ADD)
    ax.text(n + 0.2, -1.4, "blue cell: similarity ≥ 1 − ε\n(the two memories are neighbours)", va="center", fontsize=12, color=INK)
    ax.set_xlim(-3.6, n + 6.6); ax.set_ylim(-b - 0.2, 1.9); ax.set_aspect("equal"); ax.axis("off")
    _save(fig, "c_gpu.png")


def colour_figs():
    c_problem(); c_dbscan(); n_near = c_insert(); c_split(); info = c_seeds(); c_search(); c_results(); c_real()
    c_window(); c_gpu()
    print("insert example: stored memories near a new one =", n_near, "| seeds figure: lost, seeds, demoted =", info)


if __name__ == "__main__":
    os.makedirs(IMG, exist_ok=True)
    if "--colour" in sys.argv:
        colour_figs(); sys.exit(0)
    if "--results" not in sys.argv:
        split_example(); search_rounds(); window_fig(); equations()
    results_figs()
    extra_figs()
    print(sorted(os.listdir(IMG)))
