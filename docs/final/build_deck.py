"""Build the final presentation from the proposal deck (lab-research-slides style).

Keeps the proposal's title slide, theme and diagram slides; adds the new slides with
the skill's slide_kit helpers.  Results slides are added after the final benchmark.

Run:  .venv-slides/Scripts/python docs/final/build_deck.py
"""
import copy
import os
import sys

from pptx import Presentation
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
SKILL = os.path.expanduser(
    "~/.claude/skills/synced/1c07c958-6554-4f45-a85c-03720a8fd10b_8f8ceb56-0ade-4bfc-a2ec-79402f2f4a49/"
    "lab-research-slides/scripts")
sys.path.insert(0, SKILL)
from slide_kit import FAINT, GREY, INK, PANEL, RED, WHITE, Kit, bullet, put  # noqa: E402

SRC = os.path.join(ROOT, "docs", "proposal", "GPU_Incremental_DBSCAN_Proposal_Final.pptx")
OUT = os.path.join(HERE, "Final_Presentation.pptx")
IMG = os.path.join(HERE, "img")
DATE = "2026.12.09"   # change to the recording date

# Notation ledger: one symbol, one meaning (proposal symbols kept).
NOTATION = {
    "B": "memory bank (all stored memories)",
    "q_i, S_i": "goal of task i, top-K entries retrieved for it",
    "M_t": "memories stored at update step t",
    "ΔM_t": "batch of new memories at step t",
    "R_t": "batch of forgotten (removed) memories at step t",
    "d(x, y)": "cosine distance 1 − x·y / (‖x‖‖y‖)",
    "ε, MinPts": "neighbor radius, minimum neighbors of a core point",
    "N_ε(x)": "neighbors of x within ε, x included",
    "A_t": "memories affected by the new batch",
    "L_t": "lost cores: cores removed or with too few neighbors left",
    "Z_t": "seeds: remaining cores within ε of a lost core",
    "W, f": "window size; fallback threshold",
}

SECTIONS = ["Research Topic and Background", "Mid-term Feedback", "Algorithm and Parallelization",
            "Results and Performance Analysis", "Conclusion"]


# ------------------------------------------------------------------ helpers
def open_kit():
    k = object.__new__(Kit)
    k.out, k.img_dir = OUT, IMG
    k.prs = Presentation(SRC)
    k.num_tpl = None
    for sh in k.prs.slides[3].shapes:
        if sh.is_placeholder and sh.placeholder_format.idx == 12:
            k.num_tpl = copy.deepcopy(sh._element)
    k.layout = [l for l in k.prs.slide_layouts if l.name == "Title Only"][0]
    return k


def lead(k, sl, s):
    """One-sentence message under the title, as in the proposal (y = 1.5)."""
    return k.text(sl, 0.9, 1.5, 11.5, 0.5, [s], size=18, color=INK, space=0)


def outline(k, active, notes):
    sl = k.S("Outline", notes)
    tb = k.text(sl, 0.9, 1.75, 11.0, 4.8, [], size=24)
    tf = tb.text_frame
    for i, n in enumerate(SECTIONS):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(22); bullet(p)
        put(p, n, 24, INK if (active is None or i == active) else FAINT)
    return sl


def raw_text(sl, x, y, w, h, lines, size=14, font="Consolas", color=INK, fill=None):
    """Literal text (no markup parsing), for code and non-Latin quotes."""
    tb = sl.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if fill is not None:
        tb.fill.solid(); tb.fill.fore_color.rgb = fill
    tf = tb.text_frame; tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.15); tf.margin_top = tf.margin_bottom = Inches(0.1)
    for i, ln in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        if isinstance(ln, tuple):
            ln, col = ln
        else:
            col = color
        r = p.add_run(); r.text = ln
        r.font.name = font; r.font.size = Pt(size); r.font.color.rgb = col
        r._r.get_or_add_rPr().find(qn("a:latin"))
        rpr = r._r.get_or_add_rPr()
        for tag in ("a:ea", "a:cs"):
            e = rpr.find(qn(tag))
            if e is None:
                e = rpr.makeelement(qn(tag), {})
                rpr.append(e)
            e.set("typeface", font)
    return tb


def set_text(shape, old, new):
    """Replace text inside one run-level string, keeping formatting."""
    for p in shape.text_frame.paragraphs:
        for r in p.runs:
            if old in r.text:
                r.text = r.text.replace(old, new)
                return True
    full = shape.text_frame.text
    raise KeyError(f"{old!r} not found in {full!r}")


def find(sl, start):
    for sh in sl.shapes:
        if sh.has_text_frame and sh.text_frame.text.startswith(start):
            return sh
    raise KeyError(start)


def set_notes(sl, notes):
    sl.notes_slide.notes_text_frame.text = notes


def duplicate(k, src):
    """Copy a slide that has no pictures (shapes only) to the end of the deck."""
    sl = k.prs.slides.add_slide(k.layout)
    for ph in list(sl.placeholders):
        ph._element.getparent().remove(ph._element)
    for el in src.shapes._spTree:
        if el.tag.endswith(("}sp", "}cxnSp", "}grpSp", "}graphicFrame")):
            sl.shapes._spTree.append(copy.deepcopy(el))
    return sl


# ------------------------------------------------------------------ build
def build():
    k = open_kit()
    P = list(k.prs.slides)          # proposal slides, P[0] = slide 1
    order = []

    # 1 Title ---------------------------------------------------------------
    t = P[0]
    set_text(find(t, "GPU-Accelerated"), "GPU-Accelerated Incremental DBSCAN for AI Agent Memory",
             "GPU Fully Dynamic DBSCAN for AI Agent Memory")
    for sh in t.shapes:
        if sh.has_text_frame and "(Project Proposal)" in sh.text_frame.text:
            set_text(sh, "(Project Proposal)", "(Final Presentation)")
    set_text(find(t, "Keeping memory"), "Keeping memory clusters up to date without re-clustering everything",
             "Adding and forgetting memories without re-clustering everything")
    for sh in t.shapes:
        if sh.has_text_frame and "2026.10.31" in sh.text_frame.text:
            set_text(sh, "2026.10.31", DATE)
    set_notes(t, "About 20 seconds. Hello, I am Salomon Diei from DICE Lab. This is my final presentation for "
                 "the parallel data mining project: GPU fully dynamic DBSCAN for AI agent memory. In the proposal "
                 "the clusters were only updated when memories were added. The final version also handles "
                 "memories being forgotten, on the GPU.")
    order.append(t)

    order.append(outline(k, None, "About 15 seconds. Five parts: the background, how I answered the mid-term "
                                  "feedback, the algorithm and its parallelization, the results, and the conclusion. "
                                  "An appendix at the end explains how to run the program."))
    order.append(outline(k, 0, "Background first, short, because it was in the proposal."))

    # AI Agent (proposal 4), The Problem (proposal 5) ------------------------
    order.append(P[3])
    pr = P[4]
    set_text(find(pr, "Can GPU incremental"),
             "Can GPU incremental DBSCAN update the clusters faster than a full rerun, with exactly the same clusters?",
             "Can GPU incremental DBSCAN update the clusters faster than a full rerun, with exactly the same "
             "clusters, when memories are added and forgotten?")
    cap = find(pr, "Illustrative")
    set_text(cap, "Scope: insertions only.", "Proposal scope: insertions only. Final scope: insertions and deletions.")
    set_notes(pr, pr.notes_slide.notes_text_frame.text +
              " In the final version the question also covers forgetting: memories that are removed from the bank.")
    order.append(pr)
    order.append(P[6])                                  # DBSCAN (proposal 7)

    # Notation ----------------------------------------------------------------
    sl = k.S("Notation", "About 20 seconds. These are the symbols used on every slide. The proposal symbols are "
                         "unchanged. Three are new for deletion: R_t, the forgotten batch; L_t, the lost cores; "
                         "and Z_t, the seeds of the parallel search. I will explain each one when it appears.")
    items = list(NOTATION.items())
    half = 6
    for col, chunk in enumerate((items[:half], items[half:])):
        data = [["Symbol", "Meaning"]] + [[s, m] for s, m in chunk]
        new = {"R_t", "L_t", "Z_t"}
        red = {(r + 1, 0) for r, (s, _) in enumerate(chunk) if s in new}
        k.table(sl, data, 0.9 + col * 6.0, 1.75, [1.35, 4.35], size=14, rowh=0.62, red_cells=red)
    k.cap(sl, "Red: symbols added for deletion. All other symbols are the same as in the proposal.")
    order.append(sl)

    # Existing work (verified 2026-12-09) ---------------------------------------
    sl = k.S("Existing Work", "About 45 seconds. Incremental DBSCAN is old. Ester and colleagues gave exact "
                              "insertion and deletion in 1998, but as a sequential algorithm on a disk index. Gan "
                              "and Tao showed in 2017 that exact dynamic DBSCAN has no efficient worst-case "
                              "guarantee in three or more dimensions, so newer dynamic methods are approximate. On "
                              "the GPU, G-DBSCAN, FDBSCAN and cuML all cluster a fixed dataset: any change means "
                              "running again from scratch. To my knowledge, no published GPU method handles "
                              "deletions exactly. That is the gap I work on.")
    lead(k, sl, "Exact updates exist on the CPU; GPU versions recluster from scratch.")
    data = [["Work", "Runs on", "Updates", "Exact"],
            ["DBSCAN (Ester et al., KDD 1996)", "CPU", "none (batch)", "yes"],
            ["IncDBSCAN (Ester et al., VLDB 1998)", "CPU, sequential", "insert + delete", "yes"],
            ["Gan & Tao (SIGMOD 2017)", "CPU", "insert + delete", "approximate*"],
            ["Shin et al. (AISTATS 2025)", "CPU", "insert + delete", "approximate"],
            ["G-DBSCAN (Andrade et al., ICCS 2013)", "GPU", "none (batch)", "yes"],
            ["FDBSCAN (Prokopenko et al., ICPP 2023)", "GPU", "none (batch)", "yes"],
            ["cuML DBSCAN (NVIDIA RAPIDS)", "GPU", "none (refit)", "yes"],
            ["This project", "GPU", "insert + delete", "yes"]]
    k.table(sl, data, 0.9, 2.1, [5.2, 2.2, 2.3, 1.8], size=15, rowh=0.47, bold_rows=(8,), red_cells={(8, 2)})
    k.cap(sl, "*Exact fully dynamic only in 2D. Checked 2026-12-09 against the papers and the cuML API docs. "
              "\"No GPU method with deletions\" is to our knowledge (web, arXiv, Semantic Scholar).")
    order.append(sl)

    # Mid-term feedback --------------------------------------------------------
    order.append(outline(k, 1, "Next, the feedback from the mid-term presentation."))
    sl = k.S("Mid-term Feedback", "About 50 seconds. After the mid-term presentation, the professor wrote: if the "
                                  "same research or implementation already exists, do not just reproduce it, add a "
                                  "feature. That was right. Incremental insertion and deletion exist on the CPU, and "
                                  "GPU DBSCAN exists. So I kept insertion as the base, and added the part that no "
                                  "GPU method has: deletion, where a cluster can split, plus a forgetting rule. "
                                  "The rest of the talk shows this part.")
    lead(k, sl, "The remark, and what this project changed because of it.")
    k.box(sl, 0.9, 2.15, 5.4, 3.0, [], style="panel")
    raw_text(sl, 1.05, 2.3, 5.1, 1.3, ["“동일한 기존 연구나 구현이 이미 있다면,", "그대로 재현하지 말고", "기능을 추가해 주시기 바랍니다.”"],
             size=17, font="Malgun Gothic")
    k.text(sl, 1.05, 3.65, 5.1, 1.4, ["“If the same research or implementation already exists, do not just "
                                      "reproduce it: add a feature.”"], size=17, color=GREY)
    k.box(sl, 7.0, 2.15, 5.4, 1.35, ["Already published", "Insert and delete on the CPU (1998).",
                                     "DBSCAN on the GPU, from scratch only."], style="plain", size=18)
    k.arrow(sl, 9.7, 3.55, 9.7, 4.05)
    k.box(sl, 7.0, 4.1, 5.4, 1.6, ["Added in this project", "Deletion on the GPU, with a parallel search",
                                   "that finds split clusters.", "Forgetting window with a full-rerun fallback."],
          style="hl", size=18)
    k.cap(sl, "Remark from the mid-term feedback on the 2026.11.04 presentation; English translation ours.")
    order.append(sl)

    # The gap: master diagram again, with the missing arrow -----------------------
    gap = duplicate(k, P[3])
    gap.shapes.title.text = "The Gap"
    for p in gap.shapes.title.text_frame.paragraphs:
        p.alignment = PP_ALIGN.CENTER
    set_text(find(gap, "An agent uses"), "An agent uses a memory bank of past experiences. The bank grows after every task.",
             "Real agents also forget. Removing memories can split a cluster, which merging cannot undo.")
    set_text(find(gap, "Simplified"), "Writing new entries into B is not drawn.",
             "Red dashed: the update that existing GPU methods do not handle.")
    k.arrow(gap, 4.0, 5.6, 1.7, 5.6, color=RED, w=2.25, dash=True)
    k.text(gap, 0.85, 4.95, 3.2, 0.6, ["[r]**forget old entries R_t**[/r]"], size=15, align=PP_ALIGN.CENTER, space=0)
    k.text(gap, 1.0, 5.75, 0.7, 0.5, ["[r]**✕**[/r]"], size=22, align=PP_ALIGN.CENTER, space=0)
    set_notes(gap, "About 35 seconds. This is the same agent picture as before. The missing arrow is forgetting: "
                   "agents remove old or useless memories, and the bank must stay clustered. Insertion only joins "
                   "clusters, so union-find is enough. Deletion can cut a cluster in two, and union-find cannot "
                   "split. This is the part I designed for the GPU.")
    order.append(gap)

    # Algorithm and parallelization ------------------------------------------------
    order.append(outline(k, 2, "Now the algorithm. First insertion, which is the borrowed base, then deletion."))
    order.append(P[7])                                  # Incremental DBSCAN (proposal 8)
    set_notes(P[7], P[7].notes_slide.notes_text_frame.text +
              " On the GPU, distances are tiles of one matrix product and each thread updates its own neighbor "
              "count; only the merge step needs coordination, through a shared union-find with atomic operations.")
    gi = P[9]                                           # Parallelization Strategy (proposal 10)
    gi.shapes.title.text = "GPU Insertion"
    for p in gi.shapes.title.text_frame.paragraphs:
        p.alignment = PP_ALIGN.CENTER
    order.append(gi)

    sl = k.S("Example: a Split", "About 30 seconds. Here is why deletion is harder. On the left, one cluster: two "
                                 "groups joined by a thin bridge. The agent forgets three memories in the middle "
                                 "of the bridge, the red crosses. Now the two groups no longer touch: one cluster "
                                 "became two. An update must detect this exactly, and without reclustering "
                                 "everything.")
    lead(k, sl, "Forgetting a few memories can cut one cluster into two.")
    k.img(sl, "split_example.png", 0.9, 2.15, 11.5, 4.2)
    k.cap(sl, "Illustrative 2D example, computed with scikit-learn DBSCAN (ε = 0.5, MinPts = 3). "
              "Black and white dots: two clusters; grey: noise.")
    order.append(sl)

    sl = k.S("Deletion", "About 50 seconds. When a batch R_t is forgotten, I first subtract it from the neighbor "
                         "counts. A core point that was removed, or that now has fewer than MinPts neighbors, is a "
                         "lost core: the set L_t. Only clusters that contain a lost core can change. Inside them, "
                         "the seeds Z_t are the remaining cores next to a lost core. Every piece of a split cluster "
                         "must contain a seed, because it used to connect to the rest through a lost core. So it is "
                         "enough to check which seeds can still reach each other.")
    lead(k, sl, "Only clusters that lost a core can split, and only seeds can tell.")
    k.lab(sl, 0.9, 2.05, 6.0, "Lost cores", size=14, align=PP_ALIGN.LEFT)
    k.img(sl, "eq_lost.png", 0.9, 2.4, 6.6, 1.25, align="left")
    k.lab(sl, 0.9, 3.95, 6.0, "Seeds", size=14, align=PP_ALIGN.LEFT)
    k.img(sl, "eq_seed.png", 0.9, 4.3, 6.6, 1.25, align="left")
    k.text(sl, 8.0, 2.05, 4.5, 0.5, ["**The update, in four steps**"], size=18, space=0)
    k.text(sl, 8.0, 2.6, 4.5, 3.8, ["1  Distances from R_t to stored memories",
                                    "2  Subtract counts, find lost cores L_t",
                                    "3  [r]Parallel search from the seeds Z_t[/r]",
                                    "4  Re-attach border points next to a changed core"], size=17, space=14)
    k.cap(sl, "Steps 1, 2 and 4 follow the deletion cases of IncDBSCAN (Ester et al., 1998). Step 3 is the part "
              "designed in this project.")
    order.append(sl)

    sl = k.S("Parallel Split Search", "About 60 seconds. This is the core of my contribution. One search starts "
                                      "from every seed, and all searches grow at the same time: each round is one "
                                      "matrix product between the frontier and the cores of the affected clusters. "
                                      "When two searches meet, their seeds are merged with the same parallel "
                                      "union-find as insertion. A cluster is resolved as soon as one group is left, "
                                      "which means no split, or when at most one group is still growing. Then every "
                                      "finished group is a separate piece and gets a new label, and the growing "
                                      "group keeps the old label. So the large side of a split is never fully "
                                      "visited. In this example the search stops after three rounds.")
    lead(k, sl, "All seeds search at once; a cluster stops when at most one search is still growing.")
    k.img(sl, "search_rounds.png", 0.9, 2.05, 11.5, 3.95)
    k.text(sl, 0.9, 5.3, 11.5, 0.5, ["Each round: one matrix product, frontier × affected cores. Searches that "
                                     "meet are merged with parallel union-find."], size=16, color=INK, space=0)
    k.cap(sl, "Illustrative: one chain cluster, one lost core. Black: left search; grey: right search; "
              "ring: frontier; white: not visited.")
    order.append(sl)

    sl = k.S("GPU Deletion", "About 45 seconds. The same four steps, mapped to the GPU like insertion. Distances "
                             "and counting are fully parallel, one row of a matrix product per forgotten memory "
                             "and one thread per stored memory. The split search needs coordination: searches can "
                             "reach the same point in the same round, so the claim uses an atomic minimum, and "
                             "meeting searches are merged with union-find. Border repair only touches points next "
                             "to a lost or relabelled core.")
    lead(k, sl, "The same pattern as insertion; only the split search needs threads to coordinate.")
    steps = [("1  Distances", "GPU: fully parallel", "Forgotten-to-stored comparisons as tiles of one matrix product."),
             ("2  Counts, lost cores", "GPU: fully parallel", "One thread per memory subtracts its own count and tests MinPts."),
             ("3  Split search", "GPU: needs coordination", "All frontiers grow in one product per round. Atomic min "
                                                            "claims new points; union-find merges searches."),
             ("4  Border repair", "GPU: fully parallel", "Only points within ε of a lost or relabelled core.")]
    w, gap_x = 2.65, 0.3
    for i, (h, s, d) in enumerate(steps):
        x = 0.9 + i * (w + gap_x)
        k.box(sl, x, 2.2, w, 1.05, [h, s], style="hl" if i == 2 else "plain", size=16)
        k.text(sl, x, 3.4, w, 1.9, [d], size=14, color=INK, space=0)
        if i < 3:
            k.arrow(sl, x + w + 0.02, 2.72, x + w + gap_x - 0.02, 2.72)
    k.box(sl, 0.9, 5.4, 5.6, 0.95, ["CPU", "Sends each batch and checks after each round whether all clusters are resolved."],
          style="panel", size=15)
    k.box(sl, 6.8, 5.4, 5.6, 0.95, ["Serial", "Rounds run one after another; a round ends when every search grew one hop."],
          style="panel", size=15)
    order.append(sl)

    sl = k.S("Forgetting and Fallback", "About 40 seconds. For the agent I use a sliding window: the bank keeps the "
                                        "last W memories. Each step adds the newest batch and forgets the oldest one, "
                                        "so every step is one insertion and one deletion. When a batch changes too much "
                                        "of the bank at once, a local update is no longer cheaper than starting over. "
                                        "So when one batch is larger than a share f of the bank, the program falls "
                                        "back to a full GPU rerun, version B. The results show where this pays off.")
    lead(k, sl, "Each step adds the newest memories and forgets the oldest; very large updates rerun from scratch.")
    k.img(sl, "window.png", 0.9, 2.15, 11.5, 1.9)
    k.box(sl, 0.9, 4.45, 5.5, 1.7, ["Forgetting window", "Keep the last W memories.",
                                    "Per step: insert ΔM_t, then delete R_t."], style="plain", size=18)
    k.box(sl, 6.9, 4.45, 5.5, 1.7, ["Fallback rule", "If |R_t| > f · |M_t|: full GPU rerun (B).",
                                    "Otherwise: local update (E)."], style="hl", size=18)
    k.cap(sl, "f = 0.3 (30% of the bank). The same rule applies to large insertion batches |ΔM_t|.")
    order.append(sl)

    sl = k.S("Five Versions", "About 35 seconds. The proposal had four versions; the final project has five. A, "
                              "scikit-learn on the CPU, is the reference answer. B is the full rerun on the GPU. C "
                              "is my CPU implementation of the 1998 incremental rules, used as a second correctness "
                              "check. D is GPU insertion and E is GPU deletion. The main speed comparison is E and D "
                              "against B, because all three run on the same GPU.")
    lead(k, sl, "Each comparison changes one thing; E is the new part.")
    k.lab(sl, 2.5, 2.05, 2.3, "CPU", size=16, color=INK)
    k.lab(sl, 5.0, 2.05, 2.3, "GPU", size=16, color=INK)
    k.lab(sl, 0.5, 2.85, 1.9, "Batch", size=16, color=INK)
    k.lab(sl, 0.5, 4.05, 1.9, "Add", size=16, color=INK)
    k.lab(sl, 0.5, 5.25, 1.9, "Forget", size=16, color=INK)
    k.box(sl, 2.5, 2.45, 2.3, 1.1, ["A", "reference (sklearn)"], size=20)
    k.box(sl, 5.0, 2.45, 2.3, 1.1, ["B", "full GPU rerun"], size=20)
    k.box(sl, 2.5, 3.7, 2.3, 2.3, ["C", "IncDBSCAN rules", "second check"], size=20)
    k.box(sl, 5.0, 3.7, 2.3, 1.05, ["D", "GPU insertion"], size=20)
    k.box(sl, 5.0, 4.95, 2.3, 1.05, ["E", "GPU deletion"], style="dark", size=20)
    k.text(sl, 7.9, 2.45, 4.6, 3.8, ["**B vs A**: effect of the GPU",
                                     "**D vs B**: incremental insertion on the same GPU",
                                     "**E vs B**: incremental deletion on the same GPU",
                                     "**A and C**: exact answers that every GPU result is checked against"],
           size=17, bullets=True, space=12)
    k.cap(sl, "Black: the new version. All versions use cosine distance with the same ε and MinPts.")
    order.append(sl)

    sl = k.S("Borrowed vs Mine", "About 45 seconds. To be clear about what is mine. Borrowed: the DBSCAN "
                                 "definition, the incremental update rules from 1998, the general GPU idea of "
                                 "distances as matrix products and union-find for merging, and the libraries "
                                 "PyTorch and scikit-learn. Mine: the deletion algorithm on the GPU, with the "
                                 "seeded parallel split search, and the auto rule that picks between that search "
                                 "and a plain rebuild; the GPU implementation of insertion; the "
                                 "forgetting window and fallback rule; and the tests that compare every update with "
                                 "a full rerun. The speedups in the results are measured for my parts, E and D, "
                                 "against a full GPU rerun.")
    lead(k, sl, "What I reused, and what I designed and implemented.")
    k.box(sl, 0.9, 2.15, 5.5, 4.2, [], style="plain")
    k.text(sl, 1.1, 2.3, 5.1, 0.5, ["**Borrowed**"], size=20, space=0)
    k.text(sl, 1.1, 2.9, 5.1, 3.4, ["DBSCAN definitions (Ester et al., 1996)",
                                    "Incremental insert and delete rules (Ester et al., 1998)",
                                    "GPU ideas: distances as matrix products, union-find merging (G-DBSCAN, FDBSCAN)",
                                    "PyTorch; scikit-learn as the reference"], size=18, bullets=True, space=10)
    k.box(sl, 6.9, 2.15, 5.5, 4.2, [], style="hl")
    k.text(sl, 7.1, 2.3, 5.1, 0.5, ["[r]**Mine**[/r]"], size=20, space=0)
    k.text(sl, 7.1, 2.9, 5.1, 3.4, ["GPU deletion with the seeded parallel split search (E)",
                                    "Auto rule: seeded search or rebuild, chosen per batch",
                                    "GPU insertion with tiled distances (D)",
                                    "Forgetting window and fallback rule",
                                    "Exactness tests against scikit-learn after every update"],
           size=18, bullets=True, space=10)
    k.cap(sl, "Speedups in the results compare my versions D and E with a full GPU rerun (B) on the same GPU.")
    order.append(sl)

    # Results --------------------------------------------------------------------
    order.append(outline(k, 3, "Now the results."))
    ev = P[12]                                          # Evaluation (proposal 13)
    for sh in ev.shapes:
        if sh.has_table:
            for row in sh.table.rows:
                for cell in row.cells:
                    for p in cell.text_frame.paragraphs:
                        for r in p.runs:
                            if r.text == "D compared with A and B":
                                r.text = "D and E compared with A and B"
                            if r.text == "time to absorb one new batch (main metric)":
                                r.text = "time to add or forget one batch (main metric)"
    set_text(find(ev, "Proposal stage"), "Proposal stage: no measurements yet. Results come in the final presentation.",
             "Same metrics as in the proposal, now for insertion (D) and deletion (E).")
    order.append(ev)

    SETUP = "NVIDIA RTX A6000, PyTorch 2.15, 64-d cosine, ε = 0.03, MinPts = 15; median of 5 runs."

    sl = k.S("Correctness", "About 40 seconds. First, are the clusters right? Every incremental update was compared "
                            "with a full DBSCAN rerun: core points, noise points and the grouping. Sixteen unit tests, "
                            "a random stress stream of 336 mixed steps, every benchmark setting five times, the "
                            "sliding window and the demo. There were zero mismatches, and the adjusted Rand index "
                            "on core points was exactly one everywhere. I also broke one step on purpose, and the "
                            "checker caught it, so the check itself works.")
    lead(k, sl, "Every update gave exactly the clusters of a full DBSCAN rerun.")
    data = [["Check", "What it covers", "Mismatches"],
            ["Unit tests (16)", "add, forget, splits, merges, both search modes", "0"],
            ["Random stress stream", "336 mixed add / forget steps", "0"],
            ["Benchmark", "48 settings × 5 runs, N up to 100,000", "0"],
            ["Sliding window", "30 steps of forget 500 + add 500", "0"],
            ["Real text + 4 dimensions", "20 Newsgroups (384-d), 64 to 768-d, 48 more settings", "0"],
            ["Demo on sample data", "A, B, C, D, E, including a split (8 → 9 clusters)", "0"]]
    k.table(sl, data, 0.9, 2.1, [3.3, 6.4, 1.8], size=16, rowh=0.5)
    k.text(sl, 0.9, 5.75, 11.5, 0.5, ["Same core points, same noise, same grouping; ARI on core points = 1.0000 in every check. "
                                      "A deliberately broken border step was caught."], size=16, color=INK, space=0)
    k.cap(sl, "Reference: full GPU rerun (B) at the same precision; B was checked against scikit-learn (A) wherever both "
              "ran. On real text one post on the ε boundary flips in float32 (none in float64).")
    order.append(sl)

    sl = k.S("Update Time", "About 45 seconds. This is the main metric: time to add or forget one batch, with 40,000 "
                            "memories in the bank. The dashed line is a full GPU rerun, about 133 milliseconds. Adding "
                            "a batch of up to 100 memories takes about 3 milliseconds, around 40 times faster. "
                            "Forgetting is harder: one or ten memories take 4 to 5 milliseconds, about 30 times "
                            "faster, but at 100 memories the speedup drops to about 6, because the forgotten "
                            "memories touch many clusters that must be checked for a split.")
    lead(k, sl, "At N = 40,000, small batches are added about 40× and forgotten up to 34× faster.")
    k.img(sl, "res_latency.png", 0.9, 2.1, 11.5, 3.9)
    k.text(sl, 0.9, 6.05, 11.5, 0.5, ["Numbers under the points: speedup over the full GPU rerun B."], size=15, color=GREY, space=0)
    k.cap(sl, "N = 40,000 memories. " + SETUP)
    order.append(sl)

    sl = k.S("Scaling", "About 50 seconds. The main metric is the time to add or forget one batch, compared with a full GPU rerun on the same GPU. Here the bank grows from 5,000 to 100,000 memories. A full rerun grows "
                        "roughly with N squared, while an incremental update only looks at the neighbors of the "
                        "batch, so the gap widens. At 100,000 memories, adding one memory is 241 times faster and "
                        "forgetting one is 196 times faster than a full GPU rerun. Large deletions, a thousand at "
                        "once, stay only two to three times faster, because they affect most of the clusters.")
    lead(k, sl, "The bigger the bank, the larger the gain: up to 241× for adding and 196× for forgetting.")
    k.img(sl, "res_speedup.png", 0.9, 2.1, 11.5, 3.9)
    k.cap(sl, "N = 100,000: full GPU rerun 0.82 s; add b = 1: 3.4 ms; forget b = 1: 4.2 ms. " + SETUP)
    order.append(sl)

    sl = k.S("Split Search vs Rebuild", "About 60 seconds. Now my split search. When a cluster may have split, there "
                                        "are two ways to find out. Rebuild relabels the whole affected cluster. The "
                                        "seeded search grows only from the seeds and stops early. I measured both. "
                                        "The seeded search wins when topics are large and only a few memories are "
                                        "forgotten: up to 1.9 times faster. When topics are small, or when many seeds "
                                        "exist, rebuild is cheaper, because every search round has a fixed GPU cost. So "
                                        "neither is always best. The auto rule picks one per batch from two numbers: "
                                        "the affected cores and the seeds. It was within 15 percent of the faster "
                                        "mode in 20 of 24 settings.")
    lead(k, sl, "The seeded search wins on large topics; an auto rule picks the cheaper mode per batch.")
    k.img(sl, "res_split.png", 0.9, 2.1, 11.5, 3.5)
    k.text(sl, 0.9, 5.7, 11.5, 0.8, ["**Auto rule:** seeded if affected cores ≥ 8,000 and seeds ≤ 0.3 × affected cores, "
                                     "else rebuild. Within 15% of the faster mode in 20 of 24 benchmark settings."],
           size=16, color=INK, space=0)
    k.cap(sl, "N = 40,000, topic size varied by the number of topics (100, 20, 5, 2). " + SETUP)
    order.append(sl)

    sl = k.S("Break-even and Fallback", "About 40 seconds. Incremental updates only pay off while the batch is small "
                                        "compared with the bank. Adding stays faster even at 70 percent of the bank. "
                                        "Forgetting reaches break-even at about 40 percent, and at 70 percent it is "
                                        "half as fast as starting over. That is why the fallback exists: above 30 "
                                        "percent the program reruns from scratch, which brought the 70 percent case "
                                        "from 20 milliseconds down to 11.")
    lead(k, sl, "Forgetting stops paying off at about 40% of the bank; above 30%, the fallback reruns.")
    k.img(sl, "res_crossover.png", 0.9, 2.1, 11.5, 3.9)
    k.cap(sl, "N = 20,000. Forget 70% of the bank: incremental 20.2 ms, with fallback 10.8 ms. " + SETUP)
    order.append(sl)

    sl = k.S("Agent Memory Stream", "About 35 seconds. Finally the agent scenario: a window of 20,000 memories. Each "
                                    "step forgets the oldest 500 and adds the newest 500. A full GPU rerun per step "
                                    "costs about 50 milliseconds. The incremental update costs about 21 milliseconds, "
                                    "2.4 times faster, steady over 30 steps, and the final clusters are exact. The "
                                    "fallback never fired, because 500 is only 2.5 percent of the bank.")
    lead(k, sl, "Forgetting and adding every step: 21 ms instead of 50 ms, still exact.")
    k.img(sl, "res_stream.png", 0.9, 2.1, 7.0, 4.1, align="left")
    k.box(sl, 8.3, 2.4, 4.1, 1.1, ["2.4× faster", "21.0 ms vs 50.5 ms per step"], style="hl", size=20)
    k.box(sl, 8.3, 3.75, 4.1, 1.1, ["Exact", "final clusters = full rerun"], style="plain", size=20)
    k.box(sl, 8.3, 5.1, 4.1, 1.1, ["0 fallbacks", "500 is 2.5% of the bank"], style="plain", size=20)
    k.cap(sl, "Window W = 20,000, b = 500 per step, one run of 30 steps. NVIDIA RTX A6000, PyTorch 2.15, "
              "64-d cosine, ε = 0.03, MinPts = 15.")
    order.append(sl)

    sl = k.S("Demo", "About 30 seconds. This is the output of the demo script on the sample data, which is included "
                     "with the code. It runs all five versions. The last part forgets the middle of the largest topic: "
                     "eight clusters become nine in about four milliseconds, and the check against scikit-learn says "
                     "exact. In the video I run this command live.")
    lead(k, sl, "python scripts/demo.py: all five versions on the sample data, one forced split.")
    demo = ["data: 2000 memories x 64 dims, device: cuda, eps=0.03, min_samples=15",
            "A  CPU batch (scikit-learn): 8 clusters, 200 noise in 276.8 ms",
            "B  GPU batch (full rerun): 80.3 ms                      exact=True",
            "D  GPU insertion, 5 batches of 100: ~3 ms each          exact=True",
            "E  GPU deletion, 4 batches of 200: 4.5-6.6 ms each      exact=True",
            ("E  forget the middle 45 of the biggest cluster (225):", RED),
            ("   4.1 ms, clusters 8 -> 9                             exact=True", RED),
            "C  CPU incremental, same insert + delete               exact=True",
            "All versions agree with a full DBSCAN rerun."]
    raw_text(sl, 0.9, 2.15, 11.5, 3.0, demo, size=15, fill=PANEL)
    k.text(sl, 0.9, 5.45, 11.5, 0.8, ["Each version is checked against scikit-learn. The red lines are the new "
                                      "feature: forgetting memories splits one topic into two, found on the GPU."],
           size=16, color=INK, space=0)
    k.cap(sl, "Output of scripts/demo.py on data/sample/memories.csv (RTX A6000). Timings vary by GPU; the exact checks do not.")
    order.append(sl)

    sl = k.S("Real Text Embeddings", "About 50 seconds. All results so far used synthetic memories, so I repeated the "
                                     "experiment on real text: 18,144 posts from the 20 Newsgroups corpus, embedded with "
                                     "the sentence model MiniLM into 384 dimensions, in random arrival order. With epsilon "
                                     "0.40, DBSCAN finds 50 topic clusters. Adding is about 15 times faster than a full "
                                     "GPU rerun. Forgetting one memory is 48 times faster, because a random post is "
                                     "usually noise and nothing has to be rechecked. Forgetting 10 to 1,000 posts is 6 to "
                                     "9 times faster. With a larger epsilon the clusters are bigger, and forgetting gains "
                                     "drop to 4 to 6 times. Every update was still exact, and the stream of forget 200, "
                                     "add 200 ran 4.7 times faster.")
    lead(k, sl, "On real sentence embeddings every update is still exact, and 4–48× faster than a rerun.")
    k.img(sl, "res_real.png", 0.9, 2.1, 11.5, 3.5)
    k.text(sl, 0.9, 5.7, 11.5, 0.8, ["**Stream** (window 15,000, forget 200 + add 200 per step): 8.7 ms vs 41.0 ms per "
                                     "step (4.7×), exact. Full rerun: 47 ms on the GPU, 2.1 s with scikit-learn."],
           size=16, color=INK, space=0)
    k.cap(sl, "20 Newsgroups (18,144 posts, headers and quotes removed), all-MiniLM-L6-v2, 384-d cosine, MinPts = 10, "
              "N = 17,144. RTX A6000; median of 5 runs. 82% / 61% of posts are noise at ε = 0.40 / 0.45.")
    order.append(sl)

    sl = k.S("Embedding Dimension", "About 30 seconds. Real embedding models produce 384 to 768 dimensions, more than my "
                                    "main experiments. I repeated them at 64, 128, 384 and 768 dimensions with 40,000 "
                                    "memories. A full rerun gets slower with the dimension, from 132 to 346 milliseconds, "
                                    "while a small update stays at 3 to 5 milliseconds. So the speedup grows: at 768 "
                                    "dimensions, adding one memory is 99 times and forgetting one 89 times faster.")
    lead(k, sl, "Higher dimensions make the full rerun slower, so the gain grows: up to 99× at 768-d.")
    k.img(sl, "res_dims.png", 0.9, 2.1, 11.5, 3.9)
    k.cap(sl, "Synthetic memories, N = 40,000, jitter scaled so the geometry is the same at every dimension; full GPU "
              "rerun 132 ms (64-d) to 346 ms (768-d). RTX A6000, ε = 0.03, MinPts = 15; median of 5 runs.")
    order.append(sl)

    # Conclusion -------------------------------------------------------------------
    order.append(outline(k, 4, "To conclude."))
    sl = k.S("Conclusion", "About 60 seconds. To answer the question from the proposal: yes. GPU incremental DBSCAN "
                           "updates the clusters faster than a full rerun and gives exactly the same clusters, also when "
                           "memories are forgotten. Following the mid-term feedback, I did not stop at reproducing "
                           "incremental insertion: I added exact deletion on the GPU, with a split search, an auto rule "
                           "and a fallback. It also held on real sentence embeddings. The limits: one GPU, deletion gains "
                           "shrink for large batches, and the auto rule thresholds were tuned on synthetic data. Next steps "
                           "would be memories from a running agent and a custom CUDA kernel to cut the fixed cost per "
                           "search round. Thank you.")
    lead(k, sl, "Yes: exact GPU updates for adding and forgetting, much faster than rerunning.")
    k.box(sl, 0.9, 2.15, 5.5, 3.95, [], style="hl")
    k.text(sl, 1.1, 2.3, 5.1, 0.5, ["[r]**What this project showed**[/r]"], size=19, space=0)
    k.text(sl, 1.1, 2.9, 5.1, 3.2, ["Exact in every check (0 mismatches)",
                                    "Add: up to 241× faster than a GPU rerun",
                                    "Forget: up to 196× faster (new feature)",
                                    "Stream: 2.4× (synthetic), 4.7× (real text)",
                                    "Real 384-d text embeddings: still exact",
                                    "Feedback answered: deletion added on top of insertion"],
           size=17, bullets=True, space=8)
    k.box(sl, 6.9, 2.15, 5.5, 3.95, [], style="plain")
    k.text(sl, 7.1, 2.3, 5.1, 0.5, ["**Limits and next steps**"], size=19, space=0)
    k.text(sl, 7.1, 2.9, 5.1, 3.2, ["Next: memories from a live agent",
                                    "Large deletions only 2–3× faster",
                                    "Auto rule thresholds tuned on this data",
                                    "Fixed cost per search round; a custom CUDA kernel could cut it",
                                    "Single updates on a small bank: CPU (C) is faster",
                                    "One GPU; multi-GPU not explored"],
           size=17, bullets=True, space=8)
    k.cap(sl, "All numbers from results/bench\\_full.json and results/bench\\_extra.json in the submitted code; "
              "NVIDIA RTX A6000, median of 5 runs.")
    order.append(sl)

    # Appendix: how to run ---------------------------------------------------------
    sl = k.S("Appendix: How to Run", "Appendix. These are the commands to install, test and benchmark the "
                                     "program. They are also in the README of the source code.")
    k.text(sl, 0.9, 1.5, 11.5, 0.5, ["Python 3.12 and an NVIDIA GPU with CUDA. Without a GPU, the tests run on the CPU."],
           size=17, space=0)
    code = ["# 1. install",
            "python3 -m venv .venv && source .venv/bin/activate",
            "pip install -r requirements.txt",
            "",
            "# 2. demo on the sample data (about 10 s; add --device cpu without a GPU)",
            "python scripts/demo.py",
            "",
            "# 3. correctness: every update is compared with a full DBSCAN rerun",
            "PYTHONPATH=src python -m pytest tests -q",
            "PYTHONPATH=src python tests/stress.py 24",
            "",
            "# 4. benchmark on one GPU (quick: a few minutes; full: about an hour)",
            "CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python bench/run_bench.py --quick --out results/bench_quick.json",
            "python bench/plots.py results/bench_full.json results/figures"]
    raw_text(sl, 0.9, 2.05, 11.5, 4.45, [(c, GREY) if c.startswith("#") else c for c in code], size=14, fill=PANEL)
    k.cap(sl, "Run from the project folder. Sample data: data/sample/memories.csv (2,000 synthetic agent-memory "
              "embeddings, 64-d). Windows: $env:PYTHONPATH=\"src\". Full details in README.md.")
    order.append(sl)

    # --- shorter talk: one outline at the start, no section dividers, and the slides
    # below dropped (their key points live in the speaker notes of the kept slides)
    CUT = {"Notation", "GPU Insertion", "Forgetting and Fallback", "Evaluation",
           "Update Time", "Demo"}
    first_outline = order[1]
    order = [s for s in order if s is first_outline or
             (s.shapes.title is None or s.shapes.title.text not in CUT | {"Outline"})]

    # --- reorder: keep only the slides in `order`
    ids = k.prs.slides._sldIdLst
    by_slide = {id(s): el for s, el in zip(k.prs.slides, list(ids))}
    keep = [by_slide[id(s)] for s in order]
    for el in list(ids):
        if el not in keep:
            k.prs.part.drop_rel(el.get(qn("r:id")))
        ids.remove(el)
    for el in keep:
        ids.append(el)
    n = k.save()
    print("saved", OUT, n, "slides")


if __name__ == "__main__":
    build()
