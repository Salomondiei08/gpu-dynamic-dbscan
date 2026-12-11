"""Build the final presentation (v3: six sections in teaching order, mechanics on every method slide).

Order: agent memory -> DBSCAN -> adding and forgetting -> the problem -> existing work -> the update
rules -> GPU parallelization -> experiments -> conclusion, with an outline divider before each section.
Keeps the proposal's title slide, theme and the agent diagram. Colour code on every chart:
blue = adding, orange = forgetting, grey = starting over (full DBSCAN rerun).
Previous versions: build_deck_v1.py, build_deck_v2.py.

Run:  .venv-slides/Scripts/python docs/final/figures.py --colour
      .venv-slides/Scripts/python docs/final/build_deck.py
"""
import copy
import os
import sys

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
SKILL = os.path.expanduser(
    "~/.claude/skills/synced/1c07c958-6554-4f45-a85c-03720a8fd10b_8f8ceb56-0ade-4bfc-a2ec-79402f2f4a49/"
    "lab-research-slides/scripts")
sys.path.insert(0, SKILL)
from slide_kit import FAINT, GREY, INK, PANEL, RED, Kit, bullet, put  # noqa: E402

SRC = os.path.join(ROOT, "docs", "proposal", "GPU_Incremental_DBSCAN_Proposal_Final.pptx")
OUT = os.path.join(HERE, "Final_Presentation.pptx")
IMG = os.path.join(HERE, "img")
DATE = "2026.12.09"   # change to the recording date

SECTIONS = ["Background: agent memory and DBSCAN", "The problem and existing work",
            "Updating without starting over", "Parallelization on the GPU", "Experiments and results",
            "Conclusion"]
BLUE, ORANGE = RGBColor(0x25, 0x63, 0xEB), RGBColor(0xEA, 0x58, 0x0C)
SETUP = "NVIDIA RTX A6000, 64-dimensional memories, cosine distance, ε = 0.03, MinPts = 15; median of 5 runs."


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
    """One plain sentence under the title (the message of the slide)."""
    return k.text(sl, 0.9, 1.5, 11.5, 0.5, [s], size=18, color=INK, space=0)


def outline(k, active, notes):
    """Section divider (lab style): the outline again, current section black, the others faint."""
    sl = k.S("Outline", notes)
    tb = k.text(sl, 0.9, 1.75, 11.0, 4.8, [], size=24)
    tf = tb.text_frame
    for i, n in enumerate(SECTIONS):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(18); bullet(p)
        put(p, f"{i + 1}.  {n}", 24, INK if i == active else FAINT)
    return sl


def raw_text(sl, x, y, w, h, lines, size=14, font="Consolas", color=INK, fill=None, bold=False):
    """Literal text (no markup parsing), for code, symbols and non-Latin quotes."""
    tb = sl.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if fill is not None:
        tb.fill.solid(); tb.fill.fore_color.rgb = fill
    tf = tb.text_frame; tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.15); tf.margin_top = tf.margin_bottom = Inches(0.1)
    for i, ln in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        ln, col = ln if isinstance(ln, tuple) else (ln, color)
        r = p.add_run(); r.text = ln
        r.font.name = font; r.font.size = Pt(size); r.font.color.rgb = col; r.font.bold = bold
        rpr = r._r.get_or_add_rPr()
        for tag in ("a:ea", "a:cs"):
            e = rpr.find(qn(tag))
            if e is None:
                e = rpr.makeelement(qn(tag), {}); rpr.append(e)
            e.set("typeface", font)
    return tb


def set_text(shape, old, new):
    for p in shape.text_frame.paragraphs:
        for r in p.runs:
            if old in r.text:
                r.text = r.text.replace(old, new)
                return True
    raise KeyError(f"{old!r} not found in {shape.text_frame.text!r}")


def find(sl, start):
    for sh in sl.shapes:
        if sh.has_text_frame and sh.text_frame.text.startswith(start):
            return sh
    raise KeyError(start)


def retext(shape, lines):
    """Replace each paragraph of a shape with plain text, keeping its first run's format."""
    paras = shape.text_frame.paragraphs
    for para, new in zip(paras, lines):
        runs = para.runs
        runs[0].text = new
        for r in runs[1:]:
            r._r.getparent().remove(r._r)


def set_notes(sl, notes):
    sl.notes_slide.notes_text_frame.text = notes


def steps_row(k, sl, y, items, hl=None, w=3.7, gap=0.2, x0=0.9, h=1.25, size=16):
    """Numbered boxes in a row, joined by arrows."""
    for i, (head, sub) in enumerate(items):
        x = x0 + i * (w + gap)
        k.box(sl, x, y, w, h, [head, sub], style="hl" if hl == i else "plain", size=size)
        if i < len(items) - 1:
            k.arrow(sl, x + w + 0.01, y + h / 2, x + w + gap - 0.01, y + h / 2)


# ------------------------------------------------------------------ build
def build():
    k = open_kit()
    P = list(k.prs.slides)          # proposal slides, P[0] = slide 1
    order = []

    # Title -------------------------------------------------------------------------------------
    t = P[0]
    set_text(find(t, "GPU-Accelerated"), "GPU-Accelerated Incremental DBSCAN for AI Agent Memory",
             "GPU Fully Dynamic DBSCAN for AI Agent Memory")
    for sh in t.shapes:
        if sh.has_text_frame and "(Project Proposal)" in sh.text_frame.text:
            set_text(sh, "(Project Proposal)", "(Final Presentation)")
        if sh.has_text_frame and "2026.10.31" in sh.text_frame.text:
            set_text(sh, "2026.10.31", DATE)
    set_text(find(t, "Keeping memory"), "Keeping memory clusters up to date without re-clustering everything",
             "Adding and forgetting memories without re-clustering everything")
    set_notes(t, "Hello, I am Salomon Diei from DICE Lab. This is my final presentation for the parallel data mining "
                 "project: GPU fully dynamic DBSCAN for AI agent memory. Fully dynamic means that memories can be added "
                 "and also forgotten, and the clustering has to stay correct after both.")
    order.append(t)

    # ============================ 1. Background ===================================================
    order.append(outline(k, 0, "The talk has six parts. First the background: what the memory of an AI agent is, "
                               "how DBSCAN groups it into topics, and which operations change the memory. Then the "
                               "problem and what already exists. Then how the clusters are updated without starting "
                               "over, how this runs in parallel on the GPU, the experiments, and the conclusion."))

    ag = P[3]
    for start, lines in (("An agent uses", ["An agent stores its past experiences in a memory bank and reuses the most similar ones."]),
                         ("Goal", ["Goal"]), ("Task agent", ["Task agent", "a language model"]),
                         ("Environment", ["Environment", "e.g. a household game"]),
                         ("action", ["action"]), ("observation", ["observation"]),
                         ("Memory bank", ["Memory bank", "past experiences"]),
                         ("top-K", ["the K most similar", "memories"]),
                         ("Our data", ["One memory = one embedding", "a vector of numbers; similar meaning → similar vectors"]),
                         ("Simplified", ["Simplified from our agent setup."])):
        retext(find(ag, start), lines)
    ag.shapes.title.text = "AI Agent Memory"
    for p in ag.shapes.title.text_frame.paragraphs:
        p.alignment = PP_ALIGN.CENTER
    set_notes(ag, "First, what is agent memory. An AI agent, here a language model, receives a goal and acts in an "
                  "environment, for example a household game. To act better, it keeps a memory bank of its past "
                  "experiences. Before acting, it retrieves the K memories most similar to the current goal and uses "
                  "them as examples. Each memory is stored as an embedding: a vector of numbers produced by a "
                  "language model, so that two memories with a similar meaning have vectors pointing in a similar "
                  "direction. This memory bank is the data of my project.")
    order.append(ag)

    sl = k.S("Grouping Memories with DBSCAN",
             "As the memory bank grows, we want to organize it into topics, for example all experiences about "
             "cooking. Grouping similar vectors is clustering, and I use DBSCAN. It has two parameters and three rules. "
             "Two memories are neighbours if their distance is at most epsilon, the dashed circle. A memory with at "
             "least MinPts neighbours, itself included, is a core memory: it sits in a dense region. Core memories "
             "that are neighbours belong to the same cluster, and so do chains of them. A non-core memory next to a "
             "core joins its cluster as a border memory, and a memory with no core nearby is noise. For embeddings "
             "the distance is the cosine distance. DBSCAN fits memory well: we do not need to know the number of "
             "topics in advance, topics can have any shape, and one-off memories simply become noise.")
    lead(k, sl, "DBSCAN finds topics as dense regions of memories, and marks isolated memories as noise.")
    k.img(sl, "c_dbscan.png", 0.6, 1.95, 6.3, 4.6, align="left")
    k.text(sl, 7.0, 2.1, 5.5, 2.9, ["**Neighbours:** distance ≤ ε (cosine distance)",
                                    "**Core:** at least MinPts neighbours, itself included",
                                    "**Cluster:** cores linked by chains of neighbours, plus the border memories next to them",
                                    "**Noise:** no core within ε"], size=17, space=10)
    k.box(sl, 7.0, 4.95, 5.5, 1.5, [], style="panel")
    k.text(sl, 7.15, 5.0, 5.2, 0.4, ["**Why DBSCAN for memory**"], size=16, space=0)
    k.text(sl, 7.15, 5.4, 5.2, 1.0, ["no fixed number of topics; topics of any shape",
                                     "one-off memories simply become noise"], size=15, bullets=True, space=2)
    k.cap(sl, "Illustrative 2D example computed with scikit-learn DBSCAN (ε = 0.5, MinPts = 4). "
              "Cosine distance d(x, y) = 1 − x·y / (‖x‖ ‖y‖).")
    order.append(sl)

    sl = k.S("Adding and Forgetting",
             "The memory bank is not fixed. Two operations change it. Adding: after every task the agent writes its "
             "new experience. Forgetting: memories are also removed. The memory has a limited size, so a simple rule "
             "is a window that keeps only the last W memories: each step forgets the oldest and adds the newest. "
             "Memories can also be outdated or wrong, memory consolidation replaces old entries by better ones, "
             "which is a forget plus an add, and a user can ask to delete their data. After every one of these "
             "changes, the clusters must be correct again.")
    lead(k, sl, "The memory bank changes all the time: new experiences are added, old or useless ones are forgotten.")
    k.img(sl, "c_window.png", 0.9, 2.05, 11.5, 1.85)
    k.box(sl, 0.9, 4.15, 5.5, 2.25, [], style="plain")
    k.text(sl, 1.1, 4.25, 5.1, 0.45, ["**Adding**"], size=19, space=0)
    k.text(sl, 1.1, 4.8, 5.1, 1.5, ["after every task, the agent writes its new experience"], size=17, bullets=True)
    k.box(sl, 6.9, 4.15, 5.5, 2.25, [], style="hl")
    k.text(sl, 7.1, 4.25, 5.1, 0.45, ["[r]**Forgetting**[/r]"], size=19, space=0)
    k.text(sl, 7.1, 4.75, 5.1, 1.6, ["limited size: keep only the last W memories",
                                     "outdated or wrong memories are removed",
                                     "consolidation replaces entries (forget + add)",
                                     "a user asks to delete their data"], size=16, bullets=True, space=2)
    k.cap(sl, "After each change, the clusters must again be exactly the DBSCAN clusters of the current memory bank.")
    order.append(sl)

    # ============================ 2. Problem and existing work ====================================
    order.append(outline(k, 1, "Second part: the problem, and what already exists."))

    pr = P[4]
    set_text(find(pr, "Clustering B"), "Clustering B groups related experiences. A full rerun after each batch repeats work.",
             "Re-clustering everything after every change repeats almost all of the work.")
    set_text(find(pr, "Can GPU incremental"),
             "Can GPU incremental DBSCAN update the clusters faster than a full rerun, with exactly the same clusters?",
             "Can the GPU update the clusters faster than re-clustering everything, and get exactly "
             "the same result, when memories are added and forgotten?")
    set_text(find(pr, "Illustrative"), "Illustrative 2D projection; real memory embeddings have hundreds of dimensions. Scope: insertions only.",
             "Illustrative 2D picture; real embeddings have hundreds of dimensions. Proposal: adding only. Final project: adding and forgetting.")
    retext(find(pr, "Full rerun"), ["Re-clustering: all 1,001,000 memories again"])
    for sh in list(pr.shapes):
        if sh.shape_type == 13:
            sh._element.getparent().remove(sh._element)
    k.img(pr, "c_problem.png", 0.72, 2.1, 5.57, 4.35)
    set_notes(pr, "Now the problem. The standard way to keep the clusters correct is to run DBSCAN again on the whole "
                  "memory bank after every change. With one million stored memories and one thousand new ones, all "
                  "one million and one thousand are processed again, although almost nothing changed. DBSCAN needs "
                  "the neighbours of every memory, so a full run costs roughly N squared distance computations. "
                  "My research question: when memories are added and forgotten, can the GPU update the clusters "
                  "faster than re-clustering everything, and still get exactly the same result? In the proposal I "
                  "only handled adding; the final project also handles forgetting.")
    order.append(pr)

    sl = k.S("What Already Exists",
             "What already exists? DBSCAN is from 1996. In 1998 the same authors gave exact rules to insert and "
             "delete points without starting over, but sequential, on the CPU, one point at a time. In 2017 Gan and "
             "Tao proved that exact dynamic DBSCAN has no efficient worst-case guarantee beyond two dimensions, so "
             "the newer dynamic methods, from 2017 and 2025, are approximate. On the GPU there are fast DBSCAN "
             "implementations, G-DBSCAN, FDBSCAN and NVIDIA cuML, but they all cluster a fixed dataset: any change "
             "means running again from scratch. As far as I could find, no GPU method handles deletions exactly. "
             "That is the gap.")
    lead(k, sl, "Exact insert and delete exist only on the CPU; GPU DBSCAN always re-clusters from scratch.")
    Y, N_ = "✓", "✗"
    data = [["Method", "On the GPU", "Add", "Forget", "Exact"],
            ["DBSCAN (Ester et al., 1996)", N_, N_, N_, Y],
            ["Incremental DBSCAN (Ester et al., 1998)", N_, Y, Y, Y],
            ["Dynamic DBSCAN (Gan & Tao 2017; Shin et al. 2025)", N_, Y, Y, "approx.*"],
            ["GPU DBSCAN: G-DBSCAN, FDBSCAN, cuML", Y, N_, N_, Y],
            ["This project", Y, Y, Y, Y]]
    k.table(sl, data, 0.9, 2.15, [5.5, 1.7, 1.4, 1.4, 1.5], size=17, rowh=0.62, bold_rows=(5,),
            red_cells={(5, 1), (5, 2), (5, 3), (5, 4)})
    k.cap(sl, "*Exact only in 2D. Exact = the same clusters as a full DBSCAN run. Ester et al. KDD 1996 and VLDB 1998; "
              "Gan & Tao SIGMOD 2017; Shin et al. AISTATS 2025; Andrade et al. ICCS 2013; Prokopenko et al. ICPP 2023; "
              "NVIDIA RAPIDS cuML. \"No GPU method handles deletions exactly\" is to our knowledge (checked 2026-12-09).")
    order.append(sl)

    sl = k.S("Mid-term Feedback",
             "After the mid-term presentation, the professor wrote: if the same research or implementation already "
             "exists, do not just reproduce it, add a feature. Incremental insertion exists on the CPU, and GPU "
             "DBSCAN exists, so insertion on the GPU alone would be close to existing work. So I added what is "
             "missing: exact deletion on the GPU. Deletion is the harder direction, because it can split a cluster, "
             "and I designed a parallel search to detect those splits.")
    lead(k, sl, "The remark, and the feature I added because of it.")
    k.box(sl, 0.9, 2.15, 5.4, 3.0, [], style="panel")
    raw_text(sl, 1.05, 2.3, 5.1, 1.3, ["“동일한 기존 연구나 구현이 이미 있다면,", "그대로 재현하지 말고", "기능을 추가해 주시기 바랍니다.”"],
             size=17, font="Malgun Gothic")
    k.text(sl, 1.05, 3.65, 5.1, 1.4, ["“If the same research or implementation already exists, do not just "
                                      "reproduce it: add a feature.”"], size=17, color=GREY)
    k.box(sl, 7.0, 2.15, 5.4, 1.35, ["Already exists", "Insert and delete on the CPU (1998).",
                                     "DBSCAN on the GPU, from scratch only."], style="plain", size=18)
    k.arrow(sl, 9.7, 3.55, 9.7, 4.05)
    k.box(sl, 7.0, 4.1, 5.4, 1.6, ["The feature I added", "Exact deletion on the GPU,",
                                   "with a parallel search that detects", "clusters that split."], style="hl", size=18)
    k.cap(sl, "Remark from the mid-term feedback on the 2026.11.04 presentation; English translation ours.")
    order.append(sl)

    # ============================ 3. Updating without starting over ================================
    order.append(outline(k, 2, "Third part: the update rules, first for adding, then for forgetting. These rules "
                               "say what has to be recomputed. The next part shows how it runs in parallel."))

    sl = k.S("Adding Memories",
             "Adding first. The key fact is locality: a new memory can only change memories within epsilon of it, "
             "because only their neighbour counts change. In this example eight new memories, the stars, arrive "
             "between the blue and the orange cluster. Only seven stored memories, the circled ones, are within "
             "epsilon of a new one. Everything else is not touched. The update has three steps. One: compute the "
             "distances from the new memories to the stored ones. Two: update the neighbour counts; some memories "
             "reach MinPts and become cores. Three: merge the clusters that the new cores connect. Here, blue and "
             "orange become one cluster. Adding can only merge clusters, never split them.")
    lead(k, sl, "A new memory only changes memories within ε of it, so only those are re-examined.")
    k.img(sl, "c_insert.png", 0.9, 1.95, 11.5, 3.25)
    steps_row(k, sl, 5.25, [("1  Distances", "new memories × stored memories"),
                            ("2  Counts and cores", "counts go up; new cores appear"),
                            ("3  Merge clusters", "clusters linked by new cores become one")], size=15, h=1.05)
    k.cap(sl, "Rules from incremental DBSCAN (Ester et al., 1998). Illustrative 2D example computed with scikit-learn "
              "(ε = 0.5, MinPts = 3).")
    order.append(sl)

    sl = k.S("Why Forgetting Is Hard",
             "Now forgetting. Here is one cluster: two dense groups joined by a thin chain of memories. The agent "
             "forgets three memories in the middle, the red crosses. Now the two groups are no longer connected, so "
             "one cluster became two. This is the difference with adding. Adding can only merge, and merging is easy "
             "to do in parallel with union-find. Forgetting can split, union-find cannot undo a merge, and to know "
             "whether a cluster is still connected you would normally traverse the whole cluster again.")
    lead(k, sl, "Adding can only merge clusters. Forgetting can split one cluster into two.")
    k.img(sl, "c_split.png", 0.9, 2.05, 11.5, 3.9)
    k.cap(sl, "Illustrative 2D example computed with scikit-learn DBSCAN (ε = 0.5, MinPts = 3). Grey: noise.")
    order.append(sl)

    sl = k.S("Where Can a Cluster Split?",
             "So where can a cluster split? Picture the cores as people holding hands: a cluster stays in one piece "
             "while the chain of hands is unbroken. Step one, the lost cores: cores that were forgotten, or that "
             "lost neighbours and now have fewer than MinPts. Only they let go of hands. Step two: a cluster with no "
             "lost core cannot split, so all those clusters are skipped. Step three, the seeds: the remaining cores "
             "within epsilon of a lost core, at the edge of the hole. If a cluster split, each piece was connected to "
             "the rest only through lost cores, so each piece contains a seed. Therefore it is enough to check one "
             "thing: which seeds are still connected to each other through remaining cores.")
    lead(k, sl, "Only clusters that lost a core can split, and the cores at the edge of the hole decide if they did.")
    k.img(sl, "c_seeds.png", 0.9, 1.95, 11.5, 2.8)
    k.text(sl, 0.9, 4.85, 11.5, 1.7, ["**1  Lost cores:** cores that were forgotten, or now have fewer than MinPts neighbours.",
                                      "**2  Only clusters with a lost core can split.** All other clusters are skipped.",
                                      "**3  Seeds:** remaining cores within ε of a lost core. Every piece of a split "
                                      "cluster contains a seed, so we only check which seeds are still connected."],
           size=17, space=8)
    k.cap(sl, "Same example as the previous slide (close-up). Red cross: forgotten core. Black ring: seed. "
              "Lost-core cases follow incremental DBSCAN (Ester et al., 1998).")
    order.append(sl)

    # ============================ 4. Parallelization on the GPU ====================================
    order.append(outline(k, 3, "Fourth part: parallelization. Here is how these steps run on the GPU, and the "
                               "parallel seed search, which is the part I designed."))

    sl = k.S("What Runs in Parallel",
             "How does this run on the GPU? Memories are unit vectors, so the cosine distance is at most epsilon "
             "exactly when the dot product is at least one minus epsilon. So all distances between a batch of b "
             "memories and the N stored memories are one matrix product, b by N, computed in tiles that fit in GPU "
             "memory. Each cell is independent, so thousands of GPU threads compute them at once. Counting is also "
             "independent: each memory sums its own row or column. Only merging needs coordination, because two "
             "threads may want to join the same clusters at the same time. For that I use a parallel union-find: "
             "every edge hooks the larger root onto the smaller one with an atomic minimum, then paths are "
             "shortened by pointer jumping, repeated until nothing changes. The table shows every step of adding "
             "and forgetting, and which ones need coordination.")
    lead(k, sl, "Distances and counts are independent per cell; only merging needs threads to coordinate.")
    k.img(sl, "c_gpu.png", 0.9, 1.95, 11.5, 2.5)
    data = [["Step", "GPU operation", "Coordination"],
            ["Distances", "one matrix product (batch × stored), in tiles", "none"],
            ["Counts and cores", "each memory sums its own row / column", "none"],
            ["Merge clusters", "parallel union-find: atomic minimum + pointer jumping", "yes"],
            ["Split search (forgetting)", "one matrix product per round + atomic claim + union-find", "yes"]]
    k.table(sl, data, 0.9, 4.55, [3.2, 6.6, 1.7], size=15, rowh=0.4, red_cells={(4, 0)})
    k.cap(sl, "Unit vectors: cosine distance ≤ ε  ⇔  x·y ≥ 1 − ε. Implemented with PyTorch tensor operations on CUDA.")
    order.append(sl)

    sl = k.S("Parallel Seed Search",
             "This is my main contribution: the parallel seed search, which decides whether a cluster split. One "
             "search starts from every seed, and all searches advance together, one round at a time. In a round: "
             "first, one matrix product between the current frontiers and the cores of the affected clusters gives "
             "every search its new neighbours at once. Second, an unvisited core reached by several searches is "
             "claimed by one of them, the smallest id, with an atomic minimum. Third, when a search reaches a core "
             "that another search already owns, the two are in the same piece, and union-find merges them. Fourth, "
             "each cluster is checked: if only one group is left, there is no split; if at most one group is still "
             "growing, every other group is complete, so it is a separate piece and gets a new cluster id, and the "
             "growing group keeps the old id. Then we stop. In the example, after round 2 the left search cannot "
             "grow, so in round 3 we stop: the left piece is a new cluster, and the white cores on the right are never "
             "visited. That is where the time is saved compared with traversing the whole cluster.")
    lead(k, sl, "One search per seed, all advancing together; stop as soon as at most one search is still growing.")
    k.img(sl, "c_search.png", 0.9, 1.95, 6.6, 2.3, align="left")
    k.box(sl, 7.7, 1.95, 4.7, 4.5, [], style="panel")
    k.text(sl, 7.85, 2.0, 4.45, 0.45, ["**One round, on the GPU**"], size=16, space=0)
    k.text(sl, 7.85, 2.5, 4.45, 3.9, ["**1  Expand:** frontiers × cores of the affected cluster, one matrix product for all searches",
                                      "**2  Claim:** a newly reached core goes to the smallest search id (atomic minimum)",
                                      "**3  Meet:** reaching a core owned by another search → union-find merges the two",
                                      "**4  Check:** one group left → no split. At most one still growing → the others "
                                      "are new clusters. Stop."], size=14, space=6)
    k.text(sl, 0.9, 4.45, 6.6, 1.9, ["Every piece of a split cluster contains a seed, so the groups of seeds that "
                                     "meet are exactly the new clusters.",
                                     "The search stops early: the largest piece is never fully traversed."],
           size=15, bullets=True, space=8)
    k.cap(sl, "Illustrative chain with one forgotten core. Blue and orange: the two searches; white: never visited.")
    order.append(sl)

    # ============================ 5. Experiments and results =======================================
    order.append(outline(k, 4, "Fifth part: the experiments. First the setup, then correctness, then speed."))

    sl = k.S("Experimental Setup",
             "The setup. I compare three things. The baseline is a full DBSCAN run on the same GPU after every change, "
             "which is what existing GPU DBSCAN does. My incremental update, for adding and forgetting, is what I "
             "measure. scikit-learn DBSCAN in double precision is the reference answer that every result must "
             "match. Every speedup is the time of the full GPU run divided by the time of my update, on the same GPU, "
             "so the comparison isolates the incremental method. I also implemented the 1998 CPU method as a second "
             "reference: for one change on a small memory it is faster than my GPU update, but with a hundred changes "
             "at once my update is 8 to 36 times faster. The data: synthetic memories, which let me control size up "
             "to 100,000 memories and cluster shape, and real text embeddings. Times are the median of five runs on "
             "an RTX A6000.")
    lead(k, sl, "Speedup = time of a full DBSCAN run ÷ time of my update, on the same GPU and data.")
    k.box(sl, 0.9, 2.15, 3.6, 2.0, ["Baseline", "full DBSCAN on the GPU", "after every change"], style="plain", size=17)
    k.box(sl, 4.85, 2.15, 3.6, 2.0, ["My update", "incremental adding", "and forgetting, GPU"], style="hl", size=17)
    k.box(sl, 8.8, 2.15, 3.6, 2.0, ["Reference answer", "scikit-learn DBSCAN", "(CPU, double precision)"], style="plain", size=17)
    data = [["", "Synthetic memories", "Real text"],
            ["Data", "topics on the unit sphere + 10% noise", "20 Newsgroups posts, MiniLM sentence model"],
            ["Size, dimension", "5,000 – 100,000 memories, 64-d", "18,144 posts, 384-d"],
            ["Parameters", "ε = 0.03, MinPts = 15", "ε = 0.40, MinPts = 10"],
            ["Measured", "time per update (median of 5), speedup", "same"]]
    k.table(sl, data, 0.9, 4.35, [2.6, 4.6, 4.3], size=14, rowh=0.42)
    k.cap(sl, "NVIDIA RTX A6000 (48 GB), PyTorch 2.15, cosine distance. Second reference: the 1998 CPU method, faster for "
              "one change on 5,000 memories (0.15 ms vs 1.3 ms), 8–36× slower for 100 changes at once.")
    order.append(sl)

    sl = k.S("Correctness",
             "Is the result exactly right? After every update, my clusters are compared with a full scikit-learn run "
             "on the same memories, with three conditions: the same core memories, the same noise memories, and the "
             "cores grouped the same way, measured by an adjusted Rand index of exactly one. Border memories are not "
             "required to match: a border memory next to two clusters may legally go to either, even in scikit-learn. "
             "This check ran in sixteen unit tests, in a random stress stream of 336 add and forget steps, checked after "
             "every step, which covered 47 merges, 43 splits and 90 clusters disappearing, in every benchmark setting, "
             "and on the real text. There were zero mismatches. To show that the check can fail, I planted a bug in "
             "the border step: the checker flagged 25 of 42 steps.")
    lead(k, sl, "After every update, the clusters matched a full scikit-learn run exactly: 0 mismatches.")
    k.box(sl, 0.9, 2.1, 5.0, 4.25, [], style="panel")
    k.text(sl, 1.05, 2.15, 4.7, 0.45, ["**The check, after every update**"], size=16, space=0)
    k.text(sl, 1.05, 2.65, 4.7, 2.4, ["my clusters  vs  full scikit-learn run",
                                      "**1**  same core memories",
                                      "**2**  same noise memories",
                                      "**3**  cores grouped the same way (adjusted Rand index = 1)"], size=16, space=8)
    k.text(sl, 1.05, 5.0, 4.7, 1.3, ["Border memories next to two clusters may legally go to either one, so they "
                                     "are not compared."], size=13, color=GREY, space=0)
    data = [["Where", "Size", "Mismatches"],
            ["Unit tests", "16 tests", "0"],
            ["Random stress stream", "336 steps: 47 merges, 43 splits, 90 clusters vanished", "0"],
            ["Benchmark", "48 settings × 5 runs, up to 100,000 memories", "0"],
            ["Real text", "17,144 posts, 384-d", "0"],
            ["Planted bug", "bug in the border step", "25 of 42 steps flagged"]]
    k.table(sl, data, 6.2, 2.1, [1.9, 3.0, 1.3], size=13, rowh=0.68, bold_rows=(5,))
    k.cap(sl, "Above 40,000 memories the reference is the full GPU run, which matched scikit-learn at every size where both ran.")
    order.append(sl)

    sl = k.S("Faster as Memory Grows",
             "Now speed, one change at a time. A full run gets much slower as the memory grows, roughly with N "
             "squared. My update only looks at the neighbourhood of the change, so it stays around 3 to 4 "
             "milliseconds. So the gain grows with the memory: with 100,000 memories, adding one memory is 241 "
             "times faster than a full GPU run, and forgetting one is 196 times faster.")
    lead(k, sl, "One change at a time: the larger the memory, the larger the gain, up to 241×.")
    k.img(sl, "c_scaling.png", 0.9, 2.0, 11.5, 4.2)
    k.cap(sl, "With 100,000 memories: full GPU run 818 ms; add one 3.4 ms; forget one 4.2 ms. " + SETUP)
    order.append(sl)

    sl = k.S("Many Changes at Once",
             "What if many memories change at once? Adding stays fast: 52 times faster for a thousand new memories. "
             "Forgetting gains shrink: 36 times for a hundred, 2.7 times for a thousand, because forgetting a "
             "thousand random memories touches clusters holding 87 percent of the memory. For forgetting, the "
             "program chooses how to check splits: if the affected clusters are large and the seeds few, it runs "
             "the parallel seed search, here for the batch of a hundred. Otherwise it simply rebuilds the affected "
             "clusters, which is cheaper when they are small. Optionally, when one batch is more than 30 percent of "
             "the memory, it falls back to a full run, because past about 40 percent incremental forgetting stops "
             "paying off.")
    lead(k, sl, "Adding stays fast. Forgetting 1,000 at once touches 87% of the memory, so the gain shrinks.")
    k.img(sl, "c_batch.png", 0.9, 1.95, 11.5, 3.75)
    k.text(sl, 0.9, 5.75, 11.5, 0.8, ["Split check chosen per batch: seed search if the affected clusters are large "
                                      "and the seeds few (here: 100), else rebuild the affected clusters. Optional "
                                      "full run when a batch exceeds 30% of the memory."], size=15, color=INK, space=0)
    k.cap(sl, "100,000 memories stored. " + SETUP)
    order.append(sl)

    sl = k.S("An Agent's Memory Stream",
             "Now the agent scenario from the background part: a window of 20,000 memories. At every step the agent "
             "forgets the oldest 500 and adds the newest 500. A full GPU run costs about 50 milliseconds per step. My "
             "update costs about 21 milliseconds, 2.4 times faster, stable over 30 steps, and the final clusters are "
             "exactly right.")
    lead(k, sl, "Every step: forget the oldest 500, add the newest 500. 21 ms instead of 50 ms, still exact.")
    k.img(sl, "c_stream.png", 0.9, 2.0, 7.3, 4.0, align="left")
    k.box(sl, 8.5, 2.3, 3.9, 1.15, ["2.4× faster", "21 ms vs 50 ms per step"], style="hl", size=20)
    k.box(sl, 8.5, 3.7, 3.9, 1.15, ["Exact", "same clusters as a full run"], style="plain", size=20)
    k.box(sl, 8.5, 5.1, 3.9, 1.15, ["20,000 memories", "500 forgotten + 500 added"], style="plain", size=20)
    k.cap(sl, "One run of 30 steps; 21 ms is the mean per step. NVIDIA RTX A6000, 64-dimensional memories, cosine "
              "distance, ε = 0.03, MinPts = 15.")
    order.append(sl)

    sl = k.S("Real Text",
             "The previous results use synthetic memories, so I repeated the experiment on real text: 18,144 posts of "
             "the 20 Newsgroups dataset, embedded with the MiniLM sentence model into 384 dimensions. Every update "
             "was still exactly right. Adding was 8 to 16 times faster than a full run, forgetting 6 to 48 times. "
             "Forgetting one post is very fast because a random post is usually noise, so no cluster has to be "
             "checked.")
    lead(k, sl, "On real sentence embeddings, every update was still exact, and 6 to 48 times faster.")
    k.img(sl, "c_real.png", 0.9, 2.0, 11.5, 4.0)
    k.cap(sl, "20 Newsgroups (18,144 posts; 17,144 stored at the start), all-MiniLM-L6-v2 (384 dimensions), ε = 0.40, "
              "MinPts = 10, 50 clusters. With larger clusters (ε = 0.45) forgetting gains are 4 to 18×. RTX A6000; median of 5 runs.")
    order.append(sl)

    # ============================ 6. Conclusion ======================================================
    order.append(outline(k, 5, "Last part: what is mine, and the conclusion."))

    sl = k.S("Borrowed vs Mine",
             "To be clear about what is mine. Borrowed: the DBSCAN definitions, the 1998 rules for inserting and "
             "deleting one point, the general GPU ideas of distances as a matrix product and union-find for merging, "
             "and the libraries PyTorch and scikit-learn. Mine: exact deletion on the GPU with the parallel seed "
             "search, the rule that picks the seed search or a rebuild, the GPU insertion code, the optional "
             "fallback, and the tests that check every update.")
    lead(k, sl, "What I reused, and what I designed and built.")
    k.box(sl, 0.9, 2.15, 5.5, 4.2, [], style="plain")
    k.text(sl, 1.1, 2.3, 5.1, 0.5, ["**Borrowed**"], size=20, space=0)
    k.text(sl, 1.1, 2.9, 5.1, 3.4, ["DBSCAN definitions (1996)",
                                    "Insert and delete rules for one point, CPU (1998)",
                                    "GPU ideas: distances as a matrix product, union-find for merging",
                                    "PyTorch; scikit-learn as the reference"], size=18, bullets=True, space=10)
    k.box(sl, 6.9, 2.15, 5.5, 4.2, [], style="hl")
    k.text(sl, 7.1, 2.3, 5.1, 0.5, ["[r]**Mine**[/r]"], size=20, space=0)
    k.text(sl, 7.1, 2.9, 5.1, 3.4, ["Exact deletion on the GPU with the parallel seed search",
                                    "Rule that picks the seed search or a rebuild",
                                    "Insertion on the GPU",
                                    "Optional fallback to a full run above 30% of the memory",
                                    "Tests that check every update against the reference"],
           size=18, bullets=True, space=10)
    order.append(sl)

    sl = k.S("Conclusion",
             "To answer the research question: yes. On the GPU, the clusters can be updated after adding and "
             "forgetting much faster than re-clustering everything, with exactly the same result. Following the "
             "feedback, I added exact deletion on the GPU, with a parallel seed search that detects split clusters. "
             "The limits: forgetting many memories at once gains only two to three times on a large memory; with "
             "5,000 memories forgetting is no faster than a full run, and for a single change the 1998 CPU method is "
             "faster. The rule that picks the split check was tuned on this data, and I used one GPU. Next, I would "
             "test it on memories from a running agent. Thank you.")
    lead(k, sl, "Yes: on the GPU, adding and forgetting update the clusters exactly, much faster than re-clustering.")
    k.box(sl, 0.9, 2.15, 5.5, 3.95, [], style="hl")
    k.text(sl, 1.1, 2.3, 5.1, 0.5, ["[r]**What this project showed**[/r]"], size=19, space=0)
    k.text(sl, 1.1, 2.9, 5.1, 3.2, ["Exact after every update (0 mismatches)",
                                    "Add one memory: up to 241× faster",
                                    "Forget one memory: up to 196× faster (the new feature)",
                                    "Agent stream: 2.4× faster; real text: 6 to 48×",
                                    "Feedback answered: exact deletion on the GPU"],
           size=17, bullets=True, space=8)
    k.box(sl, 6.9, 2.15, 5.5, 3.95, [], style="plain")
    k.text(sl, 7.1, 2.3, 5.1, 0.5, ["**Limits and next steps**"], size=19, space=0)
    k.text(sl, 7.1, 2.9, 5.1, 3.2, ["Forgetting 1,000 at once: only 2.7× faster",
                                    "5,000 memories: forgetting no faster than a full run; the 1998 CPU method wins for one change",
                                    "Split-check rule tuned on this data",
                                    "One GPU only",
                                    "Next: memories from a running agent"],
           size=17, bullets=True, space=8)
    k.cap(sl, "All numbers from results/bench\\_full.json and results/bench\\_extra.json in the submitted code; "
              "NVIDIA RTX A6000, median of 5 runs.")
    order.append(sl)

    # Appendix ------------------------------------------------------------------------------------------
    sl = k.S("Appendix: How to Run", "Appendix. These are the commands to install, test and benchmark the "
                                     "program. They are also in the README of the source code.")
    k.text(sl, 0.9, 1.5, 11.5, 0.5, ["Python 3.10+. A CUDA GPU is optional: without one, everything runs on the CPU (slower)."],
           size=17, space=0)
    code = ["# 1. install",
            "python3 -m venv .venv && source .venv/bin/activate",
            "pip install -r requirements.txt",
            "",
            "# 2. demo on the sample data (about 10 s; add --device cpu without a GPU)",
            "python scripts/demo.py",
            "",
            "# 3. correctness: every update is compared with a full DBSCAN run",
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

    # --- spoken notes (notes.py) replace the drafts above
    from notes import NOTES
    assert len(order) == len(NOTES), (len(order), len(NOTES))
    for i, sl in enumerate(order, 1):
        set_notes(sl, NOTES[i])

    # --- keep only the slides in `order`, in that order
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
