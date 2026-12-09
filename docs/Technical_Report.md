# GPU Fully Dynamic DBSCAN for AI Agent Memory

Technical report, High Performance Data Mining project, KOREATECH. Salomon Diei, 2026-12-09.

## 1. Problem

An AI agent stores its experiences as embedding vectors (the memory bank) and groups related memories with DBSCAN under cosine distance. The bank changes all the time: new memories are added after every task, and old or useless ones are forgotten. Rerunning DBSCAN after every change costs O(N^2) distance work, which grows quickly with the bank.

Question: can the clusters be updated on the GPU, after both additions and deletions, faster than a full rerun and with exactly the same result?

## 2. Mid-term feedback and what changed

The mid-term remark was: "동일한 기존 연구나 구현이 이미 있다면, 그대로 재현하지 말고 기능을 추가해 주시기 바랍니다." (If the same research or implementation already exists, do not just reproduce it: add a feature.)

What already exists:

| Work | Runs on | Updates | Exact |
|---|---|---|---|
| DBSCAN (Ester et al., KDD 1996) | CPU | none | yes |
| IncDBSCAN (Ester et al., VLDB 1998) | CPU, sequential | insert + delete | yes |
| Gan & Tao (SIGMOD 2017) | CPU | insert + delete | approximate (exact only in 2D) |
| G-DBSCAN (Andrade et al., 2013), FDBSCAN (Prokopenko et al., 2023), cuML | GPU | none (rerun) | yes |

So incremental insertion was not new. The project therefore keeps GPU insertion as the base and adds the part no GPU method handles: **exact deletion on the GPU**, where one cluster can split into several, plus a forgetting window and a fallback rule. Union-find, the usual GPU tool for merging clusters, can only join; it cannot detect a split.

## 3. Versions

| Version | What | Role |
|---|---|---|
| A | scikit-learn DBSCAN, CPU | reference answer |
| B | full DBSCAN rerun on the GPU (`fit`) | baseline for speedups |
| C | CPU incremental DBSCAN, IncDBSCAN rules (`cpu_incremental.py`) | second correctness check |
| D | GPU incremental insertion (`insert`) | base |
| E | GPU incremental deletion (`delete`) | new feature |

All versions use the same definitions as scikit-learn: neighbors within eps (the point included), core if at least min_samples neighbors, clusters are connected components of cores, border points take a neighboring core's cluster, the rest is noise.

## 4. Algorithms

Everything is written with PyTorch tensor operations (`src/dyndbscan/gpu.py`). Distances are cosine distances on normalized vectors, computed as tiles of matrix products sized to a memory budget (`tile_bytes`, default 256 MB).

### 4.1 Insertion (D)

1. Distances from the new batch to all stored memories; update neighbor counts of both sides.
2. Find promoted cores (old points that reach min_samples) and new cores; give each a fresh label.
3. For each new or promoted core, collect edges to neighboring cores with a different label; assign neighboring non-core points as border points.
4. Merge labels with a parallel union-find: each round hooks every root onto the smallest connected root with `scatter_reduce(amin)`, then compresses paths by pointer jumping.

### 4.2 Deletion (E), the new part

When a batch R_t is forgotten:

1. Distances from R_t to the stored memories; subtract the counts.
2. Lost cores L_t: cores that were removed, or whose count dropped below min_samples.
3. Affected clusters: the clusters that contain a lost core. Only these can change.
4. Split detection, two ways:
   - **rebuild**: recompute connected components of the remaining cores of the affected clusters.
   - **seeded search** (designed in this project): seeds Z_t are the remaining cores within eps of a lost core. Every piece of a split cluster must contain a seed, because it used to reach the rest through a lost core. One search starts from every seed and all searches grow together, one matrix product per round (frontier x affected cores). A point reached by several searches in the same round is claimed with an atomic minimum (`scatter_reduce(amin)`), and searches that meet are merged with the same parallel union-find. A cluster is resolved when only one group is left (no split) or when at most one group is still growing: the finished groups become new clusters and the growing group keeps the old label, so the large side of a split is never fully traversed.
   - **auto** (default): uses two numbers known before the search, k = remaining cores of the affected clusters and T = seeds. Rebuild costs about k^2, seeded about T·k per round plus a fixed cost per round. Rule: seeded if k ≥ 8,000 and T ≤ 0.3·k, else rebuild.
5. Border repair: only non-core points within eps of a lost or relabelled core are reassigned.

### 4.3 Forgetting window and fallback

For the agent scenario the bank keeps the last W memories; each step adds the newest batch (D) and forgets the oldest (E). With `fallback_frac = f`, a batch larger than f times the bank triggers a full GPU rerun (B) instead. f = 0.3 comes from the measured break-even point (section 6.4).

## 5. Correctness

Results are compared with a full rerun on core points (exact set), noise (exact set) and grouping (adjusted Rand index on cores). Border points next to two clusters may legally go to either one, as in scikit-learn.

| Check | Coverage | Mismatches |
|---|---|---|
| 16 unit tests (`tests/test_dynamic.py`) | add, forget, splits, merges, both search modes, auto rule, fallback, compaction, GPU vs CPU incremental | 0 |
| Stress stream (`tests/stress.py 24`) | 336 random mixed steps, checked after every step | 0 |
| Benchmark | 48 settings x 5 runs, N up to 100,000 | 0 |
| Sliding window | 30 steps of forget 500 + add 500 | 0 |
| Real text and dimension sweep (`bench/run_extra.py`) | 20 Newsgroups at two radii, 64 to 768-d, 48 settings x 5 runs, two more streams | 0 |
| Demo | all five versions on the sample data, including a forced split | 0 |

ARI on core points was 1.0000 in every check. A deliberately broken border step was detected by the checker. Incremental results are compared with the full GPU rerun B at the same precision, and B was checked against scikit-learn wherever both ran (N ≤ 40,000 and the real text). B matched scikit-learn on every synthetic set; on real text one boundary post differs in float32 and none in float64 (section 6.6).

## 6. Results

Setup: one NVIDIA RTX A6000 (48 GB), PyTorch 2.15 with CUDA 13.2, float32 without TF32, synthetic agent-memory embeddings (`src/dyndbscan/data.py`: 64-dimensional unit vectors, each topic an arc on a great circle with small jitter, so topics are thin chains that can really be cut by deletions; 10% unrelated one-off notes), eps = 0.03, min_samples = 15. Each number is the median of 5 runs, timed with CUDA synchronization. Raw data: `results/bench_full.json`, `results/bench_full.log`.

### 6.1 Update time and scaling

Speedup of D (add) and E (forget, auto mode) over a full GPU rerun B:

| N | B rerun | Add 1 | Add 10 | Add 100 | Add 1,000 | Forget 1 | Forget 10 | Forget 100 | Forget 1,000 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5,000 | 5.2 ms | 4.0x | 1.8x | 1.7x | 1.7x | 1.4x | 1.1x | 1.0x | 0.9x |
| 10,000 | 10.9 ms | 3.4x | 3.4x | 3.1x | 2.7x | 3.1x | 2.3x | 1.5x | 1.3x |
| 20,000 | 35.1 ms | 12x | 10x | 9.8x | 7.2x | 9.0x | 7.3x | 1.8x | 2.0x |
| 40,000 | 133 ms | 42x | 41x | 39x | 18x | 34x | 27x | 5.7x | 2.4x |
| 100,000 | 818 ms | 241x | 222x | 184x | 52x | 196x | 168x | 36x | 2.7x |

A small update costs 3 to 5 ms at every N; the rerun grows roughly with N^2, so the gain grows with the bank. Against scikit-learn on the CPU (7.3 s at N = 40,000) a single-memory update is about 2,300x (add) and 1,900x (forget) faster.

Deletion gains shrink with batch size because the affected region grows quickly: at N = 100,000, forgetting 100 random memories touches about 15,700 points, forgetting 1,000 touches about 87,000, almost the whole bank. At N = 5,000 everything is small and fixed per-call overhead dominates, so incremental and rerun are about equal.

Where the time goes (N = 100,000, batch 100, `results/figures/fig4_step_profile.png`): insertion is spread evenly over its four steps (about 1 ms each). Deletion is dominated by the split search (about 19 of 23 ms).

Peak extra GPU memory stayed under 1.3 GB in every setting thanks to tiling.

### 6.2 Seeded search vs rebuild

Topic-size sweep at N = 40,000 (100, 20, 5 or 2 topics):

| Memories per topic | Forget 1: seeded / rebuild | Forget 10: seeded / rebuild |
|---:|---:|---:|
| 360 | 5.8 / 3.4 ms | 6.4 / 4.0 ms |
| 1,800 | 5.9 / 3.5 ms | 9.2 / 8.8 ms |
| 7,200 | **7.1** / 9.5 ms | **40.9** / 60.7 ms |
| 18,000 | **18.9** / 35.7 ms | 91.1 / 77.2 ms |

The seeded search wins when clusters are large and the seeds are few (up to 1.9x), because it stops before visiting the large side of a split. It loses when clusters are small (rebuild is cheap anyway) or when seeds are many (each round costs a matrix product plus a fixed few-millisecond overhead for synchronization and bookkeeping). Neither mode is always better, which is why `auto` exists. In the main benchmark, auto was within 15% of the faster fixed mode in 20 of 24 deletion settings; its misses were at N = 20,000 b = 100 (chose seeded, 1.44x slower than rebuild) and N = 100,000 b = 1,000 (chose rebuild, seeded would have been 1.29x faster).

### 6.3 CPU incremental (C)

The sequential CPU version is competitive only for single insertions on small banks (1.7 ms vs 2.9 ms for D at N = 20,000, b = 1), and falls behind quickly with batch size (270 ms for b = 1,000 vs 5.4 ms for D).

### 6.4 Break-even and fallback

At N = 20,000, changing a fraction of the bank in one batch:

| Share of bank | 0.05% | 0.2% | 1% | 10% | 20% | 40% | 70% |
|---|---:|---:|---:|---:|---:|---:|---:|
| Add: speedup | 11.8x | 11.6x | 8.6x | 5.3x | 3.3x | 2.2x | 1.6x |
| Forget: speedup | 8.0x | 2.6x | 2.1x | 1.8x | 1.5x | 1.06x | 0.51x |

Forgetting breaks even at about 40% of the bank. With f = 0.3 the fallback fires for the 40% and 70% cases. At 70% it brings the update from 20.2 ms to 10.8 ms; at 40%, right at break-even, it costs slightly more (19.7 ms vs 18.2 ms incremental), so a threshold between 40% and 50% would be marginally better on this data.

### 6.5 Agent memory stream

Window W = 20,000, each step forgets the oldest 500 and adds the newest 500: 21.0 ms per step on average, against 50.5 ms for one full GPU rerun (2.4x), stable over 30 steps, exact at the end, no fallback (500 is 2.5% of the bank).

### 6.6 Real text embeddings

To check that the results are not an artifact of the synthetic generator, the experiment was repeated on real text (`scripts/embed_news20.py`, `bench/run_extra.py`, raw data in `results/bench_extra.json` and `.log`). Data: the 20 Newsgroups corpus (scikit-learn, headers, footers and quotes removed, posts under 5 words dropped), 18,144 posts, embedded with `sentence-transformers/all-MiniLM-L6-v2` (384-d, unit length), in random arrival order. Bank N = 17,144, min_samples = 10, two radii:

| Setting | Clusters | Noise | Largest cluster | B rerun | sklearn (A) |
|---|---:|---:|---:|---:|---:|
| eps = 0.40 (main) | 50 | 82% | 611 | 47 ms | 2.1 s |
| eps = 0.45 (dense) | 42 | 61% | 4,100 | 45 ms | 2.1 s |

At eps = 0.40 the clusters agree well with the true newsgroups (NMI 0.76 on clustered posts, from the parameter sweep with scikit-learn).

Speedup over the full GPU rerun:

| Setting | Add 1 | Add 10 | Add 100 | Add 1,000 | Forget 1 | Forget 10 | Forget 100 | Forget 1,000 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| eps = 0.40 | 16x | 15x | 15x | 7.9x | 48x | 9.4x | 8.7x | 5.9x |
| eps = 0.45 | 15x | 15x | 14x | 7.3x | 18x | 5.6x | 4.7x | 3.9x |

Stream (window 15,000, forget the oldest 200 and add 200 per step, 10 steps): 8.7 ms vs 41.0 ms per step at eps = 0.40 (4.7x), 11.6 ms vs 39.9 ms at eps = 0.45 (3.4x); exact at the end, no fallback.

Every incremental update matched the full GPU rerun exactly. Against scikit-learn, the GPU rerun agrees on all core points; at eps = 0.45 in float32, one post lying on the eps boundary is classified noise by one side and border by the other. In float64 the GPU matches scikit-learn exactly in both settings, so the difference is rounding, not the algorithm.

Real text behaves differently from the synthetic chains: most posts are noise, so a single random deletion usually removes a noise point and needs no cluster check (48x), and even 1,000 deletions (6% of the bank) touch few cores, so forgetting stays 4 to 6x faster where the synthetic data gave only 2x. The absolute speedups are smaller than at N = 100,000 because the bank is smaller (the full rerun takes only 47 ms).

### 6.7 Embedding dimension

Real embedding models produce 384 to 1,536 dimensions. Synthetic memories at N = 40,000 were generated at 64, 128, 384 and 768 dimensions, with the per-coordinate jitter scaled by sqrt(64/d) so neighborhoods have the same size:

| Dimension | B rerun | Add 1 | Add 100 | Forget 1 | Forget 100 | Forget 1,000 |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 132 ms | 41x | 39x | 34x | 6.5x | 2.4x |
| 128 | 147 ms | 46x | 43x | 43x | 6.4x | 2.4x |
| 384 | 222 ms | 70x | 57x | 59x | 9.3x | 2.3x |
| 768 | 346 ms | 99x | 73x | 89x | 10.5x | 2.3x |

The full rerun is distance-bound and grows with d; a small update is dominated by fixed per-call cost (3 to 5 ms) and barely changes. So the gain grows with the dimension, and the 64-d results of sections 6.1 to 6.5 are conservative for real embeddings. Large deletions stay near 2.3x at every dimension because their cost is in the split check, which also scales with d.

## 7. Borrowed vs mine

Borrowed: the DBSCAN definitions (Ester et al., 1996); the incremental insert and delete case analysis (Ester et al., 1998); the general GPU recipe of distances as matrix products and union-find merging (G-DBSCAN, FDBSCAN); PyTorch; scikit-learn as the reference.

Designed and implemented in this project: the GPU deletion pipeline (count update, lost-core and affected-cluster detection, border repair); the seeded parallel split search with early stopping; the auto rule; the GPU insertion with tiled distances and parallel union-find; the forgetting window and fallback with its measured threshold; the CPU reference C; the exactness checker, tests, stress test and all measurements.

## 8. Limits and next steps

1. Real text embeddings were tested (section 6.6), but not memories from a running agent, whose arrival order is correlated in time rather than random.
2. Large deletions stay only 2 to 3x faster than a rerun, because they touch most clusters.
3. The auto thresholds (8,000 cores, 0.3) were tuned on this data and may need retuning elsewhere.
4. Each search round has a fixed cost from Python and kernel launches; a custom CUDA kernel or CUDA graphs could cut it, which would make the seeded search win more often.
5. One GPU only; multi-GPU partitioning was not explored.
6. The exact worst case of dynamic DBSCAN is hard (Gan & Tao 2017); the method is exact, but its cost depends on how much a batch affects.

## 9. How to run

See `README.md` (section "How to run") and the appendix slide. Short version:

```bash
pip install -r requirements.txt
python scripts/demo.py                       # all versions on data/sample/memories.csv
PYTHONPATH=src python -m pytest tests -q     # correctness
PYTHONPATH=src python bench/run_bench.py --quick --out results/bench_quick.json
```
