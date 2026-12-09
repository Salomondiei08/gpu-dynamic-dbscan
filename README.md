# GPU fully dynamic DBSCAN for AI agent memory

Course project, High Performance Data Mining, KOREATECH. Author: Salomon Diei.

An AI agent keeps its memories as embedding vectors and groups related memories with DBSCAN (cosine distance). Memories are added all the time and old ones are forgotten. This project keeps the DBSCAN clusters up to date on the GPU after every change, without recomputing everything, and proves after every change that the result equals a full DBSCAN rerun.

The mid-term feedback said incremental DBSCAN already exists. What this project adds is **deletion (forgetting) on the GPU**: finding out in parallel whether removing memories split a cluster in two, which union-find (the usual GPU tool for merging clusters) cannot do.

## What is in the folder

1. `src/dyndbscan/gpu.py`: the GPU code. One class, `DynamicDBSCAN`, with `fit` (full GPU rerun, version B), `insert` (version D) and `delete` (version E, our contribution, with three ways to find splits: `rebuild`, `seeded`, `auto`, and an optional fallback to a full rerun).
2. `src/dyndbscan/cpu_incremental.py`: version C, a CPU incremental DBSCAN (one point at a time, in the style of Ester et al. 1998), used as a reference.
3. `src/dyndbscan/baselines.py`: version A (scikit-learn) and the function that checks a result against a full rerun.
4. `src/dyndbscan/data.py`: the synthetic agent-memory generator.
5. `tests/test_dynamic.py`: 16 correctness tests. `tests/stress.py`: random insert/delete streams checked after every step.
6. `bench/run_bench.py`: all measurements. `bench/run_extra.py`: real text and dimension sweep. `bench/plots.py`: the figures.
7. `scripts/make_sample_data.py`, `scripts/demo.py`: sample data and a walk-through of every version. `scripts/embed_news20.py`: real text embeddings.
8. `data/sample/memories.csv`: the sample data (2,000 memories, 64 dimensions).
9. `results/`: benchmark output (`bench_full.json`, `bench_full.log`), figures, and the demo output.
10. `docs/`: the technical report and the slides.

## How to run

You need Python 3.10 or newer. A CUDA GPU is optional: everything also runs on the CPU, only slower.

**1. Install**

```bash
python -m venv .venv
# Linux / macOS
source .venv/bin/activate
# Windows (PowerShell)
.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

`pip install torch` installs the CUDA build on Linux. On Windows, pick the CUDA build from https://pytorch.org/get-started/locally/ if you want the GPU.

**2. Check that the GPU is visible (optional)**

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"
```

**3. Run the demo on the sample data** (about 10 seconds)

```bash
python scripts/demo.py               # GPU if available
python scripts/demo.py --device cpu  # no GPU needed
```

It runs versions A, B, D, E and C on `data/sample/memories.csv`, including a deletion that cuts a topic in two, and checks every result against scikit-learn. The last line must be `All versions agree with a full DBSCAN rerun.`

**4. Run the tests**

```bash
# Linux / macOS
PYTHONPATH=src python -m pytest tests -q
PYTHONPATH=src python tests/stress.py 24
# Windows (PowerShell)
$env:PYTHONPATH="src"; python -m pytest tests -q
$env:PYTHONPATH="src"; python tests/stress.py 24
```

**5. Reproduce the measurements**

```bash
PYTHONPATH=src python bench/run_bench.py --quick --out results/bench_quick.json   # a few minutes
PYTHONPATH=src python bench/run_bench.py --out results/bench_full.json            # about an hour on an RTX A6000
python bench/plots.py results/bench_full.json results/figures
```

On a shared server, choose an idle GPU first, for example `CUDA_VISIBLE_DEVICES=0`.

Real-text and dimension experiments (needs `pip install "sentence-transformers>=3,<6"` and internet once, to download the corpus and the model):

```bash
python scripts/embed_news20.py                                          # writes data/real/news20_minilm.npz
PYTHONPATH=src python bench/run_extra.py --out results/bench_extra.json   # about 10 minutes on an RTX A6000
```

**6. Use it in your own code**

```python
import numpy as np
from dyndbscan import DynamicDBSCAN

model = DynamicDBSCAN(eps=0.03, min_samples=15, dim=64, device="cuda")
ids = model.fit(first_memories)            # full clustering once
new_ids = model.insert(new_memories)       # learn
model.delete(ids[:100])                    # forget by id
ext_ids, labels, is_core = model.snapshot()
print(model.last)                          # time, steps, mode, fallback for the last update
```

Options: `delete_mode="auto" | "seeded" | "rebuild"`, `fallback_frac=0.3` (do a full rerun when one batch is larger than 30% of memory), `dtype=torch.float64` for exact comparisons.

## Results

Measured on one NVIDIA RTX A6000 (PyTorch 2.15, CUDA 13.2), 64-dimensional cosine embeddings, eps = 0.03, min_samples = 15, median of 5 runs. Raw numbers: `results/bench_full.json` and `results/bench_full.log`. Full analysis: `docs/Technical_Report.md`.

**Correctness.** Every incremental update was compared with a full DBSCAN rerun (same core points, same noise, same grouping): 16 unit tests, a 336-step random stress stream, 48 benchmark settings x 5 runs, the sliding window and the demo. 0 mismatches; ARI on core points = 1.0000 everywhere.

**Speedup over a full GPU rerun (B), same GPU**

| Memories N | Full GPU rerun | Add 1 | Add 100 | Forget 1 | Forget 100 | Forget 1,000 |
|---:|---:|---:|---:|---:|---:|---:|
| 5,000 | 5.2 ms | 4.0x | 1.7x | 1.4x | 1.0x | 0.9x |
| 20,000 | 35 ms | 12x | 9.8x | 9.0x | 1.8x | 2.0x |
| 40,000 | 133 ms | 42x | 39x | 34x | 5.7x | 2.4x |
| 100,000 | 822 ms | 241x | 184x | 196x | 36x | 2.7x |

Against scikit-learn on the CPU (A) at N = 40,000 (7.3 s per full run), adding one memory is about 2,300x faster and forgetting one about 1,900x faster.

**Split search.** The seeded split search beats rebuilding the affected clusters when topics are large and few memories are forgotten (up to 1.9x at 18,000 memories per topic), and loses when topics are small or seeds are many. The `auto` mode was within 15% of the faster mode in 20 of 24 settings.

**Break-even.** At N = 20,000, adding stays faster than a rerun up to 70% of the bank in one batch; forgetting breaks even at about 40%. With `fallback_frac=0.3`, forgetting 70% of the bank drops from 20.2 ms to 10.8 ms.

**Agent stream.** Window of 20,000 memories, forget the oldest 500 and add the newest 500 per step: 21.0 ms per step against 50.5 ms for a full GPU rerun (2.4x), exact after 30 steps, 0 fallbacks.

**Real text.** 20 Newsgroups (18,144 posts) embedded with all-MiniLM-L6-v2 (384-d): every update exact; adding about 15x faster than a full GPU rerun, forgetting 6 to 48x (eps = 0.40) or 4 to 18x (eps = 0.45, bigger clusters); stream of forget 200 + add 200 per step 4.7x faster. Raw numbers: `results/bench_extra.json`.

**Dimension.** At N = 40,000, the speedup for single updates grows from 41x (64-d) to 99x (768-d), because the full rerun gets slower with the dimension while a small update does not.

Figures: `results/figures/fig1..fig7` (analysis) and `docs/final/img/res_*.png` (slides).

## Borrowed vs mine

Borrowed:
1. DBSCAN (Ester et al., KDD 1996) and its incremental update rules, including deletion on the CPU (Ester et al., VLDB 1998).
2. The general GPU recipe from G-DBSCAN (Andrade et al., 2013): neighbor information on the GPU plus a parallel graph search.
3. PyTorch, scikit-learn, SciPy.

Mine:
1. The GPU deletion algorithm: neighbor-count update, demoted-core detection, affected-cluster detection, and the parallel split detection (rebuild and seeded multi-source search), plus the `auto` rule that picks between them from measured costs.
2. The GPU incremental insertion with a parallel union-find merge, and the tiled distance computation.
3. The batch-size fallback with a measured crossover point.
4. The exactness test suite and stress test, and all measurements.
