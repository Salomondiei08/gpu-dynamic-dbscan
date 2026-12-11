# 3D explainer: Memories That Forget

`explainer3d.html` is one file: double-click it, or open it in Chrome. It explains the project in 5 scenes
(17 steps, about 2 minutes on autoplay) on a glowing 3D sphere of memories.

1. Memory bank: memories are points on a sphere, neighbours (ε, MinPts), linked cores make topics.
2. Adding: new memories fly in, 1. distances (one matrix product), 2. counts, 3. merge (Paris trip joins Travel).
3. Forgetting: 2 memories dissolve, lost cores (deleted + demoted), the other topics are skipped.
4. Split search: seeds at the edge of the hole, all searches grow at once, the cluster splits, early stop.
5. Speed: memories touched (full rerun vs update), real RTX A6000 numbers, closing.

## Controls

`→` next, `←` back, `Space` play/pause, `1`–`5` jump to a scene, `F` fullscreen, `H` hide the bar.
Drag the sphere with the mouse to turn it. The bar at the bottom hides by itself.
URL options: `?step=12&t=2000` opens at a step and time (ms), `?nobar` hides the bar, `?play` starts playing.

## It is real

`engine.js` runs DBSCAN with cosine distance on 525 points on a 3D sphere, then the batched insert and
the seeded parallel split search with the same rules as `src/dyndbscan/gpu.py`. Every colour, count and
search round on screen comes from it.

`node check.js` prints the story and fails if it breaks:
insert 14 memories, 7 clusters become 6 (26 stored memories affected, 12 new cores, 1 promoted);
forget 2 memories, 4 lost cores (2 deleted, 2 demoted), 4 seeds, 4 rounds, 109 of 230 cores visited,
the cluster splits, 7 clusters again. Each state equals a full rerun.
`check_sklearn.py` compares all three states with scikit-learn DBSCAN (metric cosine): all match
(run on server8, where scikit-learn is installed).

The benchmark numbers in scene 5 come from `results/bench_full.json` (N = 100,000, 64-D, RTX A6000).
The forget rows say which method the auto rule picked in that run: forgetting 1 memory and 1,000 memories
used the rebuild of the affected clusters (the clusters were too small, or the seeds too many, for the
seed search), and forgetting 100 used the parallel seed search (4 rounds, 36x).

## Files

`index.html` (the page, loads `engine.js`), `engine.js`, `build.py` (makes `explainer3d.html` with the
engine inlined, and `explainer3d_embed.html` that fits the width of a chat or page), `check.js`,
`check_sklearn.py`. `test/` holds copies that open at a fixed step, used for screenshots.
Fonts come from Google Fonts; offline it falls back to Segoe UI and still works.

## Record it

Chrome fullscreen (`F`), then `Win + Alt + R` to start and stop recording, and step with `→` while you
talk or press `Space`. The clip lands in `Videos\Captures`.
