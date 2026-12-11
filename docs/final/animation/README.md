# Animated explainer

`index.html` explains the project in 6 scenes (about 90 seconds):

1. The memory bank: memories as points on a sphere, topics as clusters (3D, rotating).
2. Adding memories: only memories within ε of a new one are re-checked.
3. Merging: adding can only join clusters (union-find).
4. Forgetting: deleting a bridge can cut a cluster; lost cores.
5. Parallel split search: seeds, all searches at once, early stop.
6. Why it is faster: memories touched, then the real A6000 numbers.

Every frame is a real result. `dbscan.js` applies the same rules as `src/dyndbscan/gpu.py`
(insert and the seeded delete) to small 2D toy data. `node check.js` checks the story and
writes `check_data.json`; all four states (before/after insert, before/after delete) were
compared with scikit-learn DBSCAN and match. Scene 6 numbers come from `results/bench_full.json`.

## Use

Open `index.html` in Chrome (double-click). No server or internet needed.

1. Press `F` for fullscreen.
2. `→` next step, `←` back, `1`–`6` jump to a scene.
3. `Space` plays everything automatically (animation plus reading time per step).
4. The small control bar (top right) hides by itself after 2.5 s without mouse movement; `H` toggles it.

## Record it

1. Fullscreen in Chrome, then `Win + Alt + R` (Xbox Game Bar) to start and stop recording.
   Step with `→` while you talk, or press `Space` and let it run.
2. The clip lands in `Videos\Captures`. In PowerPoint: Insert → Video → This Device, on the
   "Parallel Split Search" slide or as its own slide after "The Gap".

Screenshots of every step are in `shots/` (made with headless Chrome).
