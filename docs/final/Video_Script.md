# Video script

Speaker notes from Final_Presentation.pptx, one section per slide. Read them while the slide is on screen; times are rough targets.
Estimated length: about 16 minutes.


## Slide 1: Title

About 20 seconds. Hello, I am Salomon Diei from DICE Lab. This is my final presentation for the parallel data mining project: GPU fully dynamic DBSCAN for AI agent memory. In the proposal the clusters were only updated when memories were added. The final version also handles memories being forgotten, on the GPU.

## Slide 2: Outline

About 15 seconds. Five parts: the background, how I answered the mid-term feedback, the algorithm and its parallelization, the results, and the conclusion. An appendix at the end explains how to run the program.

## Slide 3: AI Agent

About 35 seconds. Start at the goal. The task agent, a language model, acts in the environment and receives observations. Before acting, it retrieves the top-K entries from its memory bank that are most similar to the goal. After each episode a new entry is added, so the memory bank is the only part of the system that keeps growing. That growing memory is the data we analyze in this project.

## Slide 4: The Problem

About 45 seconds. To keep memory organized, we cluster related experiences. But memory keeps growing. Grey dots are existing memories, red triangles a new batch; the plot is a 2D illustration. Re-clustering from scratch after each batch means a store of one million memories is processed again for only one thousand new ones. Our research question is whether we can update the clusters incrementally on the GPU, faster, while getting exactly the same clusters as a full rerun. In the final version the question also covers forgetting: memories that are removed from the bank.

## Slide 5: DBSCAN

About 45 seconds. DBSCAN groups memories by density, so we do not need to know the number of topics, and isolated memories stay unclustered. The first formula is the neighborhood of x: all memories within distance epsilon. The second says x is a core point if it has at least MinPts neighbors, counting itself. Clusters are connected core points plus the border points next to them. The distance is cosine distance, which compares the direction of two embeddings.

## Slide 6: Existing Work

About 45 seconds. Incremental DBSCAN is old. Ester and colleagues gave exact insertion and deletion in 1998, but as a sequential algorithm on a disk index. Gan and Tao showed in 2017 that exact dynamic DBSCAN has no efficient worst-case guarantee in three or more dimensions, so newer dynamic methods are approximate. On the GPU, G-DBSCAN, FDBSCAN and cuML all cluster a fixed dataset: any change means running again from scratch. To my knowledge, no published GPU method handles deletions exactly. That is the gap I work on.

## Slide 7: Mid-term Feedback

About 50 seconds. After the mid-term presentation, the professor wrote: if the same research or implementation already exists, do not just reproduce it, add a feature. That was right. Incremental insertion and deletion exist on the CPU, and GPU DBSCAN exists. So I kept insertion as the base, and added the part that no GPU method has: deletion, where a cluster can split, plus a forgetting rule. The rest of the talk shows this part.

## Slide 8: The Gap

About 35 seconds. This is the same agent picture as before. The missing arrow is forgetting: agents remove old or useless memories, and the bank must stay clustered. Insertion only joins clusters, so union-find is enough. Deletion can cut a cluster in two, and union-find cannot split. This is the part I designed for the GPU.

## Slide 9: Incremental DBSCAN

About 45 seconds. Plain DBSCAN recomputes everything. Incremental DBSCAN uses one fact: a new memory can only change memories within epsilon of it. That set is the affected set A_t in the formula. Only those memories are re-checked, and everything else keeps its label. In the illustration, 5 of 123 existing memories are affected. The update then has three steps: compute distances to the new batch, recount neighbors to update core points, and merge clusters that new core points connect. These three steps are what we parallelize next. On the GPU, distances are tiles of one matrix product and each thread updates its own neighbor count; only the merge step needs coordination, through a shared union-find with atomic operations.

## Slide 10: Example: a Split

About 30 seconds. Here is why deletion is harder. On the left, one cluster: two groups joined by a thin bridge. The agent forgets three memories in the middle of the bridge, the red crosses. Now the two groups no longer touch: one cluster became two. An update must detect this exactly, and without reclustering everything.

## Slide 11: Deletion

About 50 seconds. When a batch R_t is forgotten, I first subtract it from the neighbor counts. A core point that was removed, or that now has fewer than MinPts neighbors, is a lost core: the set L_t. Only clusters that contain a lost core can change. Inside them, the seeds Z_t are the remaining cores next to a lost core. Every piece of a split cluster must contain a seed, because it used to connect to the rest through a lost core. So it is enough to check which seeds can still reach each other.

## Slide 12: Parallel Split Search

About 60 seconds. This is the core of my contribution. One search starts from every seed, and all searches grow at the same time: each round is one matrix product between the frontier and the cores of the affected clusters. When two searches meet, their seeds are merged with the same parallel union-find as insertion. A cluster is resolved as soon as one group is left, which means no split, or when at most one group is still growing. Then every finished group is a separate piece and gets a new label, and the growing group keeps the old label. So the large side of a split is never fully visited. In this example the search stops after three rounds.

## Slide 13: GPU Deletion

About 45 seconds. The same four steps, mapped to the GPU like insertion. Distances and counting are fully parallel, one row of a matrix product per forgotten memory and one thread per stored memory. The split search needs coordination: searches can reach the same point in the same round, so the claim uses an atomic minimum, and meeting searches are merged with union-find. Border repair only touches points next to a lost or relabelled core.

## Slide 14: Five Versions

About 35 seconds. The proposal had four versions; the final project has five. A, scikit-learn on the CPU, is the reference answer. B is the full rerun on the GPU. C is my CPU implementation of the 1998 incremental rules, used as a second correctness check. D is GPU insertion and E is GPU deletion. The main speed comparison is E and D against B, because all three run on the same GPU.

## Slide 15: Borrowed vs Mine

About 45 seconds. To be clear about what is mine. Borrowed: the DBSCAN definition, the incremental update rules from 1998, the general GPU idea of distances as matrix products and union-find for merging, and the libraries PyTorch and scikit-learn. Mine: the deletion algorithm on the GPU, with the seeded parallel split search, and the auto rule that picks between that search and a plain rebuild; the GPU implementation of insertion; the forgetting window and fallback rule; and the tests that compare every update with a full rerun. The speedups in the results are measured for my parts, E and D, against a full GPU rerun.

## Slide 16: Correctness

About 40 seconds. First, are the clusters right? Every incremental update was compared with a full DBSCAN rerun: core points, noise points and the grouping. Sixteen unit tests, a random stress stream of 336 mixed steps, every benchmark setting five times, the sliding window and the demo. There were zero mismatches, and the adjusted Rand index on core points was exactly one everywhere. I also broke one step on purpose, and the checker caught it, so the check itself works.

## Slide 17: Scaling

About 50 seconds. The main metric is the time to add or forget one batch, compared with a full GPU rerun on the same GPU. Here the bank grows from 5,000 to 100,000 memories. A full rerun grows roughly with N squared, while an incremental update only looks at the neighbors of the batch, so the gap widens. At 100,000 memories, adding one memory is 241 times faster and forgetting one is 196 times faster than a full GPU rerun. Large deletions, a thousand at once, stay only two to three times faster, because they affect most of the clusters.

## Slide 18: Split Search vs Rebuild

About 60 seconds. Now my split search. When a cluster may have split, there are two ways to find out. Rebuild relabels the whole affected cluster. The seeded search grows only from the seeds and stops early. I measured both. The seeded search wins when topics are large and only a few memories are forgotten: up to 1.9 times faster. When topics are small, or when many seeds exist, rebuild is cheaper, because every search round has a fixed GPU cost. So neither is always best. The auto rule picks one per batch from two numbers: the affected cores and the seeds. It was within 15 percent of the faster mode in 20 of 24 settings.

## Slide 19: Break-even and Fallback

About 40 seconds. Incremental updates only pay off while the batch is small compared with the bank. Adding stays faster even at 70 percent of the bank. Forgetting reaches break-even at about 40 percent, and at 70 percent it is half as fast as starting over. That is why the fallback exists: above 30 percent the program reruns from scratch, which brought the 70 percent case from 20 milliseconds down to 11.

## Slide 20: Agent Memory Stream

About 35 seconds. Finally the agent scenario: a window of 20,000 memories. Each step forgets the oldest 500 and adds the newest 500. A full GPU rerun per step costs about 50 milliseconds. The incremental update costs about 21 milliseconds, 2.4 times faster, steady over 30 steps, and the final clusters are exact. The fallback never fired, because 500 is only 2.5 percent of the bank.

## Slide 21: Real Text Embeddings

About 50 seconds. All results so far used synthetic memories, so I repeated the experiment on real text: 18,144 posts from the 20 Newsgroups corpus, embedded with the sentence model MiniLM into 384 dimensions, in random arrival order. With epsilon 0.40, DBSCAN finds 50 topic clusters. Adding is about 15 times faster than a full GPU rerun. Forgetting one memory is 48 times faster, because a random post is usually noise and nothing has to be rechecked. Forgetting 10 to 1,000 posts is 6 to 9 times faster. With a larger epsilon the clusters are bigger, and forgetting gains drop to 4 to 6 times. Every update was still exact, and the stream of forget 200, add 200 ran 4.7 times faster.

## Slide 22: Embedding Dimension

About 30 seconds. Real embedding models produce 384 to 768 dimensions, more than my main experiments. I repeated them at 64, 128, 384 and 768 dimensions with 40,000 memories. A full rerun gets slower with the dimension, from 132 to 346 milliseconds, while a small update stays at 3 to 5 milliseconds. So the speedup grows: at 768 dimensions, adding one memory is 99 times and forgetting one 89 times faster.

## Slide 23: Conclusion

About 60 seconds. To answer the question from the proposal: yes. GPU incremental DBSCAN updates the clusters faster than a full rerun and gives exactly the same clusters, also when memories are forgotten. Following the mid-term feedback, I did not stop at reproducing incremental insertion: I added exact deletion on the GPU, with a split search, an auto rule and a fallback. It also held on real sentence embeddings. The limits: one GPU, deletion gains shrink for large batches, and the auto rule thresholds were tuned on synthetic data. Next steps would be memories from a running agent and a custom CUDA kernel to cut the fixed cost per search round. Thank you.

## Slide 24: Appendix: How to Run

Appendix. These are the commands to install, test and benchmark the program. They are also in the README of the source code.
