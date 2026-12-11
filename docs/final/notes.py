"""Speaker notes, short and spoken, in full sentences. Key = slide number in the final deck."""

NOTES = {
1: "Hello everyone, I am Salomon Diei from DICE Lab. Today I am going to present my final project, which is about "
   "GPU fully dynamic DBSCAN for AI agent memory. Fully dynamic means that memories can be added and also forgotten, "
   "and the clusters have to stay correct after every change.",

2: "The presentation is going to be in six parts. First I will explain the background, then the problem and what "
   "already exists. After that, I will show how I update the clusters and how this runs in parallel on the GPU. "
   "Then I will show the experiments, and I will finish with the conclusion.",

3: "So, my research focus is AI agent memory. An AI agent is a system, usually based on an LLM, that receives a goal "
   "and has to do actions to reach it. To do these actions well, the agent uses a memory bank that contains its past "
   "experiences. Every time it needs to act, it looks in this memory for the most similar experiences and uses them. "
   "Each memory is stored as a vector of numbers, called an embedding, and two memories with a similar meaning have "
   "similar vectors.",

4: "When the memory grows, we want to organize it into topics, and for this I use DBSCAN. In DBSCAN, two memories "
   "are neighbours when their distance is smaller than epsilon. If a memory has at least MinPts neighbours, we call "
   "it a core memory. Core memories that are neighbours end up in the same cluster. A memory that is next to a core "
   "joins its cluster, and a memory that is alone is noise. DBSCAN fits memory well, because we do not need to know "
   "the number of topics in advance.",

5: "The memory of an agent is not fixed, because two things happen all the time. First, the agent adds a new memory "
   "after every task. Second, the agent also forgets memories, because the memory has a limited size, and because "
   "some memories become old or wrong. After every one of these changes, the clusters have to be correct again.",

6: "Now let's move to the second part, which is the problem and what already exists.",

7: "The usual way to keep the clusters correct is to run DBSCAN again on the whole memory after every change. For "
   "example, if we have one million memories and one thousand new ones arrive, we process all of them again, even "
   "though almost nothing changed. So my research question is whether the GPU can update the clusters faster than "
   "this, and still give exactly the same result.",

8: "DBSCAN was proposed in 1996. In 1998, the same authors showed how to add and delete points exactly without "
   "starting over, but their method runs on the CPU and handles one point at a time. Newer dynamic methods are "
   "faster, but they are only approximate. There are also fast DBSCAN programs on the GPU, but they always start "
   "from scratch. As far as I know, no GPU method can forget memories exactly, and this is the gap I worked on.",

9: "After the mid-term presentation, the professor told me not to just reproduce existing work, but to add a new "
   "feature. So I added exact forgetting on the GPU. Forgetting is the hard part, because it can split a cluster "
   "in two, so I designed a parallel search to detect these splits.",

10: "In the third part, I will explain the update rules, first for adding and then for forgetting.",

11: "Let's start with adding. The important idea is that a new memory can only change the memories that are close to "
    "it. In this example, eight new memories arrive, and only seven of the stored memories are close enough to be "
    "affected. So first we compute the distances, then we update the neighbour counts, and finally we merge the "
    "clusters that are now connected. Here, the blue and the orange clusters become one. Adding can merge clusters, "
    "but it can never split them.",

12: "Forgetting is harder. In this picture we have one cluster, made of two groups joined by a thin line of memories. "
    "When we forget the three memories in the middle, the two groups are no longer connected, so the cluster splits "
    "in two. Merging is easy to do in parallel, but a split is much harder to detect.",

13: "So where can a cluster split? A cluster can only split if it lost a core memory, so we can skip all the other "
    "clusters. Then we look at the cores that are right next to the lost ones. I call them seeds. If the cluster "
    "split, every piece contains at least one seed, so we only need to check whether the seeds are still connected.",

14: "Now let's move to the fourth part, which is how all of this runs in parallel on the GPU.",

15: "On the GPU, all the distances between the new memories and the stored memories are computed as one big matrix "
    "multiplication, so thousands of threads work at the same time. Then each memory updates its own neighbour count, "
    "also in parallel. The only step that needs coordination is the merging, and for that I use a parallel "
    "union-find.",

16: "This slide shows my main contribution, the parallel seed search. We start one search from each seed, and all the "
    "searches grow at the same time, round by round. When two searches meet, we know they are in the same piece, so "
    "we merge them. When only one search is still growing, we can stop, and each finished search becomes a new "
    "cluster. In this example, the right part of the cluster is never visited, and this is where we save time.",

17: "Now let's move to the fifth part, which is the experiments.",

18: "In the experiments, I compare my update with a full DBSCAN run on the same GPU, which is the baseline. I also use "
    "scikit-learn as the reference, to check that my results are exactly right. The speedup is the time of the full "
    "run divided by the time of my update. I tested on synthetic memories, up to one hundred thousand, and on real "
    "text.",

19: "First, I checked that the results are correct. After every update, I compared my clusters with scikit-learn, and "
    "they had the same cores, the same noise, and the same groups. I did this in sixteen tests and in a long stream "
    "of adding and forgetting steps, and there was not a single mismatch. I also added a bug on purpose, and the "
    "check caught it, so the check really works.",

20: "Now the speed. When we change one memory at a time, the full run gets slower as the memory grows, but my update "
    "stays around three to four milliseconds. With one hundred thousand memories, adding is 241 times faster, and "
    "forgetting is 196 times faster.",

21: "When many memories change at once, adding stays fast, and it is still 52 times faster for a thousand memories. "
    "Forgetting gains less, 36 times for a hundred memories and only 2.7 times for a thousand, because forgetting "
    "that many memories affects most of the clusters.",

22: "This is the agent scenario. The agent keeps twenty thousand memories, and at every step it forgets the 500 oldest "
    "and adds 500 new ones. In this case, my update is 2.4 times faster than a full run, and the clusters are always "
    "correct.",

23: "I also tested on real text, with about eighteen thousand forum posts. Every update was still correct. Adding was "
    "8 to 16 times faster, and forgetting was 6 to 48 times faster.",

24: "Now let's move to the last part, which is what I did myself and the conclusion.",

25: "I borrowed DBSCAN itself, the 1998 update rules, and the general GPU ideas of matrix multiplication and union-find. "
    "What is mine is exact forgetting on the GPU with the parallel seed search, the GPU code, and the tests that check "
    "every update.",

26: "To conclude, the GPU can update the clusters after adding and forgetting much faster than starting over, and with "
    "exactly the same result. The main limit is that forgetting many memories at once gains less, and on a small "
    "memory, the old CPU method can be faster. Thank you for your attention.",

27: "This appendix shows how to run the code.",
}
