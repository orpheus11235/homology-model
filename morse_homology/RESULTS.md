# Experiment log: Morse homology

Sections 1 to 3 (the original project) are in [../before_morse/RESULTS.md](../before_morse/RESULTS.md); the numbering
continues from there. All runs were on a laptop CPU (12 cores, torch 2.16), December 2026. Run every command from this folder.

New to machine learning? Start with the [crash course](../docs/CRASH_COURSE.md), or the short version in [five pictures](../docs/FIVE_PICTURES.md#machine-learning-in-five-pictures).

## 4. A homology network built from copies of a graph module (`morse_experiment.py`)

**Idea.** Sweep a surface by height. Run a graph module G on each vertex's lower link to find minima, saddles and maxima; follow steepest paths (fixed, not learned); run G on the minima-saddle graph for b_0 and the maxima-saddle graph for b_2; get b_1 from the Euler characteristic. Predictions and related work: [HYPOTHESES.md](HYPOTHESES.md).

![The four kinds of vertex](figures/critical_points.svg)

![The assembled network](figures/assembled_network.svg)

*How H_0 comes out of a graph.* Every piece of the surface has a lowest point, so H_0 is at most the number of minima. Two minima belong to the
same piece when a saddle joins them. H_2 is the same picture upside down, with maxima, except that a piece with boundary has no H_2; the
network handles this by coning all boundary off at the top and subtracting one.

![Minima as vertices and saddles as edges give a graph with the same number of components](figures/minima_graph.svg)

**Why not level sets?** The original plan used the rank of H_1 of each level set (its number of circles). With exact algebra, 260 of 614 circle-count patterns matched more than one set of Betti numbers; adding the number of critical points of each index left 132 of 2,265 ambiguous. A torus and two spheres can both give 1, 2, 1. The critical-point version was right on all 4,000 random surfaces (`experiments/level_set_check.py`).

![A torus and two spheres both give 1, 2, 1 circles](figures/level_sets.svg)

**G** (2 layers, width 32, 23k parameters) was trained on random graphs with at most 10 nodes, never on surfaces. Both ranks right: 99.6% on held-out graphs, 99.5% on count-matched pairs.

**Surfaces.** 1-3 pieces (sphere, torus, RP^2), each punctured with probability 0.4, 14-24 vertices. 30,000 for training, 3,000 count-matched for testing. A counts lookup scores 46.1%. (A first version of the data had narrower piece sizes, and the lookup scored 98.2%; it was discarded.)

**Results** (all three Betti numbers right, count-matched test set):

| network | trained on surfaces | probabilities passed on | detector rounded to yes/no |
|---|---|---|---|
| assembled: 3 copies of G | no | 99.97% | 100% |
| fine-tuned, 500 steps | yes | 99.9% | 99.9% |
| regrow: detector reset, 2000 steps | yes | 46.5% | 0% |
| scratch seed 0, 2000 steps | yes | 46.2% | 0% |
| scratch seed 1, 2000 steps | yes | 17.7% | 0% |

*In the table:* "regrow" keeps the two graph-counting copies of G and relearns only the part that finds critical points; "scratch" starts everything from random
numbers. Longer runs of both are further down and in this chart:

![Assembled network 99.97 percent, the others 50 to 63 percent](figures/assembled_vs_scratch.svg)

- **Interface bug worth remembering.** The first assembly scored 37% although every copy was accurate alone. The maxima were packed into G's last input slots, and G had only seen graphs filling the first ones.
- **Scratch and regrow did not find the designed roles.** Their detectors call every vertex a maximum, and the "saddle" signal is also about 0.9-1.0 everywhere. Put into an otherwise exact network, these detectors score 0%.
- **A trace of the right signal.** In scratch seed 0 and regrow, the "minimum" signal averages 0.08-0.10 on true minima against 0.01-0.02 elsewhere. The parts after it can read this: b_0 is over 99% right in both. b_2 is only about 60% right. (Section 11 shows where the 0.1 comes from: it is about 1/11, G's untrained answer for an empty graph. Training lowered the signal elsewhere rather than raising it at minima.)
- **These runs had a handicap we found later.** G could hardly change its answer for an empty graph, which is what a minimum looks like. See section 11.
- **Fine-tuning kept the roles but not the general skill.** Detector recall stays 100% and part-swapping at least 99.9%, but the copies fall from 99.6% to 43-64% on random graphs. They specialized to the graphs surfaces produce.

**Four times longer (8000 steps, `_long`).** The learning rate had decayed to zero by step 2000, so a flat loss there proved nothing. With 8000 steps:

| network | all three right | b_0 | b_1 | b_2 |
|---|---|---|---|---|
| regrow | 62.7% | 99.9% | 81.2% | 70.5% |
| scratch seed 0 | 52.5% | 100% | 78.7% | 57.7% |
| scratch seed 1 | 49.9% | 99.4% | 71.3% | 61.6% |

- More training helps, and all three now beat the counts lookup, but none is close to the assembled network. The learning rate again decays to zero at the end, so still longer runs might gain more.
- The detectors look the same as before: almost every vertex is called a maximum, and every detector scores 0% in an otherwise exact network.
- The minimum signal is sharper: 0.10-0.17 on true minima, at most 0.03 elsewhere. b_0 is solved this way in all three runs, with a private code rather than the designed one.
- Regrow now leads scratch by about 10 points, and its minima module still works in an exact network 84% of the time (scratch: 25-27%).

**Predictions scored** (2000-step runs; with 8000 steps prediction 1 holds, narrowly, and the others are unchanged): 1 wrong, 2 wrong, 3 and 4 not testable (scratch was not accurate), 5 held (but regrow only ties the better scratch seed), 6 held (though everything was also called a maximum), 7 held, 8 held.

**Limits.**
- Few seeds: two for scratch, one each for regrow and fine-tune.
- In this data b_2 = b_0 - (number of punctures) exactly, since no piece is punctured twice.
- Not tested on larger or subdivided surfaces.

**Environment.** `.venv` broke when the system moved to Python 3.15; this section used `.venv315`.

Reproduce: `morse_experiment.py g --d 32 --layers 2`, then `data`, then `run --mode assembled|finetune|regrow|scratch --g runs/morse_g_d32_L2_s0.pt` (`--steps 500` for finetune, `2000` for the others), then `morse_compare.py`.

## 5. Surfaces as plain graphs, distance as the Morse function (`flag_experiment.py`)

**Input.** An adjacency matrix; every K3 is filled in. The graphs are "locally cyclic" (each vertex's neighbours form one ring), so the result is always a closed surface. 1-3 pieces, each a sphere, torus or RP^2. Shrinking subdivisions gave starting graphs with 6 (sphere), 11-12 (RP^2) and 15-17 (torus) vertices; larger ones are grown by edge subdivisions and checked flips.

**Morse function.** Steps from vertex 0, ties broken by label. Vertices that vertex 0 cannot reach come last in label order: giving each piece its own root would hand over H_0.

**Results.** Same three copies of G, no training on surfaces, 2,000 count-matched graphs per row:

| graph size | counts lookup | G, 23k parameters | G, larger (width 64, 3 layers) |
|---|---|---|---|
| 14-40 vertices | 47.4% | 100% | 100% |
| 41-60 vertices | 39.6% | 99.75% | 100% |

- **It works beyond the sizes of section 4** (14-24 vertices), because the graphs G sees stay small.
- **G's 10-node limit is starting to matter.** Graphs that exceed it were left out: 1.3% at 14-40 vertices, 10.9% at 41-60.
- **Distance is a better Morse function than random labels.** At 41-60 vertices it creates about 4 minima, 9 saddles and 7 maxima on average, against 8, 14 and 8.
- **Shortcut in this data:** the surfaces are closed, so b_2 = b_0 always, and b_1 follows from b_0 and the counts. The assembled network cannot exploit this, but a network trained on this data could. Surfaces with boundary are needed before training on it.

Reproduce: `flag_experiment.py data`, then `flag_experiment.py eval`.

## 6. Can the wiring be learned? (`morse_model/wiring.py`, `wiring_experiment.py`)

**Setup.** G (width 64, 3 layers) is pretrained on random graphs and frozen. The network chooses every connection from a menu: which graph around a vertex each of three channels shows to G (lower, upper or all neighbours), which yes/no question it asks of the answer, which channels supply the nodes and connectors of the H_0 and H_2 graphs, which way to walk, whether to subtract one for a boundary, and the formula for b_1.

*In plain words.* G is finished and locked. What is left open is how the copies are plugged together, and the computer picks each connection from a short list.
It cannot use small nudges, because "lower or upper neighbours" has no in-between. So it guesses whole wirings, sees how well each one does, and makes
the choices of the good ones more likely. This is called REINFORCE.

![Choose from the menu, build, test, score, and make good choices more likely](figures/learned_wiring.svg)

**Data.** Plain graphs as in section 5, but half of the pieces are punctured once or twice. This removes the b_2 = b_0 shortcut (they agree in 31% of the test set). 6,000 training graphs, 1,500 count-matched test graphs each at 14-40 and 41-60 vertices.

**Every wiring was checked** (at least 99% right counts as correct): 4 of 900 work for H_0, 12 of 900 for H_2, 1 of 729 for H_1. The textbook H_0 wiring, saddles found from lower links, is not among them: here the vertex capping the boundary counts as a saddle and glues separate pieces together.

**Learning by trial and error** (REINFORCE; 48 sampled wirings per step, each judged on 8 graphs; 300 steps per stage; 10 seeds; settings tuned on seeds 100 and 101 only). "Staged" learns H_0 and H_2, fixes them, then learns H_1. All three Betti numbers right:

| | 14-40 vertices, mean (range) | 41-60 vertices, mean | seeds at 98% or more (14-40) | right H_1 formula |
|---|---|---|---|---|
| counts lookup | 43.5% | 34.0% | | |
| learned together | 53.9% (35-82%) | 35.7% | 0 of 10 | 4 of 10 |
| **learned in stages** | **85.1% (80-99%)** | **78.6%** | **2 of 10** | **10 of 10** |
| best wiring on the menu | 100% | 99.7% | | |

- **Order matters.** H_1 depends on H_0 and H_2, and learning it before they are right locks in a wrong formula.
- **The other failures are near misses.** Eight of ten staged seeds stop at 80-82%, always with either H_0 or H_2 wrong and the other nearly right. In all eight, H_0 and H_2 use the same graph, differing only by "minus one". No single graph can serve both unless at most one piece has a boundary. The two successful seeds are the two that use different graphs.
- **Backpropagating through the wiring did worse** in a pilot of one seed each: a straight-through Gumbel version and a soft blend both got 0% (`sweeps/wiring_pilot.jsonl`). They were not tuned.

**Limits.**
- **Learning does not beat plain search here.** Random guessing needs about 225, 75 and 729 tries to hit a correct wiring for H_0, H_2 and H_1; learning samples over 14,000 per stage. A menu too large to enumerate is needed to show an advantage.
- **The menu is a strong hint,** and G was pretrained on its own task. The from-scratch runs in section 4 had neither, and used different data, so the two are not a controlled comparison. A plain transformer on this data is the missing baseline.
- The two stages together get twice the steps of the "together" runs, which may explain part of the gap.

Reproduce: `wiring_experiment.py data`, `all-wirings`, then `learn --method staged|together --steps 300 --seeds 0 1 2 ...`.

## 7. A vaguer menu: learning against random search (`morse_model/wiring_vague.py`, `vague_experiment.py`)

**Setup.** As in section 6, with 44 decisions instead of 20 and too many combinations to try them all. A channel shows G any subset of neighbours chosen by a rule on four features (above by distance, by degree, by label; an even label, which is junk), and applies any yes/no test to G's answer. Perfect wirings exist for all three heights (`tests/test_wiring_vague.py`), except where G's 10 slots overflow.

*In plain words.* The game is the same with a much longer and less helpful list, too long to try every combination. That makes it a fair test of whether learning
beats guessing.

**Comparison.** Trial and error in stages against random search with the same number of sampled wirings, keeping the best one found. 10 fresh seeds each; exploration tuned on seeds 100 and 101. Matched test, 14-40 vertices:

| | H_0 | H_1 | H_2 | all three, mean (range) | H_0 and H_2 both at least 94% | 41-60 vertices, all three |
|---|---|---|---|---|---|---|
| counts lookup | | | | 43.5% | | 34.0% |
| random search | 63.0% | 48.4% | 77.5% | 41.0% (13-82%) | 0 of 10 | 25.3% |
| **learning** | **97.1%** | **67.7%** | **98.5%** | **67.2% (36-88%)** | **10 of 10** | **51.8%** |

- **Learning beats random search** once the menu is too large to enumerate. Section 6 could not show this.
- **H_1 is all or nothing.** Six seeds find the exact formula and reach 86-88%; the other four stay near 37%. The formula must use a neighbourhood already chosen by a channel. In three of the four failures no channel follows a single height, so the exact formula was out of reach before the H_1 stage began.
- **No seed reaches 95%.** The learned H_0 wirings settle on near misses at 95-98%, and these errors carry into H_1.
- Predictions 12, 13 and 14 in HYPOTHESES.md all held.

## 8. Plain transformers (`plain_transformer.py`; longer runs in `plain_long.py`)

*In plain words.* Now nothing is built in: no G, no Morse theory, no menu. One ordinary transformer sees the graph and is told only whether its three final
numbers are right.

![A transformer: tokens, attention, neurons, then a sum](figures/transformer.svg)

**Setup.** One token per vertex (its slot and its adjacency row), random slots every time, the same attention blocks as G. 60,000 training surfaces, 8,000 steps, same test sets as sections 6 and 7. "Taught G's task" adds training on small random graphs with G's labels, first alone and then alongside.

| | parameters | final answers only | also taught G's task |
|---|---|---|---|
| width 64, 4 layers, seeds 0 and 1 | 170k | 55.1%, 57.9% | 52.1%, 53.5% |
| width 128, 6 layers, seed 0 | 900k | 58.5% | 57.6% |
| counts lookup | | 43.5% | |

- **Teaching G's task did not help** on this test, although it was learned (96-97% on held-out small graphs).
- **On 41-60 vertices** all score 9-11%, except the taught 900k model at 20%. The lookup gets 34%.
- **They are undertrained:** training and validation accuracy are about equal and still rising at the end.
- **Known flaw:** attention to empty slots was discouraged, not blocked, and the 900k model learned to depend on them. This may have hurt the 41-60 vertex scores, where there are fewer empty slots. The longer runs block them completely.
- **Longer runs:** the 900k model continued on 300,000 new surfaces reached only 77.6% (validation) after 250,000 steps, gaining about 2 points per 100,000 steps at the end. Closed surfaces were solved (99%); with a boundary H_1 was about 67% right. It was not memorizing (78.7% on training surfaces, 76.8% on validation).
- **Two changes that did not help:** wider heads (stopped after 6,000 steps), and one token per triangle (11% after 83,000 steps, close to guessing; cause unknown).

## 9. The plain transformer solves it once boundary edges are visible (`plain_long.py --input marked`)

**Change.** Each vertex's neighbour list also says whether each edge lies in one triangle (boundary) or two. This follows from the graph, so the problem is the same. Training still uses only the final answers.

![Boundary edges lie in one triangle, inner edges in two](figures/boundary_marks.svg)

| | steps on marked input | matched test | 41-60 vertices |
|---|---|---|---|
| neighbour lists only (step 230,000) | 0 | 75.1% | 39.1% |
| that model continued | 5,000 | 98.2% | 66.6% |
| fresh copy, seed 1 | 10,000 | 98.2% | 64.3% |
| fresh copy, seed 2 | 10,000 | 97.8% | 62.3% |
| fresh copy, seed 3 | 10,000 | 98.1% | 59.9% |
| fresh copy, seed 4 | 10,000 | 98.3% | 65.2% |

![Marked edges reach 98.5 percent in 10,000 steps; neighbour lists only reach 78 percent after 250,000](figures/training_curves.svg)

(The orange run did not start from random numbers: it continued a network that had already had 8,000 steps. It still lost.)

Seeing the boundary was the bottleneck. None of these networks does well on larger surfaces; the assembled network of section 6 gets 99.7% there.

## 10. Is there modular structure inside? (`plain_inspect.py`, `plain_masks.py`, `plain_heads.py`, `plain_h1_heads.py`, `plain_replicate.py`, `plain_steer.py`, `plain_shares.py`, `plain_shares_use.py`)

Accuracies are H_0 / H_1 / H_2 on 1,000 validation surfaces **with boundary**. A part that is "off" gives its average output. The fresh copies are the fair test (copies 1 and 2 were explored, 3 and 4 were kept to check a prediction): the continued model learned most of its structure on the other input.

*In plain words.* We switch off one attention head at a time and see which of the three answers suffers.

![Switching off one head and seeing what breaks](figures/switching_off.svg)

**A shared core in every copy, and one head for H_1 in three of four.**

| switched off | copy 1 | copy 2 | copy 3 | copy 4 |
|---|---|---|---|---|
| nothing | 99.5 / 98.8 / 99.9 | 99.5 / 99.4 / 100.0 | 99.3 / 99.2 / 99.8 | 99.4 / 99.2 / 99.9 |
| the second-layer head that costs H_1 most | 98.1 / **69.8** / 98.2 | 98.1 / **80.0** / 98.9 | 97.9 / **51.8** / 99.0 | 97.2 / 94.4 / 99.7 |
| random slices of the second layer (10), lowest H_1 | 95.9 | 96.7 | 92.3 | 97.0 |
| the first-layer head that costs H_0 most | 62.5 / 40.5 / 75.4 | 52.0 / 38.3 / 33.5 | 63.6 / 60.1 / 83.0 | 70.3 / 51.7 / 82.8 |

The heads of the first two layers, in all four copies (in copies 1 and 2 no later head cost more than about 1 point; later heads were not tested in 3 and 4). A dark square means that answer got much worse without that head. Layers count from 1 here; in the text and code, "0.3" means first
layer, fourth head.

![Points lost for each Betti number when each head is switched off](figures/head_maps.svg)

- **The prediction failed.** After copies 1 and 2 we predicted, before training copies 3 and 4, that both would have such an H_1 head (75% confident). Copy 3 has the clearest one of all; copy 4 has none in that layer, and still solves the task equally well. So it is common, and not necessary.
- In copies 1 and 2 the first two layers do most of the work: no single head after them matters, and the first three layers alone give H_0 94%, H_2 98%.
- **Shared:** in every copy at least one first-layer head is needed for all three answers. In copies 1 and 2, masks learned separately for H_0, H_1 and H_2 all keep the same 5 (copy 1) or 4 (copy 2) heads of the first two layers. Switching most of these off lowers all three answers.
- **Specialized:** in copies 1 to 3 one second-layer head matters for H_1 and hardly for the others, far beyond random slices. A first-layer head looked H_1-only too, but random slices of that layer often do the same, so it does not count.
- **No head is only for H_0 or only for H_2**, in any copy.

The resulting picture, next to our design:

![Our design, no structure, and what we found](figures/three_structures.svg)

**A way of counting pieces that we did not design.** By the third layer a linear readout of a vertex explains 84-87% of the variation in 1/(size of its piece) in all four copies; untrained, about 0%. Summed over vertices this is H_0. Pushing the final states along that direction by "two pieces" raises H_0 by exactly one in 75 / 58 / 66 / 67% of cases in copies 1 to 4 (0-2% for control directions) and barely moves H_2. "One piece" does so in only 17 / 11 / 14 / 46%, so it is part of the count and not all of it.

![Each vertex carries one over the size of its piece; the sum is the number of pieces](figures/one_over_size.svg)

(A sketch: real pieces have more vertices, and the network's numbers are only approximately these.)

**The same for H_1 and H_2** (`plain_shares.py`, added 2026-12-24; closed surfaces and surfaces with boundary together, scored on surfaces not used for the fit). Each vertex can carry a *share* of each Betti number:
(Betti number of its piece)/(size of its piece). For H_2 that is 1/size if the piece is closed and 0 otherwise. Share of variation a linear readout explains, in copies 1 / 2 / 3 / 4:

| share | after layer 1 (copy 1) | after layer 3 | untrained, after layer 3 |
|---|---|---|---|
| H_0 | 77% | 87 / 86 / 87 / 88% | 7% |
| H_1 | 38% | 75 / 73 / 80 / 75% | none |
| H_2 | 81% | 88 / 87 / 85 / 90% | none |

So all three are there, H_1 somewhat less exactly and one layer later. A readout given only 1/size, the number of neighbours and whether the vertex is on the boundary explains 5% of the H_1 share and 42% of the H_2 share.

**Are they used?** (`plain_shares_use.py`, `plain_shares_degree.py`; 1,000 validation surfaces.) Each share is pushed at the end by a total of 2, the other two held fixed. How often does each answer go up, in copies 1 / 2 / 3 / 4?

| pushed | H_0 goes up | H_1 goes up | H_2 goes up |
|---|---|---|---|
| H_0 share | **78 / 62 / 65 / 85%** | 12 / 11 / 6 / 23% | 2 / 1 / 3 / 6% |
| H_1 share | 1 / 2 / 2 / 1% | **32 / 27 / 28 / 44%** | 1 / 1 / 1 / 0% |
| H_2 share | 1 / 1 / 1 / 1% | 0 / 2 / 1 / 2% | **45 / 53 / 33 / 58%** |
| best of 4 random directions of the same length, on the answer in question | 7 / 8 / 1 / 1% | 1 / 1 / 1 / 1% | 0 / 1 / 1 / 0% |

- **H_2: used, like H_0.** The push moves H_2 and nothing else. Erasing the share costs H_2 6-12 points and H_0 and H_1 at most 3.
- **H_1: the push works, but it is not a signal of its own.** The direction for "number of neighbours" raises H_1 just as often (28-56% at the same length). The two directions nearly coincide (cosine 0.75-0.83, and still 0.66-0.72 when each is fitted with the other held fixed).
  With the number of neighbours held fixed, a push of 2 raises H_1 in only 13-27%, a push of 3 in 39-53%. More neighbours means less curvature, so a smaller Euler characteristic and a larger H_1. It is natural that they share a direction, but we cannot say which of the two the network reads.
- **Erasing the H_1 share proves little.** It costs H_1 9-18 points and the others at most 1, but erasing random readable signals often costs H_1 as much or more. H_1 is the easiest answer to break.
- **The dose does not match.** For all three, a push of 1 works far less often than a push of 2, and a push of 2 rarely adds 2. So the network does not simply read off the sums.

**What did not replicate.** In the continued model, removing about 125 neurons shared by H_0 and H_2 broke both (about 53% and 62%, controls about 99% and 98%). In copies 1 and 2 the shared neurons overlap as much (55-62%, chance 20-27%), but removing them costs at most about 4 points on H_0 and 2 on H_2. The strong effect belongs to that one network.

**What this says about hypothesis 2.** Reuse: yes in the weak sense, since the three answers depend on the same early heads. Separable parts: only for H_1, one head, and only in three copies of four. The most reliable finding is the counting signal, present in all four. It is not the designed structure: no minima, saddles or copies of one module.

**Limits.** Four fresh networks of one size. The tests were chosen as we went; only the H_1 head was predicted in advance, and that prediction failed in one copy. Copy 4 may do the same job with several heads; this was not tested. H_1 is the easiest answer to break. What the H_1 head computes is not known. Heads that every answer needs may simply be reading the input, which is a weak kind of reuse.

## 11. Fixed wiring, nothing pre-trained: does forced reuse create the module? (`reuse_experiment.py`)

**Question.** Section 4 fixed the wiring but gave each of the three places its own copy of G. Here a copy may also be *literally the same* module in all
three places. In operad terms: the composition tree is fixed, and every node must carry the same unknown operation. If training on the
final answers alone produced G, pre-training would not be needed.

**Setup.** Two choices, five seeds each, 8,000 steps, same data and size of G as in section 4:

- *separate* or *shared* weights;
- *usual* or *new* start. With the usual start G calls nearly every vertex both a maximum and a saddle. With the new one it begins by answering "one component, no
  loops" about 95% of the time, so critical points start out rare. That is a small hint.

A run "finds the module" if it scores at least 95% on the matched test with the detector limited to yes/no answers, and labels at least 95%
of each kind of vertex correctly. This was fixed before the runs.

**A flaw, found after the first 20 runs.** A minimum has an *empty* lower link. G adds up its nodes, so an empty graph gives zero, and its answer can
change only through three output parameters shared with every other graph. In all 20 runs that answer had barely moved from its random start.
Pre-training hid the problem because it includes empty graphs with their answers. The repair is one learned vector used when a graph has no nodes;
it does not say what the answer should be. All 20 runs were then repeated.

**Results** (averages over 5 seeds, matched test, %):

| G | weights | start | module found | all three right | H_0 / H_1 / H_2 |
|---|---|---|---|---|---|
| original | separate | usual | 0 of 5 | 46.9 | 90.8 / 71.9 / 60.1 |
| original | separate | new | 0 of 5 | 55.1 | 62.7 / 77.3 / 100 |
| original | shared | usual | 0 of 5 | 22.4 | 63.2 / 43.4 / 58.2 |
| original | shared | new | 0 of 5 | 43.4 | 58.6 / 69.0 / 100 |
| repaired | separate | usual | 0 of 5 | 44.8 | 90.0 / 68.4 / 58.8 |
| repaired | separate | new | 0 of 5 | 58.2 (45-99.8) | 63.7 / 75.0 / 100 |
| repaired | shared | usual | 0 of 5 | 30.8 | 48.7 / 60.7 / 82.5 |
| repaired | shared | new | 0 of 5 | 46.2 | 54.0 / 66.6 / 99.9 |

For comparison, counts lookup: 46.1. Pre-trained G, same wiring: 99.97.

![Share of each kind of vertex labelled correctly, for the eight ways of training](figures/reuse_grid.svg)

- **No run of 40 found the module, and none ever labelled a minimum correctly.** The repair was not enough: the answer for an empty graph now moves, but in the shared runs with the new start it moves the wrong way (minima are called saddles about 93% of the time).
- **Those same runs get nearly everything else.** On average they label 99.9% of ordinary vertices, 93% of saddles and 80% of maxima correctly (100% in four seeds, 0% in one). Correct *only the minima* by hand, with no further training, and H_0 rises from 53-55% to 76-97% (`reuse_inspect.py --empty`, first 1,000 test surfaces). The hand correction has a cost: H_2 drops to 89-91% (30% in the seed that misses the maxima), because the rest of the network had adapted to the wrong labels. With separate weights the same correction does not help.
- **Sharing helps the part that counts pieces for H_0.** In an otherwise exact network it is right on 72% of surfaces with shared weights, and 25% with separate ones (new start, repaired G). With separate weights it never gets good examples to learn from; a shared module can learn them in its other two jobs.
- **Sharing does not give better final answers.** At either start and with either G, shared weights score lower than separate ones.
- **The start decides which answer is learned.** Usual start, separate weights: H_0 in 8 runs of 10, H_2 in none. New start: H_2 in all 20 runs, H_0 in one.
- **One run solved the task from scratch:** separate weights, new start, repaired G, seed 4: 99.8%. It does so with a quiet signal: P(minimum) is about 0.24 at true minima and at most 0.07 elsewhere, which the next part has learned to read. Limited to yes/no answers it falls to 5%. So the fixed wiring *can* be trained from scratch, rarely, and without the designed roles.

**What this says.** Neither the wiring nor forced reuse was enough *without any hint*. The nearest miss is the shared module with the new start, where
in most seeds one role of four is missing. Section 12 supplies that role and changes the picture.

**Limits.** One size of G and one training length. The new start is a hint. The repair was added after seeing the first 20 runs, and the correction at minima and the reading of the exceptional run were not planned.
Why the empty graph gets the wrong label is not known.

Reproduce: `reuse_experiment.py all`, `reuse_experiment.py all --empty` (about 50 minutes each on 8 cores), `reuse_experiment.py table`, `reuse_inspect.py [--empty]`.

## 12. One small fact, and why reuse needs a matching range (`reuse_experiment.py --fact`)

**Question.** Section 11 failed at the minima. How small a hint is enough?

**The hint.** At every training step G is also told: *the empty graph has 0 components and 0 loops*. Nothing is said about any other graph, about which vertices
are critical, or about the roles. Everything else is as in section 11: fixed wiring, random start, trained on the three Betti numbers.

![Accuracy of every run, by what it was given](figures/one_fact_runs.svg)

**Results** (matched test, 8,000 steps; "solved" is at least 99%; "roles" is at least 95% correct labels on every kind of vertex):

| weights | width of G | start | G | training surfaces | solved | average | roles |
|---|---|---|---|---|---|---|---|
| separate, *no fact* | 32 | new | repaired | usual | 1 of 5 | 58.2 | 0 of 5 |
| **separate** | 32 | new | repaired | usual | **10 of 10** | **99.96** | 5 of 10 |
| separate | 32 | usual | repaired | usual | 0 of 5 | 60.4 | 0 of 5 |
| separate | 32 | new | original | usual | 2 of 5 | 97.4 | 0 of 5 |
| shared | 32 | new | repaired | usual | 0 of 5 | 77.1 | 1 of 5 |
| shared | 56 | new | repaired | usual | 0 of 5 | 84.3 | 2 of 5 |
| shared | 32 | new | repaired | up to 6 pieces | 1 of 5 | 81.0 | 1 of 5 |
| **shared** | 56 | new | repaired | up to 6 pieces | **4 of 5** | **95.1** | 2 of 5 |

Width 56 gives the shared G about as many parameters (64,560) as three separate ones (69,264). Pre-trained G, for comparison: 99.97.

- **One fact is nearly enough to replace pre-training here.** With separate weights all ten runs solve the task, five of them on fresh seeds after the result was predicted.
- **It needs the new start as well.** With the usual start the fact fixes the minima and H_0, but not saddles, ordinary vertices or H_2.
- **The designed roles often appear, not always.** In five of those ten runs the detector labels at least 95% of every kind correctly. The others mislabel many
  saddles and still answer correctly. In at least two runs the detector gives the exact ranks of all 14 of the most common lower links, though it was never told them.
- **Larger surfaces.** Closed surfaces given as graphs, first 1,000 matched examples (`reuse_larger.py`). The ten separate runs: 99.4-99.8% at 14-40 vertices, 82-91% at 41-60. The four solved shared runs of width 56: 98.9-99.3%
  and 80-84%. Pre-trained G: 100% and 99.8%. So pre-training still carries over better.

**Why sharing failed, and what fixed it.** The three best shared runs with the usual surfaces all stop at about 96.4%. Their G never answers more than 3 components. As the
part that counts pieces it only ever needs 1 to 3; as the detector it sometimes meets a lower link with 4 or more. Surfaces with such a vertex are 6% of the test set and
321 of the 326 errors (`reuse_ceiling.py`). Separate modules do not have this conflict, because the detector is free to learn its own range.

The test: replace half of the training surfaces by ones with 1 to 6 pieces, so that both jobs need larger answers. The test set is unchanged. All five runs that then
solve the task get at least 99% of those hard surfaces right. In operad terms, one operation used at every node of a tree has to be learned on the union of what the nodes
show it. If one node shows only a small part of the domain, training there can pull the operation away from what another node needs.

- **The shared module that results is close to the designed one.** In three of the five solved runs its yes/no answers as a detector are right on 100% of test surfaces in an
  otherwise exact network, and the whole network with yes/no answers scores 65-89%.
- **It is not a general graph module.** On random graphs its number of components is right 49-76% of the time in the solved runs, against 100% for pre-trained G.

**What was not reached.** By the strict rule fixed in section 11 (95% with yes/no answers) *no run finds the module*. The best is 89%. The rule is harsh on H_1, whose Euler count needs exact ranks at every
vertex: one run labels every kind correctly but writes each maximum as "1 component, 2 loops", and scores 3%.

**What did not work.** Passing on only yes/no answers in half of the training batches (`--yesno`, 10 runs) made training unstable: the error grew, and the average accuracy was 5-10%. This says nothing about the idea with a better method.

**What this says about the hypotheses.** With the wiring given, trained pieces are not necessary: a sensible start and one fact about the smallest case let the parts form
from the final answers alone, often in the designed roles. That is support for hypothesis 2 *inside a fixed modular wiring*. It does not show that the wiring itself would appear; the
plain transformers of section 10 did not find it. And reuse is possible, but only when the jobs of the shared part cover the same range.

**Limits.** The fact, the repair and the new start are hints, chosen after seeing what failed. There is no run of separate modules on the surfaces with more pieces. The other failure of shared
runs, stopping at 64-80% with many ordinary vertices mislabelled, is not explained. One task and one wiring.

Reproduce: `experiments/small_hints.sh`, `experiments/one_fact_checks.sh`, then `reuse_experiment.py pieces-data` and `experiments/more_pieces.sh`; `reuse_experiment.py table`, `reuse_hints.py`, `reuse_larger.py`, `reuse_ceiling.py`.

## 13. Can the network find the wiring and the parts together? (`selfwire_experiment.py`)

**Question.** Sections 11 and 12 fixed the wiring; section 6 fixed the parts. What if both are blank?

**Setup.** Three blank modules (width 56), with the new start, the one fact and surfaces of up to 6 pieces. By trial and error the network chooses: which module works in each of
the three places (every distinct module costs a little), what the nodes and connectors of the H_0 and H_2 graphs are, which way to walk, whether to subtract 1 for a
boundary, and one of 27 formulas for H_1. The choices are fixed after half of the 8,000 steps. Still given: the sweep, lower links, steepest paths and the menu.

**Results** (matched test, 5 seeds each; "solved" is at least 99%):

| what is learned | solved | all three right | H_0, H_1, H_2 (average) | modules used |
|---|---|---|---|---|
| wiring only, perfect parts (pilot, 4 seeds, 600 steps) | 4 of 4 found the right wiring | | | |
| parts and which module goes where, no cost | 4 of 5 | 95.6 | 99.98, 96.8, 97.1 | one in 2 runs, two in 3 |
| **parts and which module goes where, cost 0.05** | **5 of 5** | **99.9** | 99.9, 99.9, 99.9 | one in 4 runs, two in 1 |
| **parts and wiring, cost 0.05** | **0 of 5** | **36.9** | 99.9, 37.0, 99.9 | one in 5 runs |

- **Networks can choose to reuse a module.** Given the wiring and three blank modules, 6 of 10 runs put one module in all three places, and 5 of those 6 solve the task.
  The runs that used two shared one module between the two counting jobs and kept another for finding critical points.
- **With the wiring open as well, every run fails in the same way.** All five find the right wiring for H_0, one of 36. All five then choose the *same* other wiring for H_2, and set H_1 = H_0.

**The wiring for H_2 is not wrong: it is another theorem.** Close the boundary with a cone; then H_2 is the number of pieces of the result, minus 1 if there was a boundary. The runs count those pieces
with the *minima*, walking down, as for H_0. We had designed a count with the maxima. For theirs to work, connectors must fire at saddles, through the "has a loop" signal, although the
link of a saddle has no loop. Firing at other non-minima does no harm.

![Two correct ways to H_2, and what each leaves for H_1](figures/shortcut.svg)

**Check** (`selfwire_inspect.py`, first 1,000 test surfaces). With exact parts this wiring gets 86.5% on H_2. If the exact detector is changed to report a loop at saddles too, H_2 is right on 100%, and
the Euler count is right on 0%. In the five trained networks the detector recognizes minima exactly and is blurred elsewhere, and the Euler count is right on 0-19%.

So each answer found a locally good method, and the methods do not fit together. The H_2 method needs a detector that is wrong in exactly the way that ruins H_1.
A likely reason that it stays there, not tested: the choices for H_2 are rewarded only for H_2, and once the H_1 formula drops the Euler count, nothing asks the detector for exact numbers any more.

**Attempts at a fix** (`experiments/selfwire_pilots.sh`: two spare seeds each, stopped at step 4,000 when the choices would be fixed). Rule set beforehand: go on to five fresh seeds only if a
version finds the complete right wiring. None did, so the search stopped here.

| version | right wiring | what it chose |
|---|---|---|
| every choice rewarded for all three answers | 0 of 2 | the same shortcut, H_1 = H_0 |
| the H_1 formula sees the true H_0 and H_2 while exploring | 0 of 2 | the same shortcut; H_1 = H_0 once, H_1 = H_0 - Euler count once |
| the same, and a free choice of module for the Euler count | 0 of 2 | the same shortcut; H_1 = H_0 - Euler count both times |
| all of these | 0 of 2 | the same |

With true H_0 and H_2 the network usually starts to use the Euler count, but leaves out H_2, and H_1 then ends at 50-58% on the matched test. The separate module for the Euler count was a fair chance to
undo the conflict, but all four of those runs ended with one module everywhere, so they do not show what a truly separate one would do. The price on modules may be the reason; it was not varied.
All eight runs chose the shortcut for H_2, as did the five full runs: 13 of 13.

**What this says about the hypotheses.** Reuse arose by choice, most reliably with a small price on extra modules. The designed wiring did not arise, although the same learner finds it
within 600 steps when the parts are perfect. The obstacle is learning both at once. This fits section 7, where learning everything at once also did worst.

**Does the price cause the reuse, and what does reuse cost?** (`experiments/selfwire_price_full.sh`: 20 fresh seeds per price, all 8,000 steps.)

| price per module | one module everywhere | two modules | solved | all three right (average) |
|---|---|---|---|---|
| 0 | 3 of 20 | 17 of 20 | 20 of 20 | 99.98 |
| 0.05 | 13 of 20 | 7 of 20 | 17 of 20 | 96.7 |
| 0.2 | 20 of 20 | 0 of 20 | 12 of 20 | 89.7 |

- **The price causes reuse.** 13 against 3 of 20 has p = 0.0015 (Fisher's exact test, one-sided, chosen beforehand). The five-seed runs above, 4 against 2, were too few to tell, and overstated how often
  reuse happens without a price.
- **The larger price also costs accuracy.** 8 of 20 runs fail at price 0.2 and none without a price: p = 0.0016. This test was chosen before the full runs, but after seeing the same runs halfway (9 of 20 against 0 of 20 below 99%), so it is weaker evidence than the first. The price enters only the reward for choosing modules, so it can
  act on accuracy only through those choices.
- **Without any price, similar jobs share a module.** 17 of 20 runs use one module for both counting jobs and another for finding critical points; a random choice would do so in 22%. None uses three modules.
  Over all prices, all 24 runs with two modules divide the work this way (prediction 58), and all 24 are solved. That the jobs share *because* they are similar is the natural explanation, not a tested one.
- **Every failure uses one module**: 25 of 36 such runs are solved. The 11 others end at 56-80%, with H_0 right and H_1 and H_2 wrong. When one module works, it works as well as two (99.95% against 99.98%).
- **More training did not rescue them.** The runs were first stopped at step 4,000 (`experiments/selfwire_price.sh`), when 12 were below 99%. Only 1 of the 12 recovered in the second half. A different or longer
  learning-rate schedule was not tried, and why some runs with one module get stuck is not known.

**Limits.** Five seeds per row in the first table, one learning rate. The menu contains the answer. The attempts at a fix below are pilots, two seeds each.
A first batch was thrown away because of a bug: a speed-up valid only for yes/no graphs was applied to graphs of probabilities. A test now guards against it (`tests/test_selfwire.py`).

Reproduce: `selfwire_experiment.py menu`, `experiments/selfwire.sh`, `selfwire_inspect.py`, `experiments/selfwire_pilots.sh`.

## 14. Did any of the learned modules become G? (`selfwire_as_g.py`, `reuse_as_g.py`, `selfwire_one_part.py`, `selfwire_decode.py`, `selfwire_small_net.py`, `reuse_small_net.py`, `reuse_small_net_long.py`)

**Question.** The modules of sections 12 and 13 were trained only inside the network, on the final answers. Taken out, do they count pieces and loops of a graph, as the pre-trained G does? None of this was predicted beforehand.

Share of graphs with pieces and loops both right, solved runs only. "Links": the 917 different lower links of 500 test surfaces. "Random": G's own test, 5 to 10 vertices.

| module | links | random |
|---|---|---|
| pre-trained G | 100 | 99.6 |
| section 13, one module everywhere (25) | 73 (13-100) | 42 (30-52) |
| section 13, critical points only (24) | 83 (69-100) | 45 (32-54) |
| section 13, both counting jobs (24) | 21 (6-29) | 20 (2-29) |
| section 12, critical points (10) | 76 (38-92) | 24 (14-30) |
| section 12, counting for H_0 (10) / for H_2 (10) | 22 / 26 | 13 / 14 |

- **None is a general G.** The loop answer is trained only in the first place, where a graph never has more than one loop. In the other two places it is ignored. The counting places see few and small graphs, mostly with 2 to 5 vertices.
- **One module everywhere comes closest, for pieces of small graphs.** 14 of the 25 are right on all 64 labelled graphs with 4 vertices, 12 on at least 95% of the 1,024 with 5. Four are right on all 917 links.
- **The surface score does not show it.** All 25 are right on 99.87-100% of the surfaces. The one with 13% on links gets 99.97%, the same as the pre-trained G.

**Right up to a change of basis?** Decoders fitted on two thirds of the graphs, scored on the rest (the 25 modules used everywhere; "untrained": five random modules of the same shape):

| reading | links | untrained | random | untrained |
|---|---|---|---|---|
| literal | 74 | 37 | 42 | 9 |
| best dictionary of answers | 87 | 37 | 45 | 13 |
| linear map of the log-probabilities | 99.9 | 96 | 61 | 52 |
| linear map of the inner vector | 99.7 | 97 | 68 | 55 |

On links the counts are all there, in other coordinates. But a random module gives 96%, so this shows little learning. On random graphs no linear map comes near G (98-99.5 with the same maps).

**Beyond linear.** A network with one hidden layer on the frozen inner vector (56 numbers) or on the raw graph (55 numbers), 12,000 steps, random graphs:

| input | width 16 | width 64 | width 256 |
|---|---|---|---|
| raw graph (5 seeds) | 68 | 77 | 80 |
| untrained module (5) | 68 | 77 | 78 |
| the 25 modules | 76 | 80 | 81 |
| pre-trained G | 99.6 | 99.7 | 99.8 |

Training on surfaces left something useful for general graphs, mostly for pieces, but no hidden G. At width 256 the ranges overlap.

**The same test on the parts of section 12** (`reuse_small_net.py`; the ten solved runs, width 32, 12,000 steps; predictions 69 and 70 both hold).

| input | width 16 | width 64 | width 256 |
|---|---|---|---|
| raw graph (5 seeds, from the table above) | 68 | 77 | 80 |
| untrained module of width 32 (5) | 64 | 72 | 74 |
| critical-point part (10) | 74 | 77 | 78 |
| counting part for H_0 (10) | 50 | 55 | 59 |
| counting part for H_2 (10) | 54 | 59 | 62 |

The critical-point parts give a small network a head start at the smallest width only. The counting parts do worse than an untrained module of the same shape: training on surfaces seems to have discarded information about general graphs. (Why was not tested.)

**And on the shared module of section 12** (`reuse_small_net.py --shared`; prediction 71 holds). The five solved runs (one of width 32, four of width 56, all trained with up to 6 pieces):

| input | width 16 | width 64 | width 256 |
|---|---|---|---|
| raw graph | 68 | 77 | 80 |
| untrained module of width 56 | 68 | 77 | 78 |
| trained shared module | 76 | 80 | 81 |
| pre-trained G | 99.6 | 99.7 | 99.8 |

With nothing on top, these five modules get both counts right on 33-55% of random graphs (average 44%).

**Does it only need more training to decode?** (`reuse_small_net_long.py`; width 16 only; predictions 72 and 73 hold.) Both counts right, average over five each:

| input | 12,000 steps | 48,000 | 192,000 |
|---|---|---|---|
| raw graph | 68 | 70 | 70 |
| untrained module of width 56 | 68 | 70 | 72 |
| trained shared module (solved runs) | 76 | 78 | 79 |
| pre-trained G (one) | 99.6 | 99.7 | 99.7 |

16 times the training adds 3 points. This rules out stopping too early as the main reason, for a decoder of this size. It does not rule out a form that only a larger or deeper decoder could read.

**Limits.** Section 13 used wider modules and more varied surfaces than section 12, so the difference between them is not due to sharing alone.

## 15. Is the assembled network a stable solution? (`stability_experiment.py`)

**Question** (the author's). Sections 11 to 13 ask whether training *finds* our design. Does it *keep* it? Take the working network, disturb it, and train on: does it come back?

**Setup.** Wiring fixed; three separate copies of the pre-trained G; noise added to every weight, relative to the typical size of its weight tensor; then 8,000 steps on the three Betti numbers only. Five seeds per cell.
A run is *stable* if it is right on at least 99% of the matched test and its parts have their roles back by the strict rule of section 11. By that rule no run of section 12 that started from random weights had the roles.

![Every run of the three rounds](figures/stability.svg)

| noise | right before retraining | usual training (rate 0.001) | gentler Adam (`--eps 1e-4`) | slow training (rate 0.0001) |
|---|---|---|---|---|
| 0 | 100 | 1 of 5 | 3 of 5 | **5 of 5** |
| 0.1 | 32-99 | 4 of 5 | 4 of 5 | **5 of 5** |
| 0.3 | 0-0.4 | 5 of 5 | 5 of 5 | **5 of 5** |
| 0.6 | 0-0.4 | 4 of 5 | 3 of 5 | 3 of 5 (all 5 solve the task) |
| 1 | 0 | 0 of 5 | 1 of 5 | not run |

- **Under slow training the design is stable** up to noise 0.3, although such noise leaves almost no surface right before retraining. 15 of 15 runs return to at least 99.97% with every kind of vertex labelled correctly.
- **It returns to the function, not to the weights.** On average 98-100% of the noise is still there at the end. Training hardly moves the network along the noise; it repairs it by small changes in other directions.
- **Large steps can throw a working network out.** With the usual rate, 4 of 5 undisturbed networks collapsed, all near the peak of the learning rate. In three traced runs the gradient had shrunk by a factor of 100 to 1,000, and then a single batch gave one far
  above that level. Making Adam gentler for tiny gradients did not reliably prevent it; a smaller learning rate did. Why noise of 0.3 also prevented it is not known.
- **The parts lose general skill even while they keep their roles.** At noise 0 with slow training, the two counting copies fall from 99.6% to 59-84% on random graphs (pieces and loops both right); the detector stays above 99%.

**Limits.** One pre-trained G, five seeds per cell, fixed wiring. The slow round was chosen after seeing the other two. "Stable" is shown for random disturbances of these sizes, not for every direction.
Making the by-hand steps trainable as well (stage 2) was not done, so nothing here says that the *wiring* is stable.

Reproduce: `experiments/stability.sh 7`, then with `eps` and with `slow` as second argument (about an hour each), and `stability_experiment.py table [--tag _eps|_slow]`.

## 16. Can every fixed step be a neural network? (`neural_steps.py`)

**Question.** The assembled network of section 4 has three learned uses of G; everything else is code we wrote. Can trained networks do those steps too?

**Setup.** Each operation on values is done by a small network trained only on that operation: is u lower than v; "a and b" and "a and not b"; reading G's answer as minimum, saddle or maximum; counting the vertices seen so far (to put them in G's first slots); choosing between two values (the boundary shift); and two linear layers for the Euler characteristic and for H_1, fitted by least squares.
18,023 parameters in all, trained in about a minute and a half. G is the pre-trained one. Nothing is trained after assembly. Steepest paths are found by composing "one step down" with itself, using the "and" network and a maximum.

**Still by hand:** which entry feeds which network, and where maxima and sums are taken. So the operations are learned and the wiring is not.

**Results** (all three Betti numbers right):

| test surfaces | by hand | every step a network |
|---|---|---|
| matched test, 3,000 (triangle lists, random heights) | 99.97% | 100% |
| plain graphs, 14-40 vertices, first 500 | 100% | 100% |
| plain graphs, 41-60 vertices, first 300 | 100% | 99.67% |

- Predictions 67 and 68 hold. Small errors did not pile up.
- The difference on the matched test is one surface, so it does not show that the networks are better.
- It is about 100 times slower than the hand-coded version.
- Most of these operations have only a few possible inputs, so learning each one is easy. This shows that the pipeline can be carried out by networks, not that training would find it.

**Limits.** One training seed. The large sets are cut short because of the running time.

Reproduce: `flag_experiment.py data`, `morse_experiment.py data`, then `neural_steps.py` (about 10 minutes).

## 17. One network per box of the diagram (`neural_boxes.py`)

**Question.** Section 16 used a few very small gate networks, shared between several boxes of the diagram. Can each box be one network of its own?

**Setup.** One module per box, with its own weights: build lower links (a height comparison and a recurrent network that fills D's input slots), label points, build graph, compute H_1, and a step for
surfaces with boundary. "Build graph" passes messages along edges: each point listens to the neighbour it scores highest (the score is learned from "pick the lowest"), six times squared, then saddles pass
on the ends they reach. One such module serves both minima and maxima. D is the pre-trained one. Each part is taught from correct answers on its own job; nothing is trained after assembly.

**By hand:** the architecture of each module (which messages are multiplied and summed, in what order, how many rounds) and the wiring between boxes. The architecture of "build graph" follows the algorithm, so
this shows that each box can be packaged as a network, not that a general-purpose network would learn the box. What is learned inside is still small functions, as in section 16.

**Results** (all three Betti numbers right):
| test surfaces | by hand | one network per box |
|---|---|---|
| matched test, 3,000 | 99.97% | 100% |
| plain graphs, 14-40 vertices, first 500 | 100% | 100% |
| plain graphs, 41-60 vertices, first 300 | 100% | 99.67% |

Parameters: D 23,056; build graph 9,262; label points 7,540; build lower links 6,892; boundary 1,217; compute H_1 4; total 47,971.
- Predictions 74 and 75 hold.
- **The new parts matter.** With one network inside "build graph" re-randomized, the share right on 300 matched-test surfaces falls to 11% (step score), 21% ("was there a message?") or 87% (height comparison).
- It runs about 40 times faster than section 16's version, because messages are matrix products rather than a network call per entry.
**Limits.** One training seed. Reproduce: `flag_experiment.py data`, `morse_experiment.py data`, then `neural_boxes.py` (about a minute).

## 18. General networks in the boxes, arrows that only pass data (`neural_strict.py`, `neural_strict_assemble.py`)

**Question.** In sections 16 and 17 much of the algorithm was still code inside the boxes (following paths, joining saddles, filling D's slots). Can general networks learn whole boxes?

**Setup.** "Build lower links" and "build graph" are transformers over the surface's points, told which pairs share an edge, followed by ten output slots; nothing in them is specific to the algorithm. Each is taught
from the correct output of its own box. "Label points" is a small network applied to each point, with one summed output for chi. "Compute H_1" is one linear layer. D is the pre-trained one. No training after assembly.

**Still by hand:** which box feeds which, in what format; running the links box and D once per point and the graph box once for minima and once for maxima (a flag tells it which); rounding graph outputs to yes/no;
the choice of what each box is taught (for H_2 the graph box learns to leave out the piece that holds the boundary point, so no separate boundary step is needed). The graph box also reads the surface's edges
directly, an arrow the post's diagram does not draw.

**Results.**
| box | parameters | training | tested alone |
|---|---|---|---|
| build lower links | 420,434 | 12,000 steps, 20 minutes | graph exactly right at 100% of the points of 200 test surfaces |
| build graph | 620,962 | 30,000 steps, 77 minutes | graph exactly right 98.3% (minima), 99.2% (maxima); piece count right 100% |
| label points | 7,683 | seconds to minutes | every label right on 99.9% of surfaces |
| compute H_1 | 24 | least squares | |
| D | 23,056 | pre-trained | |

**Assembled, matched test (3,000 surfaces, 14-24 vertices): all three right 99.77%** (H_0 99.93, H_1 99.77, H_2 99.93). By hand: 99.97%. Predictions 76 and 77 hold.
- About 1.07 million parameters, against about 48,000 in section 17.
- The plain transformer of section 8 (900k) was taught only the three final numbers; these boxes are each taught their own intermediate answers. The two results are not a like-for-like comparison.
**Limits.** One training seed, and one run of each box. The networks take at most 25 points, so larger surfaces were not tested. The box results are on a few hundred surfaces.
Reproduce: `neural_strict.py links --steps 12000`, `neural_strict.py pilot --steps 30000`, then `neural_strict_assemble.py`.

## 19. The handwired design as one network, on the plain transformer's input (`neural_single.py`)

**Question.** Can the design be one network that a plain transformer could in principle imitate: same input, same test sets, and smaller than the transformer?

**Setup.** Input: the neighbour lists with boundary edges marked, in random slots; a vertex's slot number is its height. Boxes as in section 18, but for up to 60 vertices and with a new D for graphs of up to 16
vertices (with random heights, about 6% of the 14-40 test surfaces have a vertex with more than 10 lower neighbours). Each box is taught its own job on the plain transformer's 300,000 training surfaces; D on random
graphs. `Single` wires the boxes into one module. Nothing is trained after assembly. Two sizes each of the links and graph boxes, all four combinations reported.

**Still by hand:** the wiring, running a box once per vertex or once for minima and once for maxima, rounding graph outputs to yes/no, and what each box is taught.

**Results** (all three Betti numbers right; 1,500 count-matched surfaces per size range):
| network | parameters | 14-40 vertices | 41-60 vertices |
|---|---|---|---|
| single network, smallest | 365,007 | 97.8% | 83.1% |
| single network, larger links box | 460,159 | 98.8% | 85.6% |
| single network, larger graph box | 593,031 | 98.0% | 85.4% |
| single network, both larger | 688,183 | 99.0% | 88.0% |
| plain transformer, 6 layers, marked (5 runs, section 9) | about 900,000 | 97.8-98.3% | 60-67% |
| plain transformer, 12 layers, marked (1 run) | 1,699,278 | 99.2% | 74.6% |
| best wiring on the menu, exact code around G (section 6) | | 100% | 99.7% |

Smallest single network by box: graph 212,906; links 79,746; D 65,980; label points 6,339; compute H_1 36.
- Predictions 78 to 80 hold.
- The single network is 2.5 to 4.7 times smaller than the 12-layer transformer.
- On the sizes trained on (14-40), the 12-layer transformer is slightly better. On 41-60, which no network trained on, the single network is better.
- **Why 41-60 drops.** For the smallest and largest single networks, the links box is wrong somewhere on 9.3% and 5.7% of surfaces, and each graph box, given correct inputs, gets the piece count wrong on 5-6%
  and 3-5%. Both extrapolate imperfectly. About 1% of these surfaces exceed D's 16 slots.
- The transformer is told only the three final numbers; the boxes are taught their intermediate answers. This compares what each can express and how it extrapolates, not what each can learn from the same signal.
**Limits.** One training run of each box and of the 12-layer transformer. The 12-layer run stopped at step 18,000 by the usual rule (99.5% on validation).
Reproduce: `experiments/single_overnight.sh` (about 6 hours on 12 cores; needs `data/plain_long.pt` and `data/plain.pt`).

## 20. The single network built from transformer parts (`neural_compiled.py`)

**Question.** Section 19 glued its boxes together with code. Can the glue be attention and per-token layers, so that the whole thing is a (masked) transformer?

**Setup.** The smallest single network of section 19. Tokens: one per ordered pair of vertices, sixteen output tokens per vertex and per graph box, and fixed class tokens. After the input tokens are made, every operation
is attention or a layer applied to one token. Set by hand, not trained: attention that fetches another token or averages; softmax written as attention over class tokens; yes/no rounding, AND and gating as small
ReLU layers. One trained part could not be kept: the graph boxes decided edges by multiplying two tokens. That output layer was replaced by an ordinary MLP, trained with everything else frozen.

**Results** (all three right):
| | 14-40 vertices | 41-60 vertices |
|---|---|---|
| section 19 network | 97.80% | 83.13% |
| same, new edge output, old code | 96.87% | 81.60% |
| transformer parts only | 96.87% | 81.60% |

The last two give the same three numbers on all 3,000 surfaces. 432,207 trained weights, each counted once. Predictions 81 and 82 hold.

**What kind of transformer this is, and is not.** It needs fixed attention masks; each layer updates only some kinds of token; different boxes use separate parts of the token vector, each normalized on its own; and
slots, adjacency rows and the boundary marking are part of the input tokens. So it is built from transformer parts, but it is not one stack of identical layers over one token per vertex.

**A plain transformer with the same kind of tokens** (`plain_pairs.py`). One token per ordered pair of vertices; fixed masks let a token see the pairs with the same first vertex, those with the same second, and vertex tokens each
other. It has no output or class tokens, so its token set and masks are simpler than the converted design's. Trained on the final answers only, on the same surfaces; stopped by the usual rule at step 18,000.

| network | trained on | parameters | 14-40 vertices | 41-60 vertices |
|---|---|---|---|---|
| the design, built from transformer parts | each box's own answers | 432,207 | 96.9% | 81.6% |
| plain transformer, one token per vertex pair, 12 layers | final answers | 824,350 | 99.7% | 63.0% |
| plain transformer, one token per vertex, 12 layers | final answers | 1,699,278 | 99.2% | 74.6% |

- On the sizes trained on it is the best of these, and better than the design itself. It does not carry over to 41-60: there H_0 is 95.9%, H_2 97.6%, H_1 64.8%. Prediction 83 (better than 74.6%) fails.
- Why H_1 in particular does not carry over was not examined. Neither was whether any of the design can be found inside.
- One training run. It saw about 576,000 surfaces, against 2.3 million for the 12-layer vertex transformer.

## 21. Looking inside the two 12-layer transformers (`plain_probe.py`)

**Question.** Is there anything like the design in the pair-token transformer (§20) or the 12-layer vertex transformer (§19)?

**Linear readouts**, fitted on 400 validation surfaces, scored on 200, best layer, against an untrained network of the same shape. AUC for yes/no questions (0.5 is guessing), variation explained for shares. Pair model:
| quantity | untrained | trained |
|---|---|---|
| vertex is a minimum / saddle / maximum | 0.93 / 0.75 / 0.91 | 0.93 / 0.74 / 0.91 |
| v's steepest path ends at w (among minima of v's piece) | 0.856 | 0.856 |
| a saddle joins minima v and w (same piece) | 0.641 | 0.745 |
| same, predicted from graph distance alone | | 0.779 |
| same piece | 0.715 | 0.975 |
| share of H_0 / H_1 / H_2 (Betti number of the piece over its size) | 0.00 / 0.00 / 0.02 | 0.93 / 0.78 / 0.92 |

The vertex model is the same in kind: minimum, saddle and maximum labels read as well untrained (0.99 / 0.82 / 0.96 against 0.99 / 0.82 / 0.99), and shares appear with training (0.92 / 0.88 / 0.95).

**Switching heads off** (output replaced by its average; 200 surfaces).
- In both models the first layer matters for all three answers.
- Some heads matter mainly for H_1. Pair model: two row heads of layer 2 cost H_1 69 and 53 points and H_0, H_2 under 1; heads in layers 7 and 9 cost 5-10. Vertex model: two heads of layer 1, 36 and 12 points.
- No head matters mainly for H_0 or for H_2. Most heads can be removed singly with little effect (11 of 144 in the pair model and 5 of 48 in the vertex model cost more than 5 points on some answer).

**Reading.** No sign of lower links, steepest paths or the two graphs. What training adds is connectivity and per-vertex shares of the three numbers, as in §10. Predictions 84 to 86 hold.
**Limits.** A linear readout cannot show that a quantity is absent in some other form. Head removal was not compared with random removals of equal size, and H_1 is the easiest answer to break. One model of each kind.

## Files

| what | where |
|---|---|
| surface network, data, experiments (§4) | `morse_model/morse_net.py`, `morse_data.py`, `morse_experiment.py`, `morse_compare.py`, `experiments/` |
| graph-input surfaces (§5) | `morse_model/flag_data.py`, `flag_experiment.py` |
| learned wiring (§6) | `morse_model/wiring.py`, `wiring_experiment.py` |
| vague menu (§7) | `morse_model/wiring_vague.py`, `vague_experiment.py` |
| plain transformers (§8, §9) | `plain_transformer.py`, `plain_long.py`, `plain_diagnose.py` |
| inside the plain transformers (§10) | `plain_inspect.py`, `plain_inspect2.py`, `plain_masks.py`, `plain_heads.py`, `plain_h1_heads.py`, `plain_replicate.py`, `plain_steer.py`, `experiments/learn_masks.sh` |
| parts trained from scratch in a fixed wiring (§11, §12) | `reuse_experiment.py`, `reuse_inspect.py`, `reuse_hints.py`, `reuse_larger.py`, `reuse_ceiling.py`, `experiments/small_hints.sh`, `one_fact_checks.sh`, `more_pieces.sh` |
| stability (§15) | `stability_experiment.py`, `experiments/stability.sh`, `tests/test_stability.py` |
| modules taken out and tested as G (§14) | `selfwire_as_g.py`, `reuse_as_g.py`, `selfwire_one_part.py`, `selfwire_decode.py`, `selfwire_small_net.py`, `reuse_small_net.py`, `reuse_small_net_long.py` |
| parts and wiring together (§13) | `selfwire_experiment.py`, `selfwire_inspect.py`, `experiments/selfwire.sh` |
| every fixed step as a network (§16) | `neural_steps.py` |
| one network per box (§17) | `neural_boxes.py` |
| general networks in the boxes (§18) | `neural_strict.py`, `neural_strict_assemble.py` |
| one network on the transformer's input (§19) | `neural_single.py`, `experiments/single_overnight.sh` |
| built from transformer parts; pair-token transformer (§20) | `neural_compiled.py`, `plain_pairs.py` |
| inside the 12-layer transformers (§21) | `plain_probe.py` |
| results and logs | `sweeps/` |
| datasets, weights | `data/` (not in git), `runs/` (without `runs/long/`, not in git) |
| exact homology, surface generators, first transformer (shared) | `../before_morse/homology_model/` |
| tests | `tests/` |
