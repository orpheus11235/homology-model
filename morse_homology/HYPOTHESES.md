# Does training find the structure we built by hand?

Written 2026-12-22, while the scratch, regrow and fine-tune runs were training and before
looking at any of their output. Already known: the assembled network (three copies of G, no
training on surfaces) gets 3000/3000 on the count-matched test set, where the best guess from
face counts gets 46%.

New to machine learning? Start with [five pictures](../docs/FIVE_PICTURES.md#machine-learning-in-five-pictures).

This file is a diary: predictions are written before each result and scored after it, including the wrong ones. For the conclusions, read
[RESULTS.md](RESULTS.md). The question in one picture (the right-hand column was filled in at the end; the dashed part is missing in one copy of four):

![Our design, no structure, and what we found](figures/three_structures.svg)

## Question

We know one circuit that computes the homology of a surface:

    detect critical points -> follow steepest paths (fixed) -> count components of two graphs

The circuit we know, with G as the repeated part:

![The assembled network](figures/assembled_network.svg)

**If the same architecture starts from random weights and sees only final Betti numbers, does it
arrive at essentially the same circuit?**

## What "the same structure" means

Weights will differ, so we compare what the parts do, from weakest to strongest evidence:

1. **Same answers:** all three Betti numbers right on the matched test set.
2. **Same roles:** the detector's labels (minimum / regular / saddle / maximum) agree with the
   true ones. Report the full confusion matrix, not just recall.
3. **Interchangeable parts:** put one trained part into a network whose other parts are exact.
   If accuracy stays high, the part does the job we designed.
4. **Same general skill:** the two assembly modules count components on random graphs, not only
   on the graphs that surfaces produce.

"Essentially the same" = at least 95% on 1, 2 and 3. Level 4 is a bonus.

## What the wiring does and does not force

Working through the architecture suggests the roles are not equally pinned down:

- **Minima and maxima should be forced.** A false minimum adds an isolated node to the minima
  graph, so rank H_0 comes out too big. A missed one can lose a component.
- **Saddles are not forced.** Calling a regular point a saddle only joins endpoints that already
  lie in the same component, so H_0 and H_2 stay right. "Everything is a saddle" is harmless there.
- **The Euler characteristic does not need topology.** Each vertex's contribution is
  1 - (lower neighbours) + (edges among them), which is plain counting.

So a network could be perfectly accurate and still have no real notion of a saddle.

## Predictions

Confidence figures are rough guesses, not calculations.

| # | prediction | confidence | would be wrong if |
|---|---|---|---|
| 1 | Scratch beats the 46% counts baseline | 85% | matched accuracy <= 46% |
| 2 | Scratch reaches 95% within 2000 steps | 50% | it does not |
| 3 | If scratch is accurate, it finds minima and maxima | 85% | recall of either < 95% |
| 4 | If scratch is accurate, it over-calls saddles | 65% | recall on regular points >= 95% |
| 5 | Regrow is at least as accurate as scratch | 80% | scratch (mean of seeds) is higher |
| 6 | Regrow's detector also over-calls saddles | 60% | recall on regular points >= 95% |
| 7 | Scratch's assembly modules are worse than G at b_0 on random graphs | 85% | both match G to within 1 point |
| 8 | Fine-tuning leaves all roles intact, since the loss starts near zero | 90% | any detector recall < 95% |

Overall guess for the big question: **partly**. Same minima, maxima and component counting, but a
looser idea of "saddle" than Morse theory's.

## Limits of these runs

- **The architecture gives a large hint.** Routing is fixed, and the detector's outputs are wired
  to act as "is a minimum", "is a saddle", "is a maximum". Success shows the roles can be *filled*
  by training, not that the decomposition was *discovered*.
- **Low accuracy would be ambiguous.** After 2000 steps it could mean "hard to find" or "needs
  longer training". Check whether the loss is still falling before concluding anything.
- **Few seeds:** two for scratch, one each for regrow and fine-tune. Treat results as suggestive.
- **Narrow data:** 14-24 vertices, at most three pieces, only spheres, tori and projective planes.
- Levels 2 (recall only) and 4 are measured by the current script. The confusion matrix and the
  part-swapping test (level 3) still need to be written; the trained weights are saved for this.

## Next test: a plain transformer

This removes the hint. Input: one token per triangle, vertices numbered by height. No lower links,
no routing, no named slots. Same 30,000 training surfaces, same matched test set.

- **Models:** one with about 69k parameters (same as MorseNet) and one several times larger; depth
  2, 4 and 8, because following paths and merging components should need depth; 3 seeds.
- **If it learns the task:** train linear probes for "is this vertex a minimum / saddle / maximum?".
  Compare with the same probes on an untrained network, since some of this is easy to read off the
  input. Then edit the probed direction and check that the answer changes as Morse theory says;
  a probe alone shows information is present, not that it is used.
- **If it fails:** give it hints one at a time (lower links, then routing) to see which one matters.

| # | prediction | confidence |
|---|---|---|
| 9 | At 69k parameters it stays below 95% | 85% |
| 10 | Any plain model that beats 46% relies more on b_0 than on critical points as such | 55% |

Prediction 9 rests on this project's earlier results: plain 2-layer models were at chance on
connectivity by 24 vertices, and matched higher-homology tasks stayed near chance.
Prediction 10 is close to a coin flip. Its test: b_0 is easier to probe than critical-point type,
and editing it changes the answer more.

## Related work

Searched 2026-12-22, after the predictions above were written; they were not changed. About ten web
searches, so "not found" is not proof of absence. Depth of reading: [text] = abstract plus
relevant passages, [readme] = README only, [search] = search-result summary only.

**Short answer:** neural networks have been trained to predict homology, and one project uses
discrete Morse theory to help. We found nobody who builds the homology circuit from copies of a
trained module and then asks whether training from scratch rediscovers it.

### Learning homology

- **[learning-homology](https://github.com/ChongZheng-work/learning-homology)** (GitHub, not peer
  reviewed) [readme]. **The closest project.** A graph network predicts Betti numbers of random
  2-complexes, given a Morse gradient field computed by a standard algorithm. The network learns
  only how many critical cells cancel. All three Betti numbers are right 93.8% of the time at
  10-20 vertices, but 11.7% at 60-80. Differences: critical cells are computed, not learned; no
  reused pretrained module; no analysis of what the network learned; no count-matched test set.
- **[MANTRA](https://arxiv.org/abs/2410.02392)** (Ballester et al., ICLR 2025) [text]. Benchmark of
  over 43,000 triangulated surfaces, including Betti number prediction. Accuracy drops when the
  triangulations are subdivided. Only connected closed surfaces, where counts give away a lot: the
  Euler characteristic fixes the type up to orientability.
- **[No Triangulation Without Representation](https://arxiv.org/abs/2605.06467)** (Schmidt et al.,
  NeurIPS 2026) [text]. Graph networks can saturate MANTRA with the right input representation, but
  on refined triangulations models fall below a simple Euler-characteristic rule.
- **[Betti numbers of noisy 2D images](https://arxiv.org/abs/2509.09140)** [search]. Different input
  and goal.

### Networks with a known circuit

- **[Tracr](https://arxiv.org/abs/2301.05062)** [search]. Compiles a program into transformer
  weights, so the true algorithm is known. Same motivation as ours, but weights are written by a
  compiler, where ours are trained and then copied.
- **[InterpBench](https://arxiv.org/abs/2407.14494)** [search]. Notes that compiled weights look
  unlike trained ones, and trains networks to follow a given circuit. We ask whether they find it
  *without* being told.

### Do modules take on their intended roles?

- **[Is a Modular Architecture Enough?](https://arxiv.org/abs/2206.02713)** (Mittal et al., 2022)
  [text]. End-to-end training leaves modular systems well short of ideal specialization.
- **[Dynamics of specialization](https://arxiv.org/abs/2106.02626)** (Bena and Goodman) [text].
  "Structural modularity does not in general guarantee functional specialization."
- **[Faithful interpretations from compositional networks](https://arxiv.org/abs/2005.00724)**
  [search]. Modules trained only on the final task may not do what their names say.

These favour our "only partly the same" guess. Our wiring constrains the roles more than most of
these setups do, which pushes the other way.

### Graph connectivity

- **[Transformers and graph connectivity](https://arxiv.org/abs/2510.19753)** (Ye et al.) [text].
  An L-layer model can handle diameter up to 3^L. Training on graphs beyond that pushes it towards
  a degree-counting shortcut; staying within it yields the real algorithm.

### What this changes

1. **Test on larger and subdivided surfaces.** This is where every model above breaks. G's 10-node
   limit will matter, so measure how often it is exceeded.
2. **Report surface diameter against depth** for the plain transformer, following Ye et al.
3. **Count-matching looks like a real contribution.** The surface papers discuss the Euler
   characteristic shortcut and use it as a baseline, but we did not see a count-matched test set.
4. **Claim narrowly.** "First to learn homology" or "first to use Morse theory for it" would be
   false. The possibly new part is a trained-module circuit with known ground truth, compared with
   regrown and from-scratch versions.

## Plain transformer: what each outcome would mean

Written 2026-12-22, after an 80-step timing run and before the real runs. The design changed from the
one above: input is one token per vertex (its adjacency row), not one per triangle; the data are the
surfaces with boundary from RESULTS.md section 6; sizes are about 170k and 900k parameters.

| | trained on final answers only | also taught G's task |
|---|---|---|
| **modules, learned wiring** (done) | - | 85% average, 80-99% |
| **plain transformer** | ? | ? |

- **Both plain versions well below 85%:** the modular structure matters, not only the extra teaching.
- **Only the version taught G's task does well:** the extra teaching was what mattered.
- **Both do well:** the modules were unnecessary at this size, and the claim should be dropped.

Prediction 11: teaching G's task improves the plain transformer by less than 10 points on the matched
test (70% confident), because nothing tells it where in a surface to use that skill.

The plain transformer gets 60,000 training surfaces against 6,000 for the wiring learner, but no menu.
The menu holds much of the human insight, so a win for modules is a win for "modules plus menu".

## A vaguer menu

Written 2026-12-22, before running it. The menu in `wiring_vague.py` has 44 decisions instead of 20.
Neighbourhoods are any subset of neighbours chosen by a rule on four features (one is junk), with three
different heights on offer and nothing marking them as special. The baseline is random search with the
same number of sampled wirings, since trying every wiring is no longer possible.

12. Learning beats random search on average (75% confident).
13. Fewer than half of the seeds reach 95% on the matched test (80% confident).
14. Learning ends below the 85% average of the first menu (75% confident).

## Does modular structure emerge in a network that solves the task?

Written 2026-12-22, before the long run and before looking inside any plain transformer.

Train the 900k-parameter plain transformer (`plain_long.py`, final answers only) until it is accurate,
then look for our three stages. "Solves" means at least 95% on the count-matched test. If it never gets
there, hypothesis 2 stays open, and we can only inspect the sub-skill it does have (H_0).

There is no height in the input, so it cannot be expected to use *our* minima and saddles. What to look for:

![Switching off one head and seeing what breaks](figures/switching_off.svg)

- **Localized jobs.** Switch off one attention head or layer at a time. Modular: some parts hurt only
  H_0, others only H_1 or H_2. Not modular: every part hurts everything about equally.
- **Reuse.** The same head or layer is needed for counting pieces of the surface and for counting
  boundary pieces (H_2 = pieces - pieces with a boundary).
- **Readable intermediate facts.** Can a linear probe read, per vertex, "which piece am I in" and "am I on
  the boundary"? Compare with the same probe on an untrained network, and test use by editing, not just reading.
- **Transferable parts.** Can a part be moved into another network, as our G can?

Controls: random groups of heads of the same size, and an untrained network. Snapshots every 10,000 steps
show whether structure appears before, with or after accuracy.

15. The long run reaches 95% on the matched test (50% confident).
16. If so, some heads matter mostly for one Betti number, more than in random groups (65%).
17. No part can be moved into another network and still work (85%).

## Related work, second search: modularity in general

Searched 2026-12-22. [abstract] = abstract page only, [text] = at least a large part of the text or post,
[search] = search-result summary only.

**What larger studies already say about hypothesis 2 (modularity arises on its own):**

- **[Are Neural Nets Modular?](https://arxiv.org/abs/2010.02066)** (Csordas et al., ICLR 2021) [abstract].
  Finds subnetworks for specific functions with learned weight masks. "Common NNs fail to reuse submodules."
- **[Break It Down](https://arxiv.org/abs/2301.10884)** (Lepori et al., 2023) [abstract]. Models "often implement
  solutions to subroutines via modular subnetworks" that can be removed separately.
- **[Noise and modularity](https://arxiv.org/abs/2512.13707)** (Qian et al., 2025) [text, first third]. Modules form
  under activity-dependent noise, not under additive noise.
- **[Neural Sculpting](https://arxiv.org/abs/2305.18402)** (Patil et al., NeurIPS 2023) [abstract]. Recovers a task's
  hierarchy by pruning during training.
- **[Selection theorems for modularity](https://www.lesswrong.com/posts/XKwKJCXgSKhSr9bZY/project-intro-selection-theorems-for-modularity)**
  (LessWrong series) [search]. What pressures make systems modular; measuring it was the bottleneck.

**Hypothesis 1 (build it from parts):**

- **[Discovering modular solutions](https://arxiv.org/abs/2312.15001)** (Schug et al., ICLR 2024) [abstract]. When
  ground-truth modules can be recovered, with modular structure built into teacher and student.
- **[Scale leads to compositional generalization](https://arxiv.org/abs/2507.07207)** (Redhardt et al.) [search].
  The counterargument: enough data and size may do it without explicit modules.
- **[Modular training aids interpretability](https://arxiv.org/abs/2502.02470)** (Golechha et al., 2025) [text].
  Encourages modules with an extra loss term.

**Learning topology:** [genus of 3D shapes](https://arxiv.org/abs/2511.04972) and
[EuLearn](https://arxiv.org/abs/2505.13539) [both search]; standard models do poorly on genus in the latter.

**Consequence for us.** "Modular" means two things that can come apart: *separable* (one part, one job) and
*reused* (one part, several places). The first two papers suggest networks often have the first and lack the
second. Report them separately. Weight masks, as in the first paper, are a stronger inspection tool than
switching off single heads.

## Why the long run is stuck, and a test

Written 2026-12-22 at step 14,000 of the long run (65.3% on validation), before seeing the wider model.

On closed surfaces it gets H_1 98% and H_2 96% right; with a boundary, H_1 is only 50-60% right. An edge is
on the boundary when its two ends share exactly one neighbour. Comparing two 60-slot adjacency rows exactly
takes a head of about 60 dimensions; this model's heads have 32.

18. With 64-dimensional heads (width 192, 3 heads, from scratch) the model overtakes the original run at the
same number of training steps, mainly on surfaces with boundary (65% confident). The wider model also has about
twice the parameters, so a win would support the explanation without proving it.

**Outcome of 18:** not supported. At step 6,000 the wider model had 54.7% against 57.4% for the original (whose
learning rate was decaying, which flatters it), and was not ahead on surfaces with boundary. Stopped after 6,000 steps
to free the processor.

## Triangles as input

Written 2026-12-22, before the run has reported anything. Same transformer (width 128, 6 layers, 4 heads, final
answers only), but one token per triangle. A boundary edge is then one that appears in a single token.

19. At equal steps it is ahead of the neighbour-list model on H_1 for surfaces with boundary (70% confident).
20. It reaches 95% on the matched test by morning (40%).

**Outcome of 19 and 20 (2026-12-23, 07:30):** both wrong. After 83,000 steps the triangle model had 11% of validation
surfaces fully right (H_0 52%, H_1 35%, H_2 53%; always guessing the commonest answer gives 46%, 32%, 49%). The
neighbour-list model had 71.3% after 38,000 steps, though it began from an already trained model. The triangle labels
satisfy the Euler formula on 1,000 of 1,000 sampled surfaces, so wrong labels are not the cause; the cause is unknown.

**Neighbour-list model at the same time:** 77% on validation at step 238,000 (75.1% on the matched test and 39.1% on
large surfaces at step 230,000). It is not mainly memorising: 78.7% on training surfaces against 76.8% on validation.
Closed surfaces are nearly solved (H_1 99.5%). With boundary, H_1 is 67% right and most misses are off by one.

## First look inside the plain transformer (2026-12-23)

`plain_inspect.py`, `plain_inspect2.py`; outputs in `sweeps/inspect_*.{txt,json}`. Snapshot at step 230,000, one network,
1,000 closed surfaces and 1,000 with boundary. The network has NOT solved the task (75.1% on the matched test), so this
is outside the plan's condition; closed surfaces are solved (99%). Accuracies below are H_0 / H_1 / H_2 on closed surfaces
unless stated.

- **An order, not separate parts.** Attention off from layer 4 on: 99.7 / 95.4 / 94.0. From layer 3 on: 95.4 / 88.8 / 75.7.
  From layer 1 on: 23.4 / 8.2 / 9.4. H_0 is mostly settled by the first three or four layers; H_1 and H_2 still use later ones.
- **No part is only for H_0.** Every head or feed-forward layer that hurts H_0 hurts H_1 and H_2 at least about as much.
  Some hurt H_2 and spare H_0 (layer 3 head 0: 99.8 / 97.0 / 90.9), but random slices of layer 0 do that too
  (99.5 / 86.8 / 13.8), so this may only mean that H_2 is more fragile.
- **Heads are not interchangeable.** Layer 3 head 0 costs 8 points of H_2; two random slices of that layer cost nothing.
- **Readable facts.** Linear or low-rank probes (AUC, trained vs untrained, after the last layer): same piece 0.98 vs 0.80,
  my piece has a boundary 0.93 vs 0.53, I am on the boundary 0.83 vs 0.59.
- **Reuse not shown.** Erasing the 32 directions that best encode "same piece" barely changes any answer (before layer 3:
  100.0 / 99.1 / 97.3). Either the information is also stored elsewhere or the network does not use it. Not re-probed after erasing.

Prediction 16 stays unscored: its condition (task solved) is not met. Prediction 15 has not come true so far.

## Marking each edge with its number of triangles

![Boundary edges lie in one triangle, inner edges in two](figures/boundary_marks.svg)

Written 2026-12-23, before the run. The neighbour-list run was stopped at step 250,000 (77.6% on validation), still gaining
only about 2 points per 100,000 steps. `--input marked` adds to each vertex's list which edges lie in one triangle (boundary)
rather than two. This can be worked out from the graph, so the problem is unchanged, but boundary edges become visible; pieces
do not. It continues from the averaged weights of step 250,000, new weights starting at zero, with a fresh optimizer.

21. Within 30,000 steps it passes 90% on validation surfaces (65% confident). If it stays below 80%, seeing the boundary was
    not the bottleneck.
22. It reaches 95% on the matched test within 100,000 steps (50%).

**Outcome of 21 and 22 (2026-12-23):** both held after 2,000 steps. Validation 77.4% -> 96.7%; matched test 95.1% (H_0 99.7,
H_1 96.5, H_2 98.3); surfaces with boundary 94.8%; large surfaces 53.3%. With the marks hidden the same network scores 51.6%
on the matched test. So not seeing the boundary was the bottleneck on H_1. Two copies are being trained from scratch on marked
input (`plain_marked_fresh_s1`, `_s2`).

23. At least one fresh copy reaches 95% on validation within 100,000 steps (65% confident). Written before either reported.

**Later the same morning:** stopped the continued model at step 5,000 with 99.2% on validation, 98.2% on the matched test
(H_0 99.5, H_1 98.7, H_2 98.7) and 66.6% on large surfaces. Saved as `runs/plain_marked_d128_L6.pt`. Prediction 15 as written
was about the neighbour-list input and stays false; the task is solved with marked edges.

**Erasing "same piece" does not work as a test** (`plain_inspect2.py reuse`, model at step 3,000). After erasing 96 of 128
directions the fact is still readable (0.90, from 0.94), so it is spread over the whole state. Nothing about reuse follows.

## Learned masks: which parts does each Betti number need?

Written 2026-12-23, before any comparison was seen (one short trial had been run: masks for H_0 and H_2, still shrinking,
keeping 757 and 900 of 1,536 neurons). `plain_masks.py`: for each K, the smallest set of heads and neurons that keeps H_K right.

- **Separable** if removing "needed for H_0 but not H_2" breaks H_0 and spares H_2, *and* the reverse.
- **Reused** if the sets for H_0 and H_2 overlap more than chance *and* removing the overlap breaks both, much more than
  removing equally many random parts of the same layers.
- The overlap of two masks learned for the *same* K is the ceiling. If that is near chance, masks say nothing.

24. H_0 and H_2 share more than chance (80% confident).
25. Not separable: removing the H_2-only parts spares H_0, but removing the H_0-only parts does not spare H_2 (60%).
26. The parts needed for H_0 sit mostly in layers 0 to 2 (75%).

**Results on the continued model (99.2% validation), 2026-12-23.** Outputs: `sweeps/masks_marked_*`, `sweeps/inspect_size_marked.txt`.

- Heads are uninformative: nearly every mask keeps all four heads of layer 0 and removing random ones is as bad.
- Neurons: H_0 and H_2 share 60-66% of the smaller set (chance 24%; same K learned twice 71-76%).
- Removing only neurons (the first removal test mixed in heads; this one was added after seeing that). All answers in %, both mask seeds,
  surfaces with boundary: shared set (132 / 117 of 1,536) H_0 52 / 54, H_2 60 / 64; random sets of that size about 99 and 98.
  H_2-only set (205 / 207): H_0 99.7 / 98.9, H_2 84 / 92, H_1 74 / 64. H_0-only set (68 / 79): nothing breaks.
- So 24 and 25 hold. 26 is false: H_0's neurons are spread over all layers, most in the last.
- Picture: H_0's parts sit inside H_2's, which adds more of its own. "Reused" by our definition; "separable" only one way.
- **Caveats.** The shared neurons act more strongly than the best-matched controls (0.31 against 0.13 of total strength), so
  "strong neurons matter for everything" is not excluded, though the H_2-only set is also strong (0.25) and spares H_0.
  Masks alone reach only 95% / 83-87% on H_0 / H_2, so they are not complete circuits.
- The shared set is *not* a piece finder: without it "same piece" is still readable (0.95 from 0.96); "my piece has a boundary"
  falls from 0.98 to 0.82-0.84.
- **How it seems to count pieces:** a linear readout of each vertex explains 87-90% of the variation in 1/(size of its piece) from
  layer 2 on (untrained: under 3% after any layer). Summed over vertices, as the readout does, that is the number of pieces.
  Found by looking after the fact, readable is not the same as used, and one network. To be checked on the fresh copies.

The counting idea in the last point:

![Each vertex carries one over the size of its piece](figures/one_over_size.svg)

Predictions for the two fresh copies, written before inspecting either (both at 88-89% on validation):

27. In both, removing the neurons shared by H_0 and H_2 breaks both answers, and removing the H_2-only ones spares H_0 (75%).
28. In both, 1/(size of piece) is linearly readable (over 80% of variation) by the end of layer 3 (80%).

**Fresh copies (2026-12-23, 09:20).** Both reached 98.5% on validation after 10,000 steps from scratch (matched test 98.2 / 97.8,
large 64.3 / 62.3). Prediction 23 holds. Prediction 28 holds: 1/(size of piece) explained 85 / 84% after three layers.

**Is that signal used?** (`plain_steer.py`, added after seeing the readout result.) Pushing the final vertex states along the
1/size direction by "one piece" changes H_0 by one in only 11-29% of cases in the fresh copies; by "two pieces" upward, +1 in 75 / 58%,
against 0-2% for random and number-of-neighbours directions of the same length. H_2 barely follows (+0.11 / +0.07). So the
signal feeds H_0 in part, weaker than a pure "sum of 1/size" would give, and H_2 seems to be counted along another direction. In
the continued model larger pushes also move everything else, so nothing specific can be said there. At four times the length
random directions start to matter too.

**Fresh copies, masks and heads (2026-12-23).** Full account in RESULTS.md, section 10.

- **27 is false.** Removing the shared neurons costs at most about 4 points on H_0 and 2 on H_2 (surfaces with boundary). The large
  effect in the continued model did not replicate. The overlap itself did (55-62%, chance 20-27%), so 24 holds; 25 cannot be
  judged there, since removing neither set breaks anything.
- After this failure the heads were tested one by one (not planned). Both copies have 4-5 early heads that all three answers
  need and one second-layer head that matters mainly for H_1 (69.8 / 80.0 against at least 95.9 / 96.7 for random slices).
- 16 ("some heads matter mostly for one Betti number"): holds, for H_1 only, with marked input. 17: not tested.

Prediction for new copies, so that the H_1 head is no longer an after-the-fact finding:

29. In a third and fourth fresh copy, exactly one or two second-layer heads lower H_1 by at least 10 points on surfaces with boundary
    while H_0 and H_2 lose under 3, and none of 10 random slices of that layer does (75% confident).

**Outcome of 29 (2026-12-23, `plain_replicate.py`): false.** Both new copies solve the task (matched test 98.1 / 98.3).

- Copy 3: one second-layer head takes H_1 from 99.2 to 51.8 while H_0 and H_2 lose 1.4 and 0.8; the lowest of 10 random slices is 92.3.
- Copy 4: the largest H_1 loss from any second-layer head is 4.8 points. No H_1 head there.
- So three copies of four have one. In copy 3 two first-layer heads also meet the thresholds (H_1 loses 15 and 16.5), but random
  slices of that layer were not tried, and in copies 1 and 2 they often did the same.
- The 1/(size of piece) signal, checked at the same time without a prediction, is in both new copies (85 / 87% after three layers).

## Does forcing reuse make the module appear without pre-training? (`reuse_experiment.py`)

Written 2026-12-23, before any of these runs. The wiring of section 4 is fixed, every weight starts random, and only the three
Betti numbers are trained on. Two choices are crossed, five seeds each, 8,000 steps:

- **weights:** three separate copies of G, or literally one G used in all three places;
- **start:** the usual one, or every G starts out answering "one component, no loops" with about 95% probability. The usual start
  calls nearly every vertex both a maximum and a saddle, because "no loops" is only one of 37 possible answers.

The new start is a hint, though a small one: in the detector that answer means "ordinary vertex", so critical points start out rare.

Measured: accuracy on the matched test; accuracy with the detector rounded to yes/no; how many true minima, ordinary vertices, saddles
and maxima the detector labels correctly; accuracy of each part inside an otherwise exact network; accuracy of G on random graphs.
A run **finds the module** if it has at least 95% on the matched test with yes/no answers, and at least 95% on each kind of vertex.

30. Separate weights, usual start: no seed finds the module (95%).
31. The new start alone raises mean matched accuracy by at least 10 points with separate weights (65%).
32. Shared weights with the new start find the module in at least 3 of 5 seeds (40%).
33. Shared weights with the usual start find it in at most 1 of 5 seeds (75%).
34. Where the module is found, G is still under 90% on random graphs for both ranks together, since surfaces show it few kinds of graph (85%).

**Outcome (2026-12-23): no run of the 20 found the module.** 30 and 33 hold; 32 is false; 31 is false (46.9 to 55.1, and most of the
gain comes from one bad seed among the usual starts); 34 cannot be judged. Details in RESULTS.md, section 11.

**A flaw found while inspecting them.** A minimum is a vertex with an *empty* lower link. G adds up its nodes, so an empty graph reaches the
output as zero, and only three output-layer parameters, shared with every other graph, can change the answer. In all 20 runs that answer
barely moved from its random start. The pretrained G was shown empty graphs with their answers, so it did not suffer from this.

Repair: one learned vector used in place of the sum when a graph has no nodes (`--empty`). It gives no hint about the right answer.
Same grid again, same seeds and steps. Written before these runs, after seeing the first 20:

35. With the new start, true minima are detected at least 95% of the time in at least 8 of the 10 runs (65%).
36. Shared weights, new start, repaired G: the module is found in at least 3 of 5 seeds (45%).
37. Separate weights, new start, repaired G: found in at least 3 of 5 seeds (40%).
38. With the usual start, repaired or not, it is found in at most 1 of 10 runs (80%).

**Outcome of 35 to 38 (2026-12-23): 35, 36 and 37 are false, 38 holds.** The repair did not make any run find the module, and no run detects minima.
Two things we did not predict: shared weights with the new start learn nearly every role except the minimum, and one run with separate
weights solves the task (99.8%) through a faint private signal. Details in RESULTS.md, section 11.

**A small hint** (`--fact`, `--yesno`). Written 2026-12-23, before these runs. All use the new start and the repaired G, five seeds, 8,000 steps:

- *one fact*: at every step G is also told that the empty graph has 0 components and 0 loops. Nothing else about any other graph.
  Run with shared weights, and with separate ones (all three copies are told) to see whether reuse matters once the hint is given;
- *yes/no messages*, shared: on half of the training batches the detector may pass on only yes/no answers. No hint about roles;
- both, shared.

39. Shared, one fact: the module is found in at least 3 of 5 seeds (50%).
40. Separate, one fact: found in at least 3 of 5 seeds (25%).
41. Shared, yes/no messages without the fact: found in at most 1 of 5 seeds (80%).
42. Shared, both: found in at least 3 of 5 seeds (50%).

**Outcome of 39 to 42 (2026-12-23).** By the rule fixed in advance no run finds the module, so 39 and 42 are false and 40 and 41 hold. But the
rule hid the main result: all five runs with *separate* weights and the one fact solve the task from scratch (99.9-100%), and in three of the five every kind of
vertex is labelled at least 95% correctly. They fail the yes/no test because the exact Euler count needs exact numbers, and a rare
link or a maximum written as "1 component, 2 loops" breaks it. Shared weights with the fact reach only 64-96%, so reuse hurts here.
Training on yes/no messages was unstable (the error grew), so 41 and 42 say little about the idea itself.

**Checking the one-fact result** (written before these runs; five seeds each, 8,000 steps, all with the fact). "Solves": at least 99% on the
matched test. "Finds the roles": at least 95% correct labels on every kind of vertex.

43. Fresh seeds 5 to 9, separate, new start, repaired G: at least 4 of 5 solve it (85%), and at least 2 of 5 find the roles (75%).
44. The same with the usual start: at most 2 of 5 solve it (60%).
45. The same with the original G and the new start: at least 3 of 5 solve it (65%), since the fact can now move the shared output parameters directly.
46. Shared, new start, repaired G, but widened from 32 to 56 so that it has about as many parameters (64,560) as three separate copies
    (69,264): at most 2 of 5 solve it (60%). If more do, sharing was hurt by size and not by sharing.

**Why sharing stops at 96.4%** (`reuse_ceiling.py`, looked at after the runs). The best shared networks never answer more than three components. Counting pieces only
ever needs 1 to 3; detecting needs 4 or more at a few vertices. 321 of their 326 errors are on the 6% of surfaces with such a vertex.
Test: train on the same number of surfaces, half of them with 1 to 6 pieces instead of 1 to 3 (`--pieces`), so that both jobs need larger answers. The test set does
not change. Written before these runs (shared weights, new start, repaired G, one fact, five seeds each at widths 32 and 56):

47. In every run that gets above 95% on the matched test, surfaces with a lower link of 4 or more components are at least 90% right (70%).
48. At width 56, at least 3 of 5 runs solve the task, 99% or more (40%). The other failure of shared runs, about 64-80%, is not explained by the ceiling.

**Outcome of 43 to 48 (2026-12-23).** Details in RESULTS.md, section 12.

- 43 holds: 5 of 5 fresh seeds solve it, and 2 of 5 find the roles.
- 44 holds: 0 of 5 with the usual start.
- 45 is false: 2 of 5 with the original G; the other three reach 95-96%.
- 46 holds: 0 of 5 with a wider shared G, so size was not the reason.
- 47 holds: all five runs above 95% get at least 99% of the surfaces with a lower link of 4 or more components right.
- 48 holds: 4 of 5 at width 56 (and 1 of 5 at width 32).

## Can a network find the wiring as well as the parts? (`selfwire_experiment.py`)

Written 2026-12-23, after pilots on seeds 100 to 103 and before the runs on seeds 0 to 4. Three blank modules (width 56) are available. The network chooses which
module goes in each of the three places (a cost of 0.05 in reward for every distinct module), what the nodes and connectors of the H_0 and H_2 graphs are, which way
to walk, whether to subtract one for a boundary, and one of 27 formulas for H_1. For the first half of 8,000 steps it samples; then the best choices are fixed.
All runs get the new start, the one fact, and surfaces with up to 6 pieces. Still given: the sweep, lower links, steepest paths, and the menu.

- Exactly 1 of 36 wirings is right for H_0, 1 of 36 for H_2, 1 of 27 for H_1.
- *Control, already run (pilot):* with perfect parts the learner finds all of it in 4 of 4 tries within 600 steps. So a failure with blank parts is a failure to learn both at once.
- *What the pilots showed:* with blank parts, accuracy stayed near guessing for the first 2,400 steps.

49. Wiring given, modules chosen, no cost: at least 3 of 5 runs end with two or more distinct modules (60%).
50. Wiring given, cost 0.05: at least 4 of 5 end with one module in all three places (75%), and at least 3 of 5 solve the task, 99% or more (50%).
51. Wiring and parts learned together: at most 1 of 5 solve the task (90%).

**Correction, before any valid run.** The pilots with blank parts and the first 13 or so runs were invalid: a speed-up that runs G once per distinct yes/no graph was also
applied to the counting graphs, whose entries are probabilities, so different graphs were merged. They were stopped, discarded and are being rerun. (The control with
perfect parts and all runs of sections 11 and 12 did not use it there.) The remark above that pilots stayed near guessing is therefore void. New pilots on seeds 100 and 101,
800 steps: with the wiring learned, one had found the right H_0 wiring and 89% on H_0. Predictions 49 and 50 stand; 51 is replaced by:

51b. Wiring and parts learned together: at least 2 of 5 runs find the complete right wiring (50%), and at least 1 of 5 solves the task (55%).

**Outcome of 49, 50 and 51b (2026-12-23).** Details in RESULTS.md, section 13.

- 49 holds: 3 of 5 runs without a cost use two modules (the other two use one).
- 50 holds: with the cost, 4 of 5 end with one module, and 5 of 5 solve the task.
- 51b is false on both counts: 0 of 5 find the complete right wiring and 0 of 5 solve the task. All five find the right wiring for H_0 and the same alternative wiring for H_2,
  which is valid but needs a detector that spoils the Euler count, and with it H_1.

**Last round (2026-12-24).** Eight pilots of four possible fixes, two seeds each. Rule set beforehand: only a version that finds the complete right wiring goes on to five fresh seeds.
None did, so no further predictions were made. All eight chose the same alternative wiring for H_2.

## Are the shares of H_1 and H_2 used? (`plain_shares_use.py`)

Written 2026-12-24, before the run. In the four fresh plain transformers a linear formula reads each vertex's share of H_0, H_1 and H_2 (RESULTS.md, section 10). We push each share, with the other two held fixed,
by a total of 1 or 2 spread evenly over the vertices, and separately erase each share linearly. Controls: random directions of equal length, the direction for "number of neighbours", and erasing that.

52. In all four networks, pushing the H_2 share by 2 at the end raises H_2 in at least 30% of surfaces, against at most 5% for random directions (75%).
53. The same for H_1 (65%).
54. Pushes are selective: in all four networks each share moves its own answer more than it moves the other two (60%).
55. Erasing the H_1 share at the end costs H_1 at least 20 points in all four networks, and at least twice what it costs H_0 and H_2 (50%).

**Outcome of 52 to 55 (2026-12-24).** 52 holds: 45 / 53 / 33 / 58%. 53 is false: 32 / 27 / 28 / 44%, so two networks miss 30%, though random directions give 1%. 54 holds. 55 is false: erasing the H_1 share costs 9-18 points.
Follow-up, not predicted: the direction for "number of neighbours" raises H_1 as often as the H_1 share does, and the two directions nearly coincide.

## Does a price on parts cause reuse? (`experiments/selfwire_price.sh`)

Written 2026-12-24, before these runs. In the first 10 runs with the wiring given, one part was used everywhere in 4 of 5 with a price of 0.05 and in 2 of 5 without. That is too few to tell.
Now 20 fresh seeds (5 to 24) for each of three prices: 0, 0.05 and 0.2. Same settings, stopped at step 4,000 of 8,000, where the choice is fixed. Only the fresh seeds count.
Main test, chosen now: Fisher's exact test, one-sided, "one part everywhere" with price 0.05 against price 0; below 5% counts as evidence.

56. With price 0.05 at least 14 of 20 runs use one part everywhere, and the main test comes out below 5% (50%).
57. With price 0.2 at least 18 of 20 do (65%).
58. In every run that uses two parts, the two counting jobs share one (60%).

**Outcome of 56 to 58 (2026-12-24).** One part everywhere: 3 of 20 without a price, 13 of 20 at 0.05, 20 of 20 at 0.2. The main test gives p = 0.0015, so the price does cause reuse.
56 is false all the same, by one run: it asked for 14 of 20 as well. 57 holds. 58 holds, in all 24 runs with two parts.
Not predicted: at step 4,000 all 24 runs with two parts were at least 99% right, but only 24 of the 36 with one part. By price, 20, 17 and 11 of 20.

### Do the runs with one part recover? (`experiments/selfwire_price_full.sh`)

Written 2026-12-24, before these runs. The same 60 runs (same seeds and prices), now for all 8,000 steps. All 60 are repeated, not only the 12 that were below 99% halfway, so that nothing is selected.
Check: up to step 4,000 each run should repeat its shorter version. The choice of parts is fixed there, so 3, 13 and 20 of 20 will not change. "Solved" is at least 99% on the matched test at the end.
Main test, chosen now: Fisher's exact test, one-sided, "not solved" with price 0.2 against price 0; below 5% counts as evidence that the larger price costs accuracy even after full training.

59. Of the 12 runs below 99% halfway, at least 8 are solved at the end (60%).
60. With price 0.2 at least 16 of 20 are solved, and the main test does not come out below 5% (60%).
61. All 24 runs with two parts are solved at the end (75%).

**Outcome of 59 to 61 (2026-12-24).** All 60 runs repeat their shorter versions exactly up to step 4,000. Solved at the end: 20, 17 and 12 of 20 for prices 0, 0.05 and 0.2.
59 is false: 1 of the 12 recovered, and the other 11 end at 56-80%. 60 is false: 12 of 20, and the main test gives p = 0.0016, so the larger price does cost accuracy (these seeds had already been seen halfway, so this is not a fresh test). 61 holds: 24 of 24.

## Is the assembled network a stable solution? (`stability_experiment.py`)

Idea by the author of the project. Written 2026-12-25, before these runs, after measuring on three spare seeds what noise does without retraining (0.03: 100%; 0.1: 57-99%; 0.3: 0-2%; 1: 0%)
and knowing that one run without noise kept its roles for 500 steps (section 4).
Stage 1: wiring fixed, three separate copies of the trained G, noise added to every weight, then 8,000 steps on the three Betti numbers only. Noise is relative to the root mean square of each
weight tensor. Sizes 0, 0.1, 0.3, 1; five seeds each.
"Solved": at least 99% on the matched test. "Roles": the strict rule of section 11 (95% with yes/no answers, and 95% correct labels on every kind of vertex).
**Stable at a noise size** means that at least 4 of 5 runs are solved and have the roles.

**The author's prediction:** stage 1 is stable. (Made before the noise sizes were chosen. Read here as: stable at 0.1 and 0.3. Noise 1 is meant to break the network.)

Claude's predictions:

62. Stable at 0 and at 0.1 (80%).
63. Stable at 0.3 (50%).
64. Not stable at 1 (80%).
65. In every run at least one copy falls below 90% on random graphs, even without noise (85%).
66. The weights do not go back: at 0.3, on average more than half of the noise is still there at the end (80%).

**Added before the runs, after one short trial** (spare seed, noise 0.3, 100 steps: from 0.2% back to 99.7%, roles intact). Predictions 62 to 66 were written before that trial and are left as they were.
Since it suggests that the breaking point is above 0.3, size 0.6 is added, five seeds, without a prediction.

**Outcome of 62 to 66 (2026-12-25).** Stable runs: 1 of 5 at noise 0, 4 of 5 at 0.1, 5 of 5 at 0.3, 4 of 5 at 0.6, 0 of 5 at 1.
By the rule, the author's prediction holds (stable at 0.1 and 0.3). 62 is false, because of noise 0. 63, 64, 65 and 66 hold; on average 98% of the noise is still there at the end.
Nobody predicted that the network *without* noise would be the least stable of the first four.

**Why?** Traced afterwards on seeds 0, 2 and 4 at noise 0: loss and gradients shrink by a factor of 100 to 1,000, then a single batch gives a gradient 100,000 times or more above the recent level, and the network leaves the good region within
some 50 steps. Adam divides each step by the recent size of the gradient, so it keeps taking full-sized steps when there is nothing left to learn. With `--eps 1e-4` (tiny gradients give tiny steps) seed 0 did not collapse in 1,000 steps.

Test, written before these runs: all 25 runs again with `--eps 1e-4`, everything else unchanged (`experiments/stability.sh 7 eps`).

67. Stable at noise 0: 5 of 5 (75%).
68. Stable at 0.1 and at 0.3, 5 of 5 each (65%).
69. Still not stable at 1 (80%).

**Outcome of 67 to 69 (2026-12-25).** Stable with `--eps 1e-4`: 3 of 5 at noise 0, 4 of 5 at 0.1, 5 of 5 at 0.3, 3 of 5 at 0.6, 1 of 5 at 1. 67 is false, and 68 is false because of 0.1. 69 holds.
So the Adam setting is not the explanation, or not all of it. (3 of 5 against 1 of 5 is no evidence that it helps.)
In both sets every collapse of a working network was seen between steps 400 and 1,200. The learning rate peaks at step 800, at 0.001.

Third set, chosen after seeing the first two and written before running: the original Adam setting, peak learning rate 0.0001 instead of 0.001 (`experiments/stability.sh 7 slow`), noise 0, 0.1, 0.3 and 0.6, five seeds each.
This is closer to what "stable" means mathematically: does the network stay when it takes small steps downhill?

70. Stable at noise 0: 5 of 5 (75%).
71. Stable at 0.1, 5 of 5, and at 0.3, at least 4 of 5 (60%).

**Outcome of 70 and 71 (2026-12-25).** Stable with the small learning rate: 5 of 5 at noise 0, 5 of 5 at 0.1, 5 of 5 at 0.3, 3 of 5 at 0.6 (all 5 solve the task; two miss the strict rule for roles). 70 and 71 hold.
No run at noise 0 to 0.3 was seen below 99% after recovering. The setting was chosen after two other rounds, so all three should be reported together.

## Can every fixed step be a neural network? (`neural_steps.py`)

Written 2026-12-27, before any run. Each by-hand step of the assembled network is replaced by tiny networks, each trained on its own on examples of its own job, then plugged in without further training.
G stays the pre-trained one. Sums, maxima and which entry feeds which are still written by hand.

67. Assembled, it gets all three Betti numbers right on at least 99% of the matched test (80%).
68. It is within 1 point of the hand-coded version on larger surfaces, 41-60 vertices (60%).

**Outcome of 67 and 68 (2026-12-27).** Both hold: 100% on the matched test (3,000 of 3,000) and 299 of 300 at 41-60 vertices, against 300 of 300 by hand. Details in RESULTS.md, section 16.

## A small network on the parts of sections 11-12 (`reuse_small_net.py`)

Written 2026-12-27, before the run. The small-network test of section 14 used the parts of section 13. Here it is run on the 30 parts of the ten solved runs of section 12 (width 32), 12,000 steps, with untrained parts of the same shape as a control.

69. At width 16, the average over the 30 parts is less than 15 points above the raw graph (68%), and far below G (99.6%) (85%).
70. The parts from the first spot (critical points) average higher than those from the two counting spots (60%).

**Outcome of 69 and 70 (2026-12-27).** Both hold. At width 16 the 30 parts average 59%, *below* the raw graph (68%). First-spot parts average 74%, the counting parts 50% and 54%. Details in RESULTS.md, section 14.

## The small-network test on the shared module of section 12 (`reuse_small_net.py --shared`)

Written 2026-12-27, before the run. The author's experiment is the one with a single module used in all three places. The same test as 69, on the shared module of all 20 runs with the fact (widths 32 and 56, usual surfaces and up to 6 pieces).

71. For the solved runs, the average at width 16 is above the raw graph (68%) and far below G (99.6%) (70%).

**Outcome of 71 (2026-12-27).** Holds: the shared module of the five solved runs averages 76% at width 16. Details in RESULTS.md, section 14.

## Longer training of the small network on the shared module (`reuse_small_net_long.py`)

Written 2026-12-27, before the run. Question (the author's): does the shared module encode the counts in a form that is only hard to decode? Width 16 only, 48,000 and 192,000 steps (4 and 16 times as long as before).

72. At 192,000 steps the solved runs' shared module still averages below 90% (90%).
73. It gains less than 5 points over its 12,000-step average of 76% (60%).

**Outcome of 72 and 73 (2026-12-27).** Both hold: 79.0% at 192,000 steps, 3 points above the 12,000-step average. Details in RESULTS.md, section 14.

## One network per box of the diagram (`neural_boxes.py`)

Written 2026-12-27, before the run. Each box of the post's diagram becomes one module with its own weights; "build graph" passes messages along edges and is used for both minima and maxima. Each module is taught its own job from correct answers. The order in which messages are combined is fixed by hand.

74. All three Betti numbers are right on at least 99% of the matched test (75%).
75. On 41-60 vertices they are right on at least 95% (60%).

**Outcome of 74 and 75 (2026-12-27).** Both hold: 100% on the matched test and 99.67% on 41-60 vertices. Details in RESULTS.md, section 17.

## Strict version: general networks, arrows that only pass data (`neural_strict.py`)

Written 2026-12-27, after the two pilots (build graph: 98% at step 5,000 of an unfinished run; lower links: 100%) and before the assembled test. Matched test, 14-24 vertices.

76. Assembled, all three Betti numbers are right on at least 90% of surfaces (80%).
77. On at least 99% (40%).

**Outcome of 76 and 77 (2026-12-27).** Both hold: 99.77% on the matched test. Details in RESULTS.md, section 18.

## The handwired design as one network on the plain transformer's input (`neural_single.py`)

Written 2026-12-27, before any of these runs. Input, training surfaces and test sets are those of the marked plain transformer (section 9). Each box is taught its own job; nothing is trained after assembly.

78. Assembled, all three Betti numbers are right on at least 95% of the 14-40 matched test (65%).
79. On 41-60 vertices it beats the marked plain transformer's 60-67% (75%).
80. A 12-layer marked plain transformer does better than the 6-layer ones (97.8-98.3%) on the 14-40 test (50%).

**Outcome of 78 to 80 (2026-12-28).** All hold. The four single networks score 97.8-99.0% on the 14-40 test and 83.1-88.0% on 41-60; the 12-layer transformer scores 99.2% and 74.6%. Details in RESULTS.md, section 19.

## Built from transformer parts, and a transformer with the same tokens (`neural_compiled.py`, `plain_pairs.py`)

Written 2026-12-29, before these runs.

81. The smallest single network, rewritten with only attention and per-token layers, gives the same three numbers as before on at least 99.9% of the test surfaces, apart from the change of output layer (90%).
82. With the new edge output layer it loses less than 1 point on the 14-40 test (85%).
83. A plain transformer with one token per ordered pair of vertices, trained on the final answers, does better than the 12-layer transformer's 74.6% on 41-60 vertices (50%).

**Outcome of 81 and 82 (2026-12-29).** Both hold: the same answers on all 3,000 test surfaces, and 96.87% against 97.80% on the 14-40 test. Details in RESULTS.md, section 20. 83 is still running.

**Outcome of 83 (2026-12-29).** Fails: the pair-token transformer scores 63.0% on 41-60 vertices (99.73% on 14-40). Details in RESULTS.md, section 20.

## Looking inside the two 12-layer transformers (`plain_probe.py`)

Written 2026-12-30, before the run.

84. The quantities that exist only because of the design (which minimum a vertex's steepest path ends at; which minima a saddle joins) are not clearly more readable in the trained pair-token transformer than in an untrained one (75%).
85. "Are these two vertices in the same piece?" is far more readable in the trained pair-token transformer than in an untrained one (85%).
86. In both transformers no single head matters for H_0 alone or H_2 alone, and at least one head matters mainly for H_1 (60%).

**Outcome of 84 to 86 (2026-12-30).** All hold. 84: steepest-path ends are no more readable after training, and the rise for saddle-joined minima (0.64 to 0.75) is below what distance alone gives (0.78). 85: same piece 0.975 against 0.715. 86: some heads matter mainly for H_1, none mainly for H_0 or H_2. Details in RESULTS.md, section 21.
