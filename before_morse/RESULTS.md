# Experiment log

All runs were on a laptop CPU (12 cores, torch 2.16 CPU build, Python 3.14), December 2026.
Every model is the set transformer in `homology_model/model.py`:
- no positional encoding;
- one token per maximal simplex, encoded as the 0/1 indicator vector of its vertices;
- a CLS token, pre-norm encoder layers, and feed-forward width equal to 2 × the hidden size.

Accuracies are **balanced accuracy** (the mean of the true-positive and true-negative rates, or per-class recall for multi-class tasks), so a constant answer scores 1/#classes. Test complexes never appear in the training set.

The theme of the whole log is that **counting shortcuts are everywhere**. Several "successes" turned out to be the model reading off the f-vector or similar counts. Each experiment below says how that was ruled out.

---

New to machine learning? Start with the [crash course](../docs/CRASH_COURSE.md), or the short version in [five pictures](../docs/FIVE_PICTURES.md#machine-learning-in-five-pictures).

Why counting is a shortcut, in the smallest example:

![Equal counts, different homology](figures/same_counts.svg)

## 1. Graphs, 3 classes, size sweep (`sweep.py`)

**Task.** Graphs on ≤ n vertices, classified as acyclic (a tree), "top H̃_0" (a disconnected forest) or "top H̃_1" (has a cycle).

**First attempt (n = 6, f-vector balancing).** A model of about 10k parameters reached 0.97 balanced accuracy. But a lookup table on (#vertices, #isolated vertices, #edges) also reached **0.966**, so the score meant nothing. Those results are kept in `sweeps/graph_n6_fvector_L2.jsonl`.

**Fix.** Use n = 8 and rebalance on the full count key: the f-vector plus the number of maximal simplices in each dimension. On this data the lookup baseline is 0.667 (`--balance counts`).

**Results** (2 layers, n = 8, 16.5k unseen test graphs; `sweeps/graph_n8_counts_L2.{jsonl,png}`):

| params | 141 | 258 | 407 | 801 | 1323 | 2751 | 4691 | 7143 | 10107 | 17571 |
|---|---|---|---|---|---|---|---|---|---|---|
| balanced acc | 0.33 (constant) | 0.53 | 0.61 | 0.66 | 0.71 | 0.79 | 0.83 | 0.90 | 0.91 | 0.95 |

**How to read the plot.** Each dot is one trained network. Further right means more adjustable numbers; higher means more often right. The dotted
line is what pure counting achieves, so only the part above it can be topology.

![Accuracy against network size](sweeps/graph_n8_counts_L2.png)

- Accuracy rises smoothly, roughly linearly in log(params). The only jump is at the very bottom, where the smallest model gets stuck on a constant answer.
- **Depth at about 5k parameters** (`graph_n8_counts_L{1,2,3,4,6}`): 1 layer 0.79, 2 layers 0.81–0.83, 3 layers 0.79–0.81, 4 layers 0.79, 6 layers 0.70–0.76. Extra depth did not help. Training accuracy was about 0.85, so these models were undertrained.

## 2. All degrees of nonzero homology, dim ≤ 5 (`hd_sweep.py`)

**Task.** Complexes on ≤ 12 vertices of dimension ≤ 5. Output 6 bits, one for each k = 0…5, saying whether H̃_k(K; Z/2) ≠ 0.

The data comes from `homology_model/hd_generators.py`:
- **Building blocks:** spheres, stellar subdivisions, skeleta, Linial–Meshulam complexes and clique complexes.
- **Operations:** joins, joins with S^d (which shift degree), suspensions, cones, wedges, unions, punctures and perturbations.
- **Swap moves:** delete one maximal d-simplex and add another, leaving the f-vector and the maximal-simplex counts unchanged.
- **Carried variants:** these swaps are carried through joins and the other operations, so complexes with identical counts can still differ in H̃_k for high k.

**The shortcut problem.** An MLP that sees only the counts (f-vector, maximal counts and χ̃) scored:
- 0.987 mean balanced accuracy on the first dataset;
- 0.951 after f-vector-preserving swaps were added;
- 0.896 once the swaps also preserved maximal-simplex counts;
- 0.886 with variants carried through joins;
- 0.944 on the final dataset.

**Fix: the count-matched test sets E_k.** For each degree k, E_k is built from groups of test complexes that share exact counts and contain both values of bit k. Within each group positives and negatives are balanced, so **any function of the counts scores exactly 0.5** on E_k. The counts-only MLP scored 0.496–0.501 there, as expected. The headline metric is the mean over k of balanced accuracy on E_k.

**Run A: ordinary training data.** This was stopped after one model; the result is in `sweeps/hd_unmatched_partial.jsonl`. The model (width 48, 4 layers, 77k parameters) scored 0.945 on the full test set, the same as the counts-only MLP, and **0.537** on E_k. Per degree that was [0.61, 0.60, 0.51, 0.50, 0.50, 0.50]. It had learned to count.

**Run B: matched training** (`data/hd_m.pt`, `sweeps/hd_matched.{jsonl,png}`, `hd_matched_per_degree.png`):
- **Training data:** count-matched sets M_k drawn from 900k fresh families, about 189k complexes in all. The loss on bit k is applied only to complexes in M_k.
- **Models:** widths 8, 16, 32 and 64, with 1–4 layers, 40 epochs, 3 seeds.

Mean of 3 seeds, E_k mean balanced accuracy:

| width (≈params) | 1 layer | 2 layers | 3 layers | 4 layers |
|---|---|---|---|---|
| 8 (0.8–2.6k) | 0.521 | 0.523 | 0.520 | 0.525 |
| 16 (2.6–9k) | 0.521 | 0.528 | 0.527 | 0.529 |
| 32 (9–35k) | 0.522 | 0.532 | 0.533 | 0.531 |
| 64 (35–135k) | 0.522 | 0.526 | 0.523 | 0.520 |

**How to read the plot.** On the left, every curve hugs the 0.5 line, which is a coin toss: no size or depth helped once counting was ruled out.
On the right, the dotted line at the top is a method that only counts, on ordinary test data.

![Accuracy on count-matched sets is flat near one half](sweeps/hd_matched.png)

- The curve is **flat, only a few points above chance**.
- 2–4 layers beat 1 layer by about 0.01 at every width.
- H̃_0 is the easiest degree (0.55–0.59) and H̃_2 the hardest (0.50–0.52).
- Training accuracy on M_k is also only about 0.54, so the models are **underfitting**, not overfitting. The 64-wide models were still improving at epoch 40.

**Conclusion.** Once counts give nothing away, this architecture and training budget cannot learn the task. The difference between two matched complexes is a single swap, and whether that swap changes homology depends on the whole complex.

## 3. Connectivity and cycles, AlgZoo-style heatmap (`graph_zoo.py`)

This experiment is modeled on the AlgZoo heatmaps (github.com/alignment-research-center/alg-zoo): accuracy plotted as a grid of hidden size against problem size.

**Two binary tasks on graphs with exactly n vertices:** "is G connected?" and "does G have a cycle?". Each token is an edge (2-hot) or an isolated vertex (1-hot).

**Count matching by construction.** Every example comes in a pair (positive, negative) with the same numbers of vertices, edges and isolated vertices. The two graphs are one *edge move* apart: delete one edge, add another.
- Connected task: start with C = spanning tree + extra edges. D = C − bridge + an edge inside one side, which has 2 components. C′ = D − a cycle edge + an edge across. The pair is (C′, D).
- Cycle task: start with a forest F. G = F − an edge + an edge closing a cycle. F′ = G − a cycle edge + an edge across. The pair is (G, F′).

Labels are checked with union-find.

**Held-out test graphs.** Test graphs come from a fixed slice of graph space: labelled graphs with `hash % 8 == 0`. Training never sees that slice. The test set is balanced within each (#edges, #isolated) group, 6000 graphs per cell. n = 6 was dropped because only about 80 distinct test graphs exist at that size.

**Extra baseline.** An MLP on the sorted degree sequence plus the counts. It catches local leakage the counts miss, and scores 0.54–0.59.

**Run** (`sweeps/graph_zoo.jsonl`, `graph_zoo_L2.png`, `graph_zoo_log.txt`):
- 2 layers, 100k training graphs per cell, 20 epochs, lr 3e-3;
- 2 seeds, best of seeds shown (AlgZoo uses best of 5);
- took about 2 hours.

Best of 2 seeds, balanced accuracy (%) on count-matched held-out pairs:

| width (params) | conn n=8 | 12 | 16 | 24 | 32 | cycle n=8 | 12 | 16 | 24 | 32 |
|---|---|---|---|---|---|---|---|---|---|---|
| 64 (~68k) | 99.7 | 78.7 | 55.9 | 50.6 | 50.2 | 100.0 | 50.7 | 50.8 | 49.2 | 51.4 |
| 32 (~18k) | 99.6 | 71.7 | 60.1 | 51.8 | 50.3 | 98.6 | 66.0 | 58.8 | 51.2 | 49.9 |
| 16 (~5k) | 80.0 | 62.3 | 53.5 | 51.0 | 51.3 | 85.9 | 62.9 | 53.3 | 51.1 | 50.8 |
| 8 (~1.4k) | 59.8 | 54.6 | 52.6 | 50.5 | 51.2 | 63.2 | 55.6 | 51.8 | 50.7 | 51.1 |
| 4 (~450) | 56.4 | 53.6 | 50.9 | 50.6 | 50.1 | 57.0 | 52.2 | 50.7 | 50.3 | 50.2 |
| degree-seq MLP | 58.6 | 59.1 | 58.3 | 57.7 | 56.3 | 54.0 | 56.1 | 54.8 | 56.1 | 55.6 |

**How to read the plot.** Each square is one network size (row) on one graph size (column). Red is solved, grey is a coin toss.

![Heatmap of accuracy by network width and graph size](sweeps/graph_zoo_L2.png)

- **There is a clear frontier.** Both tasks are solved at n = 8 from width 32 up. Accuracy falls quickly with n and is at chance by n = 24, below the degree baseline.
- **Underfitting again.** Training accuracy is within about 1–4 points of test accuracy everywhere.
- **Explanation via depth.** Each attention layer can at best *double* how far information has travelled along the graph. An edge that holds the vertex set it can reach can merge sets with overlapping edges. So reach is about 2^L hops after L layers, and about log₂ n layers are needed. The Sanford–Hsu–Telgarsky (2024) result is that log depth is necessary and sufficient for connectivity. Two layers reach about 4 hops, enough for n = 8 but not for n ≥ 16 (random trees at n = 24 have diameter around 8–10). Width also matters, because a token has to hold a vertex set.

![Each layer can at best double how far a vertex sees](figures/layers_double_reach.svg)

- **Training problems.** Width 64 is unstable across seeds: 78.7 vs 56.6 at connected n = 12, and only 50.7 at cycle n = 12. The flat learning rate is probably too high for wide models; AlgZoo scales it by 1/√hidden.
- Model weights from this run were not saved, only the metrics.

## Next steps

1. **Depth sweep for the graph tasks** (proposed, not run).
   - 1, 2, 4 and 8 layers at widths 16 and 32;
   - n = 8, 12, 16 and 24;
   - learning rate scaled by 1/√width, 3 seeds;
   - about 3–4 hours.

   This tests directly whether depth around log₂ n makes the larger columns learnable.
2. **Better inputs for higher homology.** Message passing on the face poset or Hasse diagram, so the model sees the boundary maps directly instead of only the maximal simplices.
3. **Interpretability of the solved models** (n = 8, width 32): check whether attention tracks components.

## Files

| what | where |
|---|---|
| exact Z/2 homology, families | `homology_model/complexes.py`, `generators.py` (also used by the Morse experiments) |
| dim ≤ 5 generators and swap moves | `homology_model/hd_generators.py`, `hd_dataset.py` |
| experiment scripts | `train.py`, `sweep.py` (§1), `hd_sweep.py` (§2), `graph_zoo.py` (§3) |
| results (one JSON line per model) and plots | `sweeps/` |
| cached datasets, model weights (§1, §2) | `data/`, `runs/` (neither is kept in git) |
| tests | `tests/` |

Sections 4 to 10 (Morse homology) are in [../morse_homology/RESULTS.md](../morse_homology/RESULTS.md).

Reproduce §3:
`python graph_zoo.py data --sizes 8 12 16 24 32 --train-pairs 50000 --test-pairs 3000`, then
`python graph_zoo.py run --sizes 8 12 16 24 32 --widths 4 8 16 32 64 --seeds 0 1 --epochs 20`.
