# The experiments

*Written by Claude. The [main writeup](README.md) is the author's own account of a few of these.*

## Finding your way around

| if you want | go to |
|---|---|
| the surface experiments: code, results, weights | [morse_homology/](morse_homology/) |
| the earlier project on simplicial complexes | [before_morse/](before_morse/) |
| the machine learning explained from scratch | [five pictures](docs/FIVE_PICTURES.md), [crash course](docs/CRASH_COURSE.md) |

## Where the main writeup simplifies or is unclear

The writeup is informal on purpose. These are the places where a reader could come away with the wrong picture. The first four matter most.

1. **Experiment 2 gave the network more help than "train only D from the final answers".** D was also told during training that an empty graph has no pieces and no loops, started out answering "one piece, no loops" most of the time, and had a small repair so that it could respond to empty graphs at all. The "larger D" and "more pieces" rows differ in size and training data only; all four rows had this help. Without the fact about empty graphs, none of 40 runs (separate or shared submodules) found the intended submodule ([log, §11](morse_homology/RESULTS.md#11-fixed-wiring-nothing-pre-trained-does-forced-reuse-create-the-module-reuse_experimentpy)). Experiment 3 used the same help, the larger D and the training surfaces with more pieces.
2. **The probe table needs its control read with care.** An *untrained* D gets 72%, so most of the step from the raw graph (70%) to the trained D (79%) is what training added. With a wider small network the gap nearly closes (81% trained, 78% untrained, 80% raw, at width 256 with shorter training). The probe reads D's internal vector, the one just before its answer, not its answer. It cannot rule out an encoding that only a larger or deeper network could read. A network of D's kind trained directly on graphs scores 99.7% under the same probe.
3. **"1-dimensional slices" is loose.** The network does not slice the surface into level sets (an earlier plan that did not work). It runs D on the small graph around each vertex (its lower neighbours and the edges between them) to find minima, saddles and maxima. It follows steepest paths to build two more graphs, and runs D on those. H₁ is never computed from a graph: it is H₀ + H₂ − χ.
4. **The surfaces are small and simple.** Each has 1 to 3 pieces (spheres, tori or projective planes, each possibly with one puncture) and 14 to 24 vertices, with homology over Z/2. D only ever sees graphs of at most 10 vertices. "Larger surfaces" means 41 to 60 vertices.

### The setup and the handwired network

- There are several versions of the handwired design. Experiments 2 and 3 use the one that reads triangles and heights, with code between the boxes. The parameter table and the comparison row in the post use the version built from transformer parts, which reads a graph with boundary edges marked ([log, §20](morse_homology/RESULTS.md#20-the-single-network-built-from-transformer-parts-neural_compiledpy)).
- The diagrams leave out two fixed steps: following the steepest paths, and handling boundaries for H₂ (cone off the boundary, then subtract one).
- "Quick to train neural networks for all of those": each box is taught separately from known correct answers, and the two large boxes took hours. Which output feeds which box is still chosen by hand. It is not a standard transformer: it needs fixed attention masks, each layer updates only some tokens, and each box has its own part of the token.

### Experiment 1

- The transformer pictures are schematic. The real ones had 4, 6 or 12 layers, with one vector per vertex or per pair of vertices.
- "1/K_v" means one over the *number of vertices* in v's piece. The network does not carry it exactly: by the third of six layers, a linear readout explains 84 to 87% of its variation (untrained: about 0%).
- "Ablation" here is not a projection: a part's output is replaced by its average over many inputs.
- The findings about the inside of the transformer are from the 6-layer ones; the 12-layer ones were examined more briefly (experiment 21), with no sign of the design.
- The part that matters for H₁ is one attention head, and only in three of four trained copies. The fourth does without it. All four also rely on first-layer parts that every answer needs, and H₁ is the easiest answer to break. What the head computes is unknown.

### Experiment 2

- "Solved" means all three numbers right on at least 99% of test surfaces. "Average score" is the share of test surfaces with all three right, averaged over five runs.
- "Smaller" and "larger" D have 23,088 and 64,560 parameters. "More pieces" means half of the training surfaces have 1 to 6 pieces; the test surfaces still have 1 to 3.
- "D alone" is tested on random graphs of 5 to 10 vertices. Inside the network, D's loop answer is only trained where it finds critical points, and there a graph never has more than one loop.
- The information could be "jumbled" in D's outputs or internal vector; the writeup says "weights".

### Experiment 3

- The penalty is not part of the loss that trains the submodules. The choice of submodule for each spot is learned by trial and error, the penalty only lowers the reward for choices that use more distinct submodules, and the choices are frozen halfway through training.
- Why spots 2 and 3 end up sharing is a plausible explanation (they do the same job), not something tested.
- The higher scores than Experiment 2 mostly go with being able to give spot 1 its own submodule. When the large penalty forced one submodule everywhere, 12 of 20 runs were solved. The two experiments were not designed to be compared.

## Summaries

Each summary links to the full log, which has the tables, the limits and the commands to reproduce.
"Solved" means at least 99% of test surfaces (or graphs) with every answer right. H₀, H₁ and H₂ count pieces, loops and enclosed cavities.

| # | experiment | in the writeup | one-line result |
|---|---|---|---|
| [1](#1-graphs-how-big-must-the-network-be) | graphs: how big must the network be? | | small transformers learn it, but counting shortcuts are easy to miss |
| [2](#2-all-degrees-of-homology-dimension-up-to-5) | all degrees of homology, dimension up to 5 | | with counting ruled out, barely above a coin toss |
| [3](#3-connectivity-and-cycles-by-network-and-graph-size) | connectivity and cycles, by network and graph size | | solved on 8 vertices, chance by 24 |
| [4](#4-a-surface-network-built-from-one-graph-module) | a surface network built from one graph module | handwired setup | 99.97% |
| [5](#5-the-same-network-on-plain-graphs) | the same network on plain graphs | | carries over to larger surfaces |
| [6](#6-learning-the-wiring) | learning the wiring | | works in stages, 85% on average |
| [7](#7-a-larger-menu-of-wirings) | a larger menu of wirings | | learning beats random search |
| [8](#8-plain-transformers) | plain transformers | Experiment 1 | stall well short |
| [9](#9-marking-the-boundary) | marking the boundary | Experiment 1 | about 98%, much worse on larger surfaces |
| [10](#10-looking-inside-the-plain-transformers) | looking inside them | Experiment 1 | a counting signal, not our modules |
| [11](#11-blank-modules-in-a-fixed-wiring) | blank modules in a fixed wiring | Experiment 2 | no run finds the designed roles |
| [12](#12-one-small-hint) | one small hint | Experiment 2 | 10 of 10 solved, roles only sometimes |
| [13](#13-choosing-which-module-goes-where) | choosing modules, and wiring too | Experiment 3 | modules get reused; wiring and parts together fail |
| [14](#14-is-there-a-graph-module-hiding-inside) | is there a graph module hiding inside? | Experiment 2 | no |
| [15](#15-is-the-designed-network-stable) | is the designed network stable? | | yes, with small training steps |
| [16](#16-can-every-fixed-step-be-a-neural-network) | can every fixed step be a neural network? | | yes, though the wiring is still by hand |
| [17](#17-one-network-per-box) | one network per box of the diagram | handwired setup | yes, with architectures that follow the algorithm |
| [18](#18-general-networks-in-the-boxes) | general networks in the boxes | | 99.77% on small surfaces, about 1.07 million parameters |
| [19](#19-the-design-as-one-network) | the design as one network, on the transformer's input | | 98-99%, smaller than the deeper transformer |
| [20](#20-built-from-transformer-parts) | the design built from transformer parts, and a transformer with the same kind of tokens | | the plain one wins on trained sizes, not on larger ones |
| [21](#21-looking-inside-the-12-layer-transformers) | is the design inside the 12-layer transformers? | Experiment 1 | no sign of it |

## Before Morse theory

Code and full log: [before_morse/](before_morse/), [RESULTS.md](before_morse/RESULTS.md). The input is a list of the simplices of a complex.

### 1. Graphs: how big must the network be?
*Is a graph a forest, disconnected, or does it have a cycle?* A first success was fake: looking up vertex and edge counts did as well as the network. With test data rebalanced against counts (lookup: 67%), balanced accuracy rises with size, up to 95% at about 18,000 parameters. More depth did not help at about 5,000 parameters. Script: `sweep.py`. [Full log](before_morse/RESULTS.md#1-graphs-3-classes-size-sweep-sweeppy).

### 2. All degrees of homology, dimension up to 5
*Which of H₀ to H₅ are nonzero?* On ordinary data a model scored 94.5%, as did a method that only counts. On test sets where counting gives exactly 50%, models of every size tried scored 52-53%. Script: `hd_sweep.py`. [Full log](before_morse/RESULTS.md#2-all-degrees-of-nonzero-homology-dim--5-hd_sweeppy).

### 3. Connectivity and cycles, by network and graph size
*Is the graph connected? Does it have a cycle?* Tested on pairs of graphs with equal counts. Both are solved at 8 vertices and near chance at 24. A likely reason is that two layers cannot pass information far enough; the depth test that would check this was not run. Script: `graph_zoo.py`. [Full log](before_morse/RESULTS.md#3-connectivity-and-cycles-algzoo-style-heatmap-graph_zoopy).

## Surfaces and Morse theory

Code and full log: [morse_homology/](morse_homology/), [RESULTS.md](morse_homology/RESULTS.md). Predictions written before most runs: [HYPOTHESES.md](morse_homology/HYPOTHESES.md).

### 4. A surface network built from one graph module
A small network G is trained only on random graphs to count pieces and loops (99.6% right). Three copies, joined by fixed steps from Morse theory, get **99.97%** on 3,000 surfaces without any training on surfaces. Networks of the same shape trained from random weights reached 50-63%. [Full log](morse_homology/RESULTS.md#4-a-homology-network-built-from-copies-of-a-graph-module-morse_experimentpy).

### 5. The same network on plain graphs
The input is only a graph (every triangle filled in), and distance from a vertex serves as the height. It gets 100% at 14-40 vertices and 99.75% at 41-60. Graphs too big for G's 10 input slots are left out. Script: `flag_experiment.py`. [Full log](morse_homology/RESULTS.md#5-surfaces-as-plain-graphs-distance-as-the-morse-function-flag_experimentpy).

### 6. Learning the wiring
G is frozen and the connections are chosen from a menu by trial and error. Learning H₀ and H₂ first, then H₁, gets 85% on average, and 2 of 10 runs reach 98% or more. Learning everything at once gets 54%. The best wiring on the menu gets 100%. Script: `wiring_experiment.py`. [Full log](morse_homology/RESULTS.md#6-can-the-wiring-be-learned-morse_modelwiringpy-wiring_experimentpy).

### 7. A larger menu of wirings
With too many wirings to try them all, learning gets 67% on average and random search 41%. No run reaches 95%. Script: `vague_experiment.py`. [Full log](morse_homology/RESULTS.md#7-a-vaguer-menu-learning-against-random-search-morse_modelwiring_vaguepy-vague_experimentpy).

### 8. Plain transformers
One ordinary transformer, nothing built in, trained on the three final numbers. Short runs reach 55-59%. A much longer run stalls near 75% on the test set. Also teaching it G's task did not help. Script: `plain_transformer.py`, `plain_long.py`. [Full log](morse_homology/RESULTS.md#8-plain-transformers-plain_transformerpy-longer-runs-in-plain_longpy).

### 9. Marking the boundary
Each edge is labelled as lying in one triangle or two. This adds no information, but the transformer now reaches **97.8-98.3%** (5 runs). On surfaces larger than in training it gets 60-67%. Script: `plain_long.py --input marked`. [Full log](morse_homology/RESULTS.md#9-the-plain-transformer-solves-it-once-boundary-edges-are-visible-plain_longpy---input-marked).

### 10. Looking inside the plain transformers
Switching off attention heads shows that all three answers rely on the first layer. In 3 of 4 fresh networks one second-layer head matters mostly for H₁; we had predicted this for all of them. Each vertex carries roughly 1/(size of its piece), which adds up to the number of pieces. Pushing this signal changes the answer, so it is at least partly used. The same kind of signal can be read for H₂ (used) and H₁ (unclear: it can't be told apart from the number of neighbours). Scripts: `plain_heads.py`, `plain_shares.py`, `plain_shares_use.py` and others. [Full log](morse_homology/RESULTS.md#10-is-there-modular-structure-inside-plain_inspectpy-plain_maskspy-plain_headspy-plain_h1_headspy-plain_replicatepy-plain_steerpy-plain_sharespy-plain_shares_usepy).

### 11. Blank modules in a fixed wiring
The wiring of experiment 4 is fixed and the modules start random, either three separate ones or one shared. No run of 40 learns the designed roles. In the usual version none recognizes a minimum, which looks at an empty graph. One run solves the task anyway, using a faint signal of its own. Script: `reuse_experiment.py`. [Full log](morse_homology/RESULTS.md#11-fixed-wiring-nothing-pre-trained-does-forced-reuse-create-the-module-reuse_experimentpy).

### 12. One small hint
G is also told that the empty graph has 0 pieces and 0 loops, and critical points are made rare at the start. Three separate modules then solve the task in **10 of 10 runs** (1 of 5 without the fact), but in only 5 of the 10 do the parts take the designed roles. One shared module does worse until its three jobs see answers of a similar size; then 4 of 5 wider runs solve it. Script: `reuse_experiment.py --fact`. [Full log](morse_homology/RESULTS.md#12-one-small-fact-and-why-reuse-needs-a-matching-range-reuse_experimentpy---fact).

### 13. Choosing which module goes where
Three blank modules, three places; the network chooses. Over 20 runs each:

| price per module used | one module everywhere | two modules | solved |
|---|---|---|---|
| none | 3 | 17 | 20 |
| 0.05 | 13 | 7 | 17 |
| 0.2 | 20 | 0 | 12 |

With two modules, the two counting jobs always share one. When the wiring must also be learned, 0 of 5 runs solve it: all find the same shortcut for H₂ that is valid by itself and spoils H₁. Scripts: `selfwire_experiment.py`, `selfwire_inspect.py`. [Full log](morse_homology/RESULTS.md#13-can-the-network-find-the-wiring-and-the-parts-together-selfwire_experimentpy).

### 14. Is there a graph module hiding inside?
The modules learned in 12 and 13 are taken out and tested on random graphs. They get 13-45% (on average, by role), against 99.6% for G. A small network added on top of one helps only a little over the raw graph (76% against 68% at the smallest size, both for the shared module of 12 and for modules from 13). For modules from 12, the critical-point ones help a little (74%) and the counting ones do worse than the raw graph (50-54%). Scripts: `selfwire_as_g.py`, `reuse_as_g.py`, `selfwire_small_net.py`, `reuse_small_net.py`. [Full log](morse_homology/RESULTS.md#14-did-any-of-the-learned-modules-become-g-selfwire_as_gpy-reuse_as_gpy-selfwire_one_partpy-selfwire_decodepy-selfwire_small_netpy-reuse_small_netpy-reuse_small_net_longpy).

### 15. Is the designed network stable?
Noise is added to every weight of the working network, which is then retrained on the final answers. With small training steps, 15 of 15 runs return with every part in its old role, at noise levels that leave almost nothing right before retraining. With the usual larger steps even 4 of 5 undisturbed networks fell apart. This was the third of three rounds, chosen after seeing the first two. Script: `stability_experiment.py`. [Full log](morse_homology/RESULTS.md#15-is-the-assembled-network-a-stable-solution-stability_experimentpy).

### 16. Can every fixed step be a neural network?
In experiment 4 only G is learned. Here each operation in the other steps is done by a tiny network trained on that operation alone (18,023 parameters in all), then plugged in. It gets 100% on the 3,000 test surfaces and 299 of 300 at 41-60 vertices. Which value feeds which network, and where sums and maxima are taken, is still written by hand. Script: `neural_steps.py`. [Full log](morse_homology/RESULTS.md#16-can-every-fixed-step-be-a-neural-network-neural_stepspy).

### 17. One network per box
Each box of the diagram becomes one module with its own weights (47,971 parameters in all). The results match section 16. The architectures, such as how "build graph" passes messages along edges, were designed by hand to follow the algorithm, so this is packaging more than learning. Script: `neural_boxes.py`. [Full log](morse_homology/RESULTS.md#17-one-network-per-box-of-the-diagram-neural_boxespy).

### 18. General networks in the boxes
The boxes that build graphs are now ordinary transformers with no step of the algorithm built in, each taught the correct output of its own box, and the arrows only pass data on. Assembled, they get all three numbers right on **99.77%** of the 3,000 test surfaces (by hand: 99.97%). It costs about 1.07 million parameters, against 48,000 for experiment 17, and only accepts surfaces up to 25 points. Scripts: `neural_strict.py`, `neural_strict_assemble.py`. [Full log](morse_homology/RESULTS.md#18-general-networks-in-the-boxes-arrows-that-only-pass-data-neural_strictpy-neural_strict_assemblepy).

### 19. The design as one network
The boxes are wired into a single network with the same input as the plain transformer and tested on the same surfaces. Each box is still taught its own job.

| network | parameters | 14-40 vertices | 41-60 vertices |
|---|---|---|---|
| single network, smallest | 365,007 | 97.8% | 83.1% |
| single network, larger links box | 460,159 | 98.8% | 85.6% |
| single network, larger graph box | 593,031 | 98.0% | 85.4% |
| single network, both larger | 688,183 | 99.0% | 88.0% |
| plain transformer, 6 layers, marked (5 runs, experiment 9) | about 900,000 | 97.8-98.3% | 60-67% |
| plain transformer, 12 layers, marked (1 run) | 1,699,278 | 99.2% | 74.6% |
| best wiring on the menu, exact code around G (experiment 6) | | 100% | 99.7% |

Script: `neural_single.py`. [Full log](morse_homology/RESULTS.md#19-the-handwired-design-as-one-network-on-the-plain-transformers-input-neural_singlepy).

### 20. Built from transformer parts
The smallest network of 19 is rewritten so that everything between the input tokens and the answers is attention or a layer applied to one token, with fixed masks. It gives the same answers as the code version on all 3,000 test surfaces, after one output layer was replaced. A plain transformer with one token per pair of vertices is then trained on the final answers.

| network | trained on | parameters | 14-40 vertices | 41-60 vertices |
|---|---|---|---|---|
| the design, built from transformer parts | each box's own answers | 432,207 | 96.9% | 81.6% |
| plain transformer, one token per vertex pair, 12 layers | final answers | 824,350 | 99.7% | 63.0% |
| plain transformer, one token per vertex, 12 layers | final answers | 1,699,278 | 99.2% | 74.6% |

The converted design needs hand-chosen masks, updates only some tokens in each layer and keeps the boxes in separate parts of each token, so it is not a standard transformer. Scripts: `neural_compiled.py`, `plain_pairs.py`. [Full log](morse_homology/RESULTS.md#20-the-single-network-built-from-transformer-parts-neural_compiledpy).

### 21. Looking inside the 12-layer transformers
Simple readouts find no sign of the design: which minimum a steepest path ends at is no more readable than in an untrained network, and which minima a saddle joins is predicted better by distance alone. Training does add connectivity and, at each vertex, its share of the three numbers. A few heads matter mainly for H₁; none mainly for H₀ or H₂. A linear readout cannot rule out a more scrambled form. Script: `plain_probe.py`. [Full log](morse_homology/RESULTS.md#21-looking-inside-the-two-12-layer-transformers-plain_probepy).

## Running the code

From the top folder:

```bash
python3 -m venv .venv
.venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch
.venv/bin/pip install numpy pytest matplotlib
(cd before_morse && ../.venv/bin/python -m pytest)
(cd morse_homology && ../.venv/bin/python -m pytest)
```

Run each script from inside its own folder. `morse_homology` imports some code from `before_morse`, so keep the two side by side.

Trained weights are included but datasets are not, so a script that reads `data/` needs it generated first. For the analyses of the plain transformers, in `morse_homology/`:

```bash
../.venv/bin/python wiring_experiment.py data
../.venv/bin/python plain_transformer.py data
```

## What is and is not included

| | where |
|---|---|
| results and training logs | `*/sweeps/` |
| trained weights | `*/runs/` |
| datasets (over 1 GB) | not included; the scripts regenerate them |
| large training checkpoints | not included |
| diagrams, and the scripts that draw them | `figures/` |
