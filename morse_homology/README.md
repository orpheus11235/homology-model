# Homology of surfaces, built from parts

New to machine learning? Start with the [crash course](../docs/CRASH_COURSE.md), or the short version in [five pictures](../docs/FIVE_PICTURES.md#machine-learning-in-five-pictures).

The newest experiment builds a network for the homology of surfaces out of **copies of one small
graph module**, using Morse theory, then asks whether ordinary training finds the same structure.

**The topology.** Give every vertex of a triangulated surface a different height. Moving upwards, the topology changes only at critical
points, and each kind can be recognized from the *lower link*: the lower neighbours of a vertex and the edges between them.

![Minimum, ordinary vertex, saddle and maximum, recognized by the lower link](figures/critical_points.svg)

So every question becomes one about small graphs: how many components, and is there a loop? That is the job of one small trained network,
the module **G**: it takes a graph and returns the ranks of its H_0 and H_1. The large network is a composition scheme, much as
in an operad: G is the one learned operation, plugged in three times, and the plumbing between is fixed.

![Surface to G to critical points to two graphs to G to H_0 and H_2, then H_1 from the Euler characteristic](figures/assembled_network.svg)

**The question.** Do networks trained as one block end up with parts like these?

![Our design, no structure, and what we found](figures/three_structures.svg)

**Findings**

- Three copies of a 23k-parameter module, trained only on random graphs and joined by fixed
  routing, get all Betti numbers right on **99.97%** of 3,000 count-matched test surfaces.
- Given only a graph's adjacency matrix (every triangle filled in), the same network gets 100% at
  14-40 vertices and 99.75% at 41-60. Graphs too big for the module's 10 slots are left out.
- The same architecture trained from random weights reached 52% and 50% (two seeds, 8,000 steps).
  Guessing from face counts gets 46%. It did not find the designed roles. (A handicap in these runs, and what fixes it, is in sections 11 and 12 of the results.)

- With the modules frozen and the connections learned from a menu, learning in stages gets 85% on
  average (2 of 10 seeds reach 99%), against 54% when everything is learned at once and 100% for
  the best wiring.

- A plain transformer trained only on the final answers stalls at 78% when given neighbour lists, but reaches 98%
  in 10,000 steps when boundary edges are marked. On surfaces larger than it was trained on it gets only 60-65%.
- Inside four such networks, all three Betti numbers rely on heads of the first layer. Three of the four also have one
  second-layer head that matters mainly for H_1; the fourth has none, although we had predicted one in every copy.
- All four carry, at each vertex, roughly one over the size of its piece. Added up, that counts the pieces: a method we did
  not design. So training does produce some structure, but not our modules, and not the same parts every time.

- With the wiring fixed and nothing pre-trained, the parts do not form: only 1 of 5 runs with three separate modules and a helpful start solves the task, and in a way of its own.
- Add a start where critical points are rare and **one fact** (the empty graph has no components and no loops), and three separate modules solve it in **10 runs of 10**, half of them in the roles we designed.
- One module used in all three places fails at first, because counting pieces never shows it more than 3 components while finding critical points needs more.
  Train on surfaces with more pieces and 4 of 5 wider runs solve it. **Reuse works when the jobs of the shared part cover the same range.**
- Offered three blank modules, networks *choose* to share. **With no pressure at all, 17 of 20 use one module for both counting jobs** and another for finding critical points; the other 3 use one everywhere.
  A price on each module pushes this further: one module everywhere in 13 of 20 with a small price, and 20 of 20 with a larger one.
  Reuse has a cost: 12 of 20 solve the task at the larger price, against 20 of 20 without one, and every failure uses a single module.
- The design we built is a **stable** solution, though training rarely finds it: disturb every weight until almost nothing is right, train gently on the final answers, and all parts return to their jobs (15 of 15 runs). With larger steps even the undisturbed network often falls apart.
- When the wiring must be learned at the same time, 0 of 5 succeed. All five find the same valid shortcut for H_2, and it ruins the count that H_1 needs.

![Accuracy of every run, by what it was given](figures/one_fact_runs.svg)

**All approaches on the same test surfaces.** Blue is the size used for training, orange is larger surfaces. The best network
built from copies of G works just as well on larger surfaces, and imperfect wirings lose some accuracy. Even the best transformers lose
about a third of their score.

![Accuracy of each approach at the usual size and on larger surfaces](figures/scoreboard.svg)

(The two "learned wiring" rows are averages over 10 attempts. "Short training" is the largest transformer of section 8; it scored 9-11% on
larger surfaces, drawn at 10.)

Read [HYPOTHESES.md](HYPOTHESES.md) (question, predictions, related work) and
[RESULTS.md, sections 4 to 15](RESULTS.md) (one-paragraph summaries: [EXPERIMENTS.md](../EXPERIMENTS.md)). To reproduce (the trained weights are in `runs/`):

```bash
python morse_experiment.py data                       # about 20 s on 6 cores
python morse_experiment.py run --mode assembled --g runs/morse_g_d32_L2_s0.pt
python morse_compare.py                               # what each part of each network does
python flag_experiment.py data && python flag_experiment.py eval   # plain-graph version
python reuse_experiment.py run --weights separate --start rare --empty --fact   # parts from scratch, about 15 minutes
python experiments/level_set_check.py                 # why level sets alone are not enough
python experiments/interface_bug.py                   # why the first assembly scored 37%
```

Run the commands from this folder. Shared code (exact homology, generators) is imported from `../before_morse`.
