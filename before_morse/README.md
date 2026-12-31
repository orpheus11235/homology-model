# The original project: the top degree of nonzero homology

Train small transformers to read a finite simplicial complex and output the
**highest degree in which it has nonzero reduced homology over Z/2**.

**Experiment log and results so far: see [RESULTS.md](RESULTS.md).** It covers the graph size sweep, the dim ≤ 5
multi-degree experiment and the AlgZoo-style connectivity and cycle heatmaps.

New to machine learning? Start with the [crash course](../docs/CRASH_COURSE.md), or the short version in [five pictures](../docs/FIVE_PICTURES.md#machine-learning-in-five-pictures).

## Task

- **Input:** the maximal simplices of a complex on at most `n` vertices (labels
  `0..n-1`), as an unordered set. Each simplex is one token, encoded as the 0/1
  indicator vector of its vertices.
- **Output:** a class. `acyclic` means all reduced homology vanishes (e.g. a
  point, a cone or a disk). `top H_k` means H̃_k ≠ 0 and H̃_j = 0 for j > k.
- **Choices:** Z/2 coefficients keep the labels as ranks of 0/1 matrices.
  Reduced homology keeps "contractible" separate from "has only H_0". Note that
  ℝP² counts as `top H_2` over Z/2, while over ℤ it would be `top H_1`.

![A complex is written as one 0/1 row per maximal simplex](figures/complex_to_rows.svg)

Labels are computed exactly by Gaussian elimination on bitmasks
(`homology_model/complexes.py`).

## Avoiding shortcuts

![Equal counts, different homology](figures/same_counts.svg)

Naive random complexes let a model score well without learning any topology.
For random clique complexes, homology concentrates in one degree set by the
edge density (Kahle), and the f-vector and Euler characteristic often decide
the answer. This project counters that in two ways:

1. **A mixture of families** (`homology_model/generators.py`), chosen so that
   complexes of the same size can have different answers:
   - random triangulated spheres (built by stellar subdivisions and edge flips);
   - disks (punctured spheres);
   - the 7-vertex torus and the 6-vertex ℝP²;
   - Möbius bands and punctured tori, which are 2-dimensional but have `top H_1`;
   - cones and suspensions of graphs;
   - wedges and disjoint unions;
   - Linial–Meshulam complexes and random junk.
2. **Rebalancing by f-vector** (`homology_model/dataset.py`). Within each
   f-vector bucket every label is downsampled to the same count, and buckets
   with only one label are dropped.

`train.py` prints the accuracy of the best **f-vector-only predictor** (the
majority label per f-vector). A model has to clearly beat that baseline before
we can credit it with learning anything topological. `train.py` also removes
from the test set any complex that appears in the training set.

## Setup

```bash
# from this folder; the environment itself lives one level up
python3 -m venv ../.venv
../.venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch
../.venv/bin/pip install numpy pytest matplotlib
../.venv/bin/python -m pytest        # checks Betti numbers of S^n, T², ℝP², disks, ...
```

## Stages

```bash
../.venv/bin/python train.py --stage graph       # 1-complexes on <= 6 vertices
../.venv/bin/python train.py --stage complex2    # 2-complexes on <= 8 vertices
../.venv/bin/python train.py --help              # model size, data size, epochs, ...
```

Results from the first runs, on a laptop CPU with default settings
(17.5k-parameter, 2-layer transformer):

| stage    | test acc | f-vector baseline | time  |
|----------|---------:|------------------:|------:|
| graph    | 0.994    | 0.644             | ~25 s |
| complex2 | 0.703    | 0.495             | ~3 min |

The graph test set is only 340 complexes after removing duplicates of training
data, since there are few graphs on 6 vertices. In the complex2 run, the class
`top H_0` (disconnected, with no higher homology) is rare, and the main
confusion is between `top H_1` and `top H_2`.

Trained models are saved to `runs/` (not kept in git).

## Next steps

- **Push complex2 accuracy:** more data, more epochs, a wider or deeper model.
  Check whether depth matters more than width, since rank computations are
  sequential.
- **Generalization tests:** train on n ≤ 7 vertices and test on n = 8. Or hold
  out a whole family, e.g. never show the model a Möbius band.
- **Interpretability:** study what the graph model actually computes, e.g.
  whether attention tracks connected components. Then ask the same question for
  the 2-complex model.
- **Other coefficients:** add ℚ coefficients (needs rational rank) to separate
  ℝP²-type examples.
- **Data generation speed:** complex2 rebalancing draws a large pool and takes
  ~2.5 min. Caching datasets to disk would help.
