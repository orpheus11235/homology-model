"""Build labeled, shortcut-resistant datasets and turn them into tensors."""

from __future__ import annotations

import random
from collections import Counter, defaultdict

import torch

from .complexes import Simplex, f_vector, label
from .generators import SAMPLERS, sample

Example = tuple[list[Simplex], int, tuple[int, ...]]  # (maximal simplices, label, f-vector)


def _sample_labeled(stage: str, n_vertices: int, rng: random.Random, max_dim: int) -> Example:
    cx = sample(stage, n_vertices, rng)
    fv = f_vector(cx)
    return cx, label(cx), fv + (0,) * (max_dim + 1 - len(fv))


def count_key(ex: Example) -> tuple[int, ...]:
    """f-vector together with the number of *maximal* simplices of each dimension.

    These are statistics a model can read off by counting tokens. For small
    graphs they nearly determine the label: with m non-isolated vertices and
    E edges, E >= m forces a cycle, and on <= 6 vertices E <= m - 2 forces a
    forest, so only E = m - 1 is ambiguous.
    """
    cx, _, fv = ex
    maximal = [0] * len(fv)
    for s in cx:
        maximal[len(s) - 1] += 1
    return fv + tuple(maximal)


def fvector_key(ex: Example) -> tuple[int, ...]:
    return ex[2]


BALANCE_KEYS = {"fvector": fvector_key, "counts": count_key}


def generate(stage: str, n_vertices: int, n_examples: int, seed: int,
             balance: bool = True, max_pool_factor: int = 50,
             balance_key: str = "fvector") -> list[Example]:
    """Sample complexes and label them.

    With balance=True, the label distribution is equalized within each
    bucket of `balance_key` ("fvector", or "counts" = f-vector plus number of
    maximal simplices in each dimension): a bucket contributes at most as many examples of each
    label as its rarest label has, and buckets with only one label contribute
    nothing. The pool grows until this yields n_examples (or the pool reaches
    max_pool_factor * n_examples). After this the f-vector, and hence the Euler
    characteristic, says much less about the label; `fvector_baseline`
    measures how much it still says.
    """
    rng = random.Random(seed)
    _, max_dim = SAMPLERS[stage]
    if not balance:
        return [_sample_labeled(stage, n_vertices, rng, max_dim) for _ in range(n_examples)]

    key = BALANCE_KEYS[balance_key]
    buckets: dict[tuple[int, ...], dict[int, list[Example]]] = defaultdict(lambda: defaultdict(list))
    def usable() -> int:
        return sum(len(b) * min(len(v) for v in b.values()) for b in buckets.values() if len(b) >= 2)

    drawn = 0
    while drawn < max_pool_factor * n_examples:
        for _ in range(n_examples):
            ex = _sample_labeled(stage, n_vertices, rng, max_dim)
            buckets[key(ex)][ex[1]].append(ex)
        drawn += n_examples
        if usable() >= n_examples:
            break

    out: list[Example] = []
    for by_label in buckets.values():
        if len(by_label) < 2:
            continue
        k = min(len(v) for v in by_label.values())
        for v in by_label.values():
            out.extend(rng.sample(v, k))
    rng.shuffle(out)
    if len(out) < n_examples:
        print(f"warning: only {len(out)} balanced examples after drawing {drawn}")
    return out[:n_examples]


def label_counts(data: list[Example]) -> Counter:
    return Counter(ex[1] for ex in data)


def lookup_baseline(train: list[Example], test: list[Example], key=fvector_key) -> tuple[float, float]:
    """(accuracy, balanced accuracy) of the best lookup table on `key`.

    For each key value, predicts the label with the highest class-normalized
    training frequency (the choice that maximizes balanced accuracy).
    """
    tot = label_counts(train)
    by: dict[tuple[int, ...], Counter] = defaultdict(Counter)
    for ex in train:
        by[key(ex)][ex[1]] += 1 / tot[ex[1]]
    fallback = min(tot, key=tot.get)
    preds = [max(by[k], key=by[k].get) if (k := key(ex)) in by else fallback for ex in test]
    ys = [ex[1] for ex in test]
    acc = sum(p == y for p, y in zip(preds, ys)) / max(1, len(ys))
    per = [sum(p == y for p, y in zip(preds, ys) if y == c) / n
           for c, n in Counter(ys).items()]
    return acc, sum(per) / len(per)


def fvector_baseline(train: list[Example], test: list[Example]) -> float:
    """Test accuracy of the best predictor that sees only the f-vector.

    (Majority label per f-vector on the training set; global majority for
    f-vectors never seen in training.) A model should beat this by a lot
    before we believe it has learned any topology.
    """
    by_fv: dict[tuple[int, ...], Counter] = defaultdict(Counter)
    for _, y, fv in train:
        by_fv[fv][y] += 1
    overall = label_counts(train).most_common(1)[0][0]
    correct = 0
    for _, y, fv in test:
        guess = by_fv[fv].most_common(1)[0][0] if fv in by_fv else overall
        correct += guess == y
    return correct / max(1, len(test))


def to_tensors(data: list[Example], n_vertices: int):
    """Encode each complex as a padded set of tokens, one per maximal simplex.

    Token = 0/1 indicator vector of the simplex's vertices (length n_vertices).
    Returns (x [B, T, n_vertices], pad_mask [B, T] True where padding, y [B]).
    """
    T = max(len(cx) for cx, _, _ in data)
    x = torch.zeros(len(data), T, n_vertices)
    pad = torch.ones(len(data), T, dtype=torch.bool)
    y = torch.tensor([lab for _, lab, _ in data])
    for i, (cx, _, _) in enumerate(data):
        for j, s in enumerate(cx):
            x[i, j, list(s)] = 1.0
            pad[i, j] = False
    return x, pad, y
