"""Datasets for the multi-degree task: which H~_k(K; Z/2), k = 0..5, are nonzero."""

from __future__ import annotations

import math
import multiprocessing as mp
import random
from concurrent.futures import ProcessPoolExecutor

import torch

from .complexes import f_vector, reduced_betti_z2
from .hd_generators import MAX_DIM, family, sample_hd

N_DEG = MAX_DIM + 1  # degrees 0..5


def _label(cx):
    betti = reduced_betti_z2(cx)
    betti = betti + [0] * (N_DEG - len(betti))
    fv = list(f_vector(cx))
    fv = fv + [0] * (N_DEG - len(fv))
    maximal = [0] * N_DEG
    for s in cx:
        maximal[len(s) - 1] += 1
    return {"cx": cx, "betti": betti, "bits": [int(b > 0) for b in betti], "fv": fv, "maximal": maximal}


def _worker(args):
    n_vertices, count, seed, max_tokens = args
    rng = random.Random(seed)
    return [_label(sample_hd(n_vertices, rng, max_tokens)) for _ in range(count)]


def generate_pool(n_vertices: int, n: int, seed: int, max_tokens: int, workers: int = 12) -> list[dict]:
    chunk = 2000
    jobs = [(n_vertices, min(chunk, n - i), seed * 1_000_003 + i, max_tokens) for i in range(0, n, chunk)]
    out: list[dict] = []
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as ex:
        for part in ex.map(_worker, jobs):
            out.extend(part)
    return out


def _family_worker(args):
    n_vertices, count, seed, max_tokens = args
    rng = random.Random(seed)
    out = []
    for i in range(count):
        for cx in family(n_vertices, rng, max_tokens):
            ex = _label(cx)
            ex["fam"] = (seed, i)
            out.append(ex)
    return out


def generate_family_pool(n_vertices: int, n_families: int, seed: int, max_tokens: int,
                         workers: int = 12) -> list[dict]:
    """Families: a base complex plus f-vector-preserving variants (see hd_generators.family)."""
    chunk = 200
    jobs = [(n_vertices, min(chunk, n_families - i), seed * 1_000_003 + i, max_tokens)
            for i in range(0, n_families, chunk)]
    out: list[dict] = []
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as ex:
        for part in ex.map(_family_worker, jobs):
            out.extend(part)
    return out


def balance_by_fvector(pool: list[dict], rng: random.Random) -> list[dict]:
    """Within each exact (f-vector, #maximal simplices per dimension), keep equally many complexes of every homology
    profile present; drop f-vectors that carry only one profile. Afterwards the
    f-vector (and the Euler characteristic) no longer determines the answer."""
    from collections import defaultdict
    buckets: dict = defaultdict(lambda: defaultdict(list))
    for ex in pool:
        buckets[tuple(ex["fv"]) + tuple(ex["maximal"])][tuple(ex["bits"])].append(ex)
    out = []
    for by_prof in buckets.values():
        if len(by_prof) < 2:
            continue
        k = min(len(v) for v in by_prof.values())
        for v in by_prof.values():
            out.extend(rng.sample(v, k))
    return out


def rake_weights(pool: list[dict], target: float = 0.4, cap: float = 20.0, iters: int = 50) -> list[float]:
    """Iterative proportional fitting: weights making each degree's positive rate ~ target.

    Weights are capped (relative to the smallest) so rare profiles aren't
    duplicated into a memorization problem.
    """
    bits = torch.tensor([ex["bits"] for ex in pool], dtype=torch.bool)
    w = torch.ones(len(pool), dtype=torch.float64)
    for _ in range(iters):
        for k in range(N_DEG):
            pos, tot = w[bits[:, k]].sum(), w.sum()
            if pos == 0 or pos == tot:
                continue
            w = torch.where(bits[:, k], w * (target * tot / pos), w * ((1 - target) * tot / (tot - pos)))
        w = (w / w.min()).clamp(max=cap)
    return w.tolist()


def weighted_sample(pool: list[dict], weights: list[float], k: int, rng: random.Random) -> list[dict]:
    """Weighted sampling without replacement (Efraimidis-Spirakis)."""
    keys = [math.log(rng.random()) / w for w in weights]
    order = sorted(range(len(pool)), key=lambda i: keys[i], reverse=True)
    return [pool[i] for i in order[:k]]


def dedupe(examples: list[dict]) -> list[dict]:
    seen, out = set(), []
    for ex in examples:
        key = frozenset(ex["cx"])
        if key not in seen:
            seen.add(key)
            out.append(ex)
    return out


def positive_rates(examples: list[dict]) -> list[float]:
    return [sum(ex["bits"][k] for ex in examples) / len(examples) for k in range(N_DEG)]


def count_features(examples: list[dict]) -> torch.Tensor:
    """Features a counting-only model may use: #vertices, f-vector, #maximal simplices
    per dimension, reduced Euler characteristic."""
    rows = []
    for ex in examples:
        fv = ex["fv"]
        chi = sum((-1) ** i * f for i, f in enumerate(fv)) - 1
        rows.append([fv[0]] + fv + ex["maximal"] + [chi])
    return torch.tensor(rows, dtype=torch.float32)


def to_tensors(examples: list[dict], n_vertices: int):
    """Token tensors (int8 to save memory; convert per batch), lengths, bit labels."""
    T = max(len(ex["cx"]) for ex in examples)
    x = torch.zeros(len(examples), T, n_vertices, dtype=torch.int8)
    lengths = torch.tensor([len(ex["cx"]) for ex in examples])
    for i, ex in enumerate(examples):
        for j, s in enumerate(ex["cx"]):
            x[i, j, list(s)] = 1
    y = torch.tensor([ex["bits"] for ex in examples], dtype=torch.float32)
    return x, lengths, y
