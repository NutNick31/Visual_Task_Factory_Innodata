"""Deterministic seeding helpers.

Every image gets its own seed derived from (dataset seed, family name, index), so enabling or
disabling a family never changes the tasks of another family.
"""

from __future__ import annotations

import hashlib
from typing import Sequence, TypeVar

import numpy as np

T = TypeVar("T")


def derive_seed(*parts: object) -> int:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(h[:4], "big")


def make_rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def pick(rng: np.random.Generator, seq: Sequence[T]) -> T:
    return seq[int(rng.integers(len(seq)))]


def sample(rng: np.random.Generator, seq: Sequence[T], k: int) -> list[T]:
    idx = rng.permutation(len(seq))[:k]
    return [seq[int(i)] for i in idx]


def randint(rng: np.random.Generator, lo: int, hi: int) -> int:
    """Inclusive on both ends."""
    return int(rng.integers(lo, hi + 1))


def uniform(rng: np.random.Generator, lo: float, hi: float) -> float:
    return float(rng.uniform(lo, hi))


def coin(rng: np.random.Generator, p: float = 0.5) -> bool:
    return bool(rng.random() < p)
