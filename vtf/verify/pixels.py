"""Pixel-level analysis of rendered PNGs.

These checks re-derive facts from the *image itself* (not from the generator's data), so they
catch rendering problems: merged shapes, clipped objects, invisible gaps.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.image as mimg
import numpy as np


def load_rgb(path: Path) -> np.ndarray:
    img = mimg.imread(str(path))
    if img.dtype != np.float32 and img.dtype != np.float64:
        img = img.astype(np.float32) / 255.0
    return img[..., :3]


def mask_ink(img: np.ndarray, thr: float = 0.6) -> np.ndarray:
    """Clearly non-white pixels (antialiased fringes excluded)."""
    return img.min(axis=2) < thr


def mask_color(img: np.ndarray, rgb: tuple[float, float, float], tol: float = 0.1) -> np.ndarray:
    return np.abs(img - np.asarray(rgb)[None, None, :]).max(axis=2) < tol


def mask_saturated(img: np.ndarray, thr: float = 0.4) -> np.ndarray:
    return (img.max(axis=2) - img.min(axis=2)) > thr


def _runs(row: np.ndarray) -> list[tuple[int, int]]:
    """(start, end) inclusive of each run of True values in a 1-D boolean array."""
    if not row.any():
        return []
    padded = np.concatenate([[False], row, [False]]).astype(np.int8)
    d = np.diff(padded)
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1) - 1
    return list(zip(starts.tolist(), ends.tolist()))


def components(mask: np.ndarray, min_size: int = 8) -> list[int]:
    """Sizes of 8-connected components (run-length union-find; fast enough for 640x480)."""
    parent: list[int] = []
    size: list[int] = []

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if size[ra] < size[rb]:
                ra, rb = rb, ra
            parent[rb] = ra
            size[ra] += size[rb]

    prev: list[tuple[int, int, int]] = []
    for row in mask:
        cur = []
        for s, e in _runs(row):
            idx = len(parent)
            parent.append(idx)
            size.append(e - s + 1)
            for ps, pe, pidx in prev:
                if s <= pe + 1 and e + 1 >= ps:
                    union(idx, pidx)
            cur.append((s, e, idx))
        prev = cur
    roots: dict[int, int] = {}
    for i in range(len(parent)):
        r = find(i)
        roots[r] = size[r]
    return sorted((s for s in roots.values() if s >= min_size), reverse=True)


def count_components(mask: np.ndarray, min_size: int = 8) -> int:
    return len(components(mask, min_size))


def count_runs(line: np.ndarray, min_len: int = 1) -> int:
    return sum(1 for s, e in _runs(line) if e - s + 1 >= min_len)


def to_rows(y_px: float, H: int) -> int:
    """Canvas y (up) -> image row index (down)."""
    return int(round(H - 1 - y_px))
