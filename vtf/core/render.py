"""Shared, deterministic matplotlib rendering helpers."""

from __future__ import annotations

import hashlib
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import colormaps  # noqa: E402

# Deterministic SVG output, and keep text as <text> so SVGs can be parsed for re-derivation.
matplotlib.rcParams["svg.hashsalt"] = "vtf"
matplotlib.rcParams["svg.fonttype"] = "none"

FONTS = ["DejaVu Sans", "DejaVu Serif", "DejaVu Sans Mono"]

QUALITATIVE = {
    "tab10": list(plt.get_cmap("tab10").colors),
    "set2": list(plt.get_cmap("Set2").colors),
    "dark2": list(plt.get_cmap("Dark2").colors),
    "paired": list(plt.get_cmap("Paired").colors),
}
SEQUENTIAL = ["Blues", "Greens", "Purples", "Oranges"]


def palette(name: str, n: int, similar: bool = False) -> list:
    """n colours. `similar=True` gives a single-hue ramp, which is harder to tell apart."""
    if similar:
        cmap = colormaps[SEQUENTIAL[hash_int(name) % len(SEQUENTIAL)]]
        return [cmap(0.35 + 0.55 * i / max(1, n - 1)) for i in range(n)]
    cols = QUALITATIVE.get(name, QUALITATIVE["tab10"])
    return [cols[i % len(cols)] for i in range(n)]


def hash_int(s: str) -> int:
    return int(hashlib.md5(s.encode()).hexdigest()[:8], 16)


def new_figure(render_cfg: dict, font: str):
    # Set global style state BEFORE creating the figure, so the result never depends on
    # what was rendered previously in the same process (required for determinism).
    matplotlib.rcParams.update({k: v for k, v in matplotlib.rcParamsDefault.items() if k != "backend"})
    matplotlib.rcParams["svg.hashsalt"] = "vtf"
    matplotlib.rcParams["svg.fonttype"] = "none"
    matplotlib.rcParams["font.family"] = font
    w, h = render_cfg.get("figsize", [6.4, 4.8])
    fig, ax = plt.subplots(figsize=(w, h), dpi=render_cfg.get("dpi", 100))
    return fig, ax


def apply_font(fig, font: str) -> None:
    for text in fig.findobj(matplotlib.text.Text):
        text.set_fontfamily(font)


def texts_overlap(fig, texts) -> bool:
    """True if any two visible, non-empty text artists overlap on the canvas."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = [
        t.get_window_extent(renderer)
        for t in texts
        if t.get_visible() and t.get_text().strip()
    ]
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if boxes[i].overlaps(boxes[j]):
                return True
    return False


def save_figure(fig, png_path: Path, svg_path: Path | None, dpi: int) -> None:
    fig.savefig(png_path, dpi=dpi, metadata={"Software": None})
    if svg_path is not None:
        fig.savefig(svg_path, format="svg", metadata={"Date": None, "Creator": None})
    plt.close(fig)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def nice_ceil(x: float) -> float:
    """Smallest 'nice' axis maximum (1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8 x 10^k) >= x."""
    import math

    if x <= 0:
        return 1.0
    k = math.floor(math.log10(x))
    for m in (1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10):
        v = m * 10**k
        if v >= x - 1e-9:
            return float(v)
    return float(10 ** (k + 1))
