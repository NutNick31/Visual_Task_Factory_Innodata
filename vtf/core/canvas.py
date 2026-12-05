"""A blank drawing canvas in pixel coordinates (origin bottom-left, y up).

Used by the shape-based families (geometry, counting, counterfactual). Because data units equal
pixels, unambiguity guards can be stated in pixels ("gap >= 3 px").
"""

from __future__ import annotations

import matplotlib.colors as mcolors

from vtf.core import render

# Named colours used in questions. Kept far apart in RGB so pixel masks can separate them.
COLORS = {
    "red": "#d62728",
    "blue": "#1f77b4",
    "green": "#2ca02c",
    "orange": "#ff7f0e",
    "purple": "#9467bd",
    "brown": "#8c564b",
    "pink": "#e377c2",
    "black": "#000000",
}
COLOR_PAIRS = [("blue", "red"), ("green", "orange"), ("purple", "green"), ("red", "blue"),
               ("orange", "purple")]


def rgb(name_or_hex: str) -> tuple[float, float, float]:
    return mcolors.to_rgb(COLORS.get(name_or_hex, name_or_hex))


def canvas(render_cfg: dict, font: str = "DejaVu Sans", bg: str = "white"):
    fig, ax = render.new_figure(render_cfg, font)
    w_in, h_in = render_cfg.get("figsize", [6.4, 4.8])
    dpi = render_cfg.get("dpi", 100)
    W, H = w_in * dpi, h_in * dpi
    ax.set_position([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.patch.set_facecolor(bg)
    return fig, ax, W, H


def lw(px: float, render_cfg: dict) -> float:
    """Line width in points for a desired width in pixels."""
    return px * 72.0 / render_cfg.get("dpi", 100)


def save(fig, ctx, img_id: str, svg: bool = False) -> tuple[str, str | None]:
    png = ctx.image_dir / f"{img_id}.png"
    svg_path = ctx.svg_dir / f"{img_id}.svg" if svg else None
    render.save_figure(fig, png, svg_path, ctx.render.get("dpi", 100))
    return f"images/{img_id}.png", (f"svg/{img_id}.svg" if svg else None)
