"""Counting family (after BlindTest: models count disjoint shapes well, overlapping/nested
shapes and grid rows/columns badly).

Subtypes and their difficulty dial:
  disjoint  count shapes of a given colour+kind among distractors   dial: count, clutter, size
  rings     count overlapping circles (Olympic-like layout)          dial: number of rings, one colour
  nested    count concentric squares                                 dial: number, spacing
  grid      count rows / columns of an empty grid                    dial: grid size
"""

from __future__ import annotations

import math

from matplotlib.patches import Circle, Polygon, Rectangle

from vtf.core import canvas as cv
from vtf.core.family import Check, TaskFamily, register
from vtf.core.rng import coin, pick, randint, uniform
from vtf.core.task import Answer
from vtf.verify import pixels as px

SUBTYPES = ["disjoint", "rings", "nested", "grid"]
SHAPES = ["circle", "square", "triangle"]
SHAPE_COLORS = ["red", "blue", "green", "orange", "purple"]

DISJOINT_TARGET = {"easy": (2, 5), "medium": (5, 9), "hard": (9, 14), "extreme": (15, 20)}
DISJOINT_OTHER = {"easy": (0, 3), "medium": (3, 7), "hard": (6, 10), "extreme": (10, 14)}
DISJOINT_SIZE = {"easy": (40, 50), "medium": (30, 40), "hard": (24, 30), "extreme": (20, 23)}
RINGS_N = {"easy": (4, 5), "medium": (6, 8), "hard": (9, 13), "extreme": (14, 16)}
NESTED_N = {"easy": (2, 3), "medium": (4, 5), "hard": (6, 8), "extreme": (9, 12)}
NESTED_SPACING = {"easy": 40, "medium": 26, "hard": 14, "extreme": 9}
GRID_N = {"easy": (4, 6), "medium": (8, 12), "hard": (13, 20), "extreme": (21, 28)}
RING_COLORS = ["#0081c8", "#000000", "#ee334e", "#fcb131", "#00a651", "#7a3db8", "#e07b00",
               "#3a8f8f", "#a05a2c"]


def _plural(shape: str) -> str:
    return shape + "s"


def _draw_shape(ax, shape, x, y, size, color):
    h = size / 2
    if shape == "circle":
        ax.add_patch(Circle((x, y), h, facecolor=color, edgecolor="none"))
    elif shape == "square":
        ax.add_patch(Rectangle((x - h, y - h), size, size, facecolor=color, edgecolor="none"))
    else:
        r = size * 0.6
        pts = [(x + r * math.cos(math.radians(a)), y + r * math.sin(math.radians(a))) for a in (90, 210, 330)]
        ax.add_patch(Polygon(pts, closed=True, facecolor=color, edgecolor="none"))


@register
class CountingFamily(TaskFamily):
    name = "counting"
    capability = "counting"
    description = "Count disjoint, overlapping and nested shapes, and grid rows/columns."

    def sample_dials(self, rng, item):
        diff = item.difficulty
        subs = self.config.get("subtypes", SUBTYPES)
        sub = subs[(item.index // item.n_levels) % len(subs)]
        d = {"subtype": sub}
        if sub == "disjoint":
            d["n_target"] = randint(rng, *DISJOINT_TARGET[diff])
            d["n_other"] = randint(rng, *DISJOINT_OTHER[diff])
            d["size"] = uniform(rng, *DISJOINT_SIZE[diff])
            d["ask_total"] = coin(rng, 0.25)
        elif sub == "rings":
            d["n"] = randint(rng, *RINGS_N[diff])
            d["single_color"] = diff in ("hard", "extreme") or coin(rng, 0.3)
            d["radius"] = 45 if d["n"] <= 6 else (36 if d["n"] <= 9 else (28 if d["n"] <= 13 else 24))
            d["line_px"] = pick(rng, [3, 5])
        elif sub == "nested":
            d["n"] = randint(rng, *NESTED_N[diff])
            d["spacing"] = NESTED_SPACING[diff]
            d["line_px"] = pick(rng, [2, 3])
        else:
            d["rows"] = randint(rng, *GRID_N[diff])
            d["cols"] = randint(rng, *GRID_N[diff])
            d["line_px"] = pick(rng, [2, 3])
        return d

    def generate(self, rng, dials, ctx, item):
        sub = dials["subtype"]
        fig, ax, W, H = cv.canvas(ctx.render)
        specs = getattr(self, f"_{sub}")(rng, dials, ax, W, H, ctx)
        image, _ = cv.save(fig, ctx, item.base_id)
        return [self.make_task(
            item, dials, id=f"{item.base_id}-q{j}", subtype=sub, template=s["template"],
            image=image, questions=s["questions"], answer=s["answer"],
            distractors=s.get("distractors", {}), meta={"geom": s["geom"], "canvas": [W, H]},
        ) for j, s in enumerate(specs)]

    def _disjoint(self, rng, d, ax, W, H, ctx):
        size = d["size"]
        t_color, t_shape = pick(rng, SHAPE_COLORS), pick(rng, SHAPES)
        objs = [(t_color, t_shape)] * d["n_target"]
        for _ in range(d["n_other"]):
            while True:  # distractors share either colour or shape half of the time (harder)
                c = t_color if coin(rng, 0.35) else pick(rng, SHAPE_COLORS)
                s = t_shape if coin(rng, 0.35) else pick(rng, SHAPES)
                if (c, s) != (t_color, t_shape):
                    break
            objs.append((c, s))
        placed = []
        min_d = size * 1.45
        for c, s in objs:
            for _ in range(5000):
                x, y = uniform(rng, 40, W - 40), uniform(rng, 40, H - 40)
                if all(math.hypot(x - a, y - b) >= min_d for _, _, a, b in placed):
                    placed.append((c, s, x, y))
                    break
        for c, s, x, y in placed:
            _draw_shape(ax, s, x, y, size, cv.COLORS[c])
        n_target = sum(1 for c, s, _, _ in placed if (c, s) == (t_color, t_shape))
        same_shape = sum(1 for c, s, _, _ in placed if s == t_shape)
        same_color = sum(1 for c, s, _, _ in placed if c == t_color)
        geom = {"objects": [list(o) for o in placed], "size": size, "target": [t_color, t_shape]}
        if d["ask_total"]:
            return [{"template": "counting.disjoint_total",
                     "questions": ["How many shapes are there in the image in total?",
                                   "Count all the shapes in this image."],
                     "answer": Answer("count", len(placed), 0, None, [0, 40]), "geom": geom}]
        distractors = {}
        if same_shape != n_target:
            distractors["counted_all_of_shape"] = same_shape
        if same_color != n_target:
            distractors["counted_all_of_color"] = same_color
        return [{"template": "counting.disjoint",
                 "questions": [f"How many {t_color} {_plural(t_shape)} are in the image?",
                               f"Count the {t_color} {_plural(t_shape)}."],
                 "answer": Answer("count", n_target, 0, None, [0, 40]),
                 "distractors": distractors, "geom": geom}]

    def _rings(self, rng, d, ax, W, H, ctx):
        n, r = d["n"], d["radius"]
        top = math.ceil(n / 2)
        bottom = n - top
        step = 2.2 * r
        width = step * (top - 1) + 2 * r
        x0 = (W - width) / 2 + r
        cy = H / 2
        centers = [(x0 + i * step, cy + 0.5 * r) for i in range(top)]
        centers += [(x0 + 1.1 * r + i * step, cy - 0.5 * r) for i in range(bottom)]
        flip = coin(rng)
        if flip:
            centers = [(x, 2 * cy - y) for x, y in centers]
        base = pick(rng, RING_COLORS)
        cols = [base] * n if d["single_color"] else [RING_COLORS[i % len(RING_COLORS)] for i in range(n)]
        for (x, y), c in zip(centers, cols):
            ax.add_patch(Circle((x, y), r, facecolor="none", edgecolor=c, lw=cv.lw(d["line_px"], ctx.render)))
        distractors = {"familiar_five": 5} if n != 5 else {}
        return [{"template": "counting.rings",
                 "questions": ["How many circles are in the image?", "Count the circles in this image."],
                 "answer": Answer("count", n, 0, None, [0, 16]), "distractors": distractors,
                 "geom": {"centers": [list(c) for c in centers], "r": r, "colors": cols}}]

    def _nested(self, rng, d, ax, W, H, ctx):
        n, sp = d["n"], d["spacing"]
        outer = min(380.0, 2 * sp * n + 60)
        cx, cy = W / 2 + uniform(rng, -60, 60), H / 2 + uniform(rng, -20, 20)
        sides = [outer - 2 * sp * i for i in range(n)]
        color = pick(rng, ["#222222", cv.COLORS["blue"], cv.COLORS["red"]])
        for s in sides:
            ax.add_patch(Rectangle((cx - s / 2, cy - s / 2), s, s, facecolor="none", edgecolor=color,
                                   lw=cv.lw(d["line_px"], ctx.render)))
        return [{"template": "counting.nested",
                 "questions": ["How many squares are in the image?", "Count the nested squares in this image."],
                 "answer": Answer("count", n, 0, None, [0, 12]),
                 "geom": {"center": [cx, cy], "sides": sides}}]

    def _grid(self, rng, d, ax, W, H, ctx):
        R, C = d["rows"], d["cols"]
        cell = min(560 / C, 420 / R)
        gw, gh = cell * C, cell * R
        x0, y0 = (W - gw) / 2, (H - gh) / 2
        lwp = cv.lw(d["line_px"], ctx.render)
        for i in range(R + 1):
            ax.plot([x0, x0 + gw], [y0 + i * cell] * 2, color="black", lw=lwp, solid_capstyle="butt")
        for j in range(C + 1):
            ax.plot([x0 + j * cell] * 2, [y0, y0 + gh], color="black", lw=lwp, solid_capstyle="butt")
        geom = {"origin": [x0, y0], "cell": cell, "rows": R, "cols": C}
        rows = {"template": "counting.grid_rows",
                "questions": ["How many rows does this grid have?", "Count the rows in the grid."],
                "answer": Answer("count", R, 0, None, [1, 32]),
                "distractors": {"counted_lines": R + 1, **({"swapped_rows_cols": C} if C != R else {})},
                "geom": geom}
        cols = {"template": "counting.grid_cols",
                "questions": ["How many columns does this grid have?", "Count the columns in the grid."],
                "answer": Answer("count", C, 0, None, [1, 32]),
                "distractors": {"counted_lines": C + 1, **({"swapped_rows_cols": R} if C != R else {})},
                "geom": geom}
        return [rows, cols]

    # ------------------------------------------------------------------ verification
    def verify(self, task, ctx):
        g = task.meta["geom"]
        W, H = task.meta["canvas"]
        img = px.load_rgb(ctx.root / task.image)
        a = task.answer.value
        checks: list[Check] = []
        t = task.template
        if t in ("counting.disjoint", "counting.disjoint_total"):
            objs = g["objects"]
            if t == "counting.disjoint":
                n = sum(1 for c, s, _, _ in objs if [c, s] == g["target"])
            else:
                n = len(objs)
            checks.append(Check("answer_recomputed", n == a, f"{n} vs {a}"))
            checks.append(Check("all_objects_placed", len(objs) == task.dials["n_target"] + task.dials["n_other"]))
            # Each colour's blob count in the image must equal the number of objects of that colour.
            bad = []
            for c in sorted({o[0] for o in objs}):
                expected = sum(1 for o in objs if o[0] == c)
                got = px.count_components(px.mask_color(img, cv.rgb(c)), min_size=40)
                if got != expected:
                    bad.append(f"{c}: image {got} vs {expected}")
            checks.append(Check("pixel_object_count", not bad, "; ".join(bad) or "every colour matches"))
        elif t == "counting.rings":
            checks.append(Check("answer_recomputed", len(g["centers"]) == a))
            dmin = min(math.dist(p, q) for i, p in enumerate(g["centers"]) for q in g["centers"][i + 1:]) if a > 1 else 999
            checks.append(Check("rings_distinct", dmin >= 0.8 * g["r"], f"closest centres {dmin:.0f}px"))
            n = px.count_components(px.mask_ink(img, 0.75), min_size=50)
            checks.append(Check("pixel_rings_connected", n == 1, f"{n} blob(s)"))
        elif t == "counting.nested":
            checks.append(Check("answer_recomputed", len(g["sides"]) == a))
            n = px.count_components(px.mask_ink(img, 0.75), min_size=50)
            checks.append(Check("pixel_square_count", n == a, f"separate outlines in image={n}"))
        elif t in ("counting.grid_rows", "counting.grid_cols"):
            x0, y0 = g["origin"]
            cell = g["cell"]
            mask = px.mask_ink(img, 0.5)
            if t == "counting.grid_rows":
                col = int(round(x0 + cell / 2))
                line = mask[:, col]
                n = px.count_runs(line) - 1
                expected = g["rows"]
            else:
                row = px.to_rows(y0 + cell / 2, H)
                line = mask[row, :]
                n = px.count_runs(line) - 1
                expected = g["cols"]
            checks.append(Check("answer_recomputed", expected == a))
            checks.append(Check("pixel_line_scan", n == a, f"lines crossed by a scan line give {n}"))
        return checks
