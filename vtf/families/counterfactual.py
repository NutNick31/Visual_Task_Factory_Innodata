"""Counterfactual family: prior / memory bias (after VLMBias, "VLMs are biased").

Every item renders a CONTROL image (the familiar, canonical object) and a COUNTERFACTUAL image
(the same object with its well-known count changed). Both get the same question. A model that
answers from memory instead of looking gets the control right and the counterfactual wrong,
typically with the canonical value; we label that error `prior_bias`.

Only generic objects are used (no real brands, logos or flags).

Subtypes (canonical value)      dial: size of the change (easy = large, hard = +/-1)
  board        checkerboard rows/columns (8)
  dice         pips on a die face (standard 1-6; counterfactual 7-9)
  traffic      lights on a traffic light (3)
  star         points on a star (5)
  pattern      dots in a grid cell where every other cell has the same count (anomaly cell)
"""

from __future__ import annotations

import math

import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle

from vtf.core import canvas as cv
from vtf.core.family import Check, TaskFamily, register
from vtf.core.rng import coin, pick, randint, uniform
from vtf.core.task import Answer
from vtf.verify import pixels as px

SUBTYPES = ["board", "dice", "traffic", "star", "pattern"]

BOARD_DELTA = {"easy": [-2, 2], "medium": [-1, 1], "hard": [-1, 1], "extreme": [-1, 1]}
DICE_CF = {"easy": 9, "medium": 8, "hard": 7, "extreme": 7}
TRAFFIC_CF = {"easy": [5], "medium": [2], "hard": [4], "extreme": [4]}
STAR_CF = {"easy": [8], "medium": [7], "hard": [6, 4], "extreme": [6, 4]}
PATTERN_GRID = {"easy": 3, "medium": 4, "hard": 5, "extreme": 6}
PATTERN_DELTA = {"easy": [-2, 2], "medium": [-1, 1], "hard": [-1, 1], "extreme": [-1, 1]}
BOARD_COLORS = [("#769656", "#eeeed2"), ("#b58863", "#f0d9b5"), ("#222222", "#e8e8e8"),
                ("#4b7399", "#eae9d2")]
LIGHT_COLORS = ["#e3242b", "#f5c400", "#2db84d", "#2d7bd8", "#f08a00"]

# Pip layouts on a 3x3 lattice (col, row), 0..2
DICE_LAYOUT = {
    1: [(1, 1)], 2: [(0, 0), (2, 2)], 3: [(0, 0), (1, 1), (2, 2)],
    4: [(0, 0), (2, 0), (0, 2), (2, 2)], 5: [(0, 0), (2, 0), (1, 1), (0, 2), (2, 2)],
    6: [(0, 0), (0, 1), (0, 2), (2, 0), (2, 1), (2, 2)],
    7: [(0, 0), (0, 1), (0, 2), (2, 0), (2, 1), (2, 2), (1, 1)],
    8: [(c, r) for c in range(3) for r in range(3) if (c, r) != (1, 1)],
    9: [(c, r) for c in range(3) for r in range(3)],
}


def star_points(cx, cy, n, R, inner=0.45, rot=90.0):
    pts = []
    for i in range(2 * n):
        r = R if i % 2 == 0 else R * inner
        a = math.radians(rot + i * 180.0 / n)
        pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return pts


@register
class CounterfactualFamily(TaskFamily):
    name = "counterfactual"
    capability = "prior_bias"
    description = "Familiar objects with a changed count (board, dice, traffic light, star, patterned grid) vs controls."

    def sample_dials(self, rng, item):
        diff = item.difficulty
        subs = self.config.get("subtypes", SUBTYPES)
        sub = subs[(item.index // item.n_levels) % len(subs)]
        d = {"subtype": sub}
        if sub == "board":
            d["axis"] = pick(rng, ["rows", "cols"])
            d["delta"] = pick(rng, BOARD_DELTA[diff])
            d["both_axes"] = diff == "easy"
            d["colors"] = list(pick(rng, BOARD_COLORS))
        elif sub == "dice":
            d["control"] = randint(rng, 4, 6)
            d["cf"] = DICE_CF[diff]
            d["tilt"] = uniform(rng, -12, 12) if diff != "easy" else 0.0
        elif sub == "traffic":
            d["cf"] = pick(rng, TRAFFIC_CF[diff])
        elif sub == "star":
            d["cf"] = pick(rng, STAR_CF[diff])
            d["color"] = pick(rng, ["#f5b800", "#d62728", "#1f77b4", "#2ca02c"])
            d["rot"] = uniform(rng, 80, 100)
        else:
            d["grid"] = PATTERN_GRID[diff]
            d["k"] = randint(rng, 2, 5)
            d["delta"] = pick(rng, PATTERN_DELTA[diff])
            if d["k"] + d["delta"] < 1 or d["k"] + d["delta"] > 9:
                d["delta"] = -d["delta"]
        return d

    # ------------------------------------------------------------------ generation
    def generate(self, rng, dials, ctx, item):
        sub = dials["subtype"]
        return getattr(self, f"_gen_{sub}")(rng, dials, ctx, item)

    def _pair_tasks(self, item, dials, sub, specs):
        """specs: list of (role, image, questions, answer, canonical, geom)."""
        tasks = []
        for j, (role, image, questions, ans, canonical, geom) in enumerate(specs):
            distractors = {"prior_bias": canonical} if ans.value != canonical else {}
            tasks.append(self.make_task(
                item, dials, id=f"{item.base_id}-{role}", subtype=sub,
                template=f"counterfactual.{sub}", image=image, questions=questions,
                answer=ans, distractors=distractors,
                pair={"id": item.base_id, "role": role},
                meta={"geom": geom, "canonical": canonical},
            ))
        return tasks

    def _render_board(self, ctx, R, C, colors, img_id):
        fig, ax, W, H = cv.canvas(ctx.render)
        cell = min(400 / C, 400 / R)
        x0, y0 = (W - cell * C) / 2, (H - cell * R) / 2
        dark, light = colors
        ax.add_patch(Rectangle((x0 - 8, y0 - 8), cell * C + 16, cell * R + 16, facecolor="#5a3b1e", edgecolor="none"))
        for r in range(R):
            for c in range(C):
                ax.add_patch(Rectangle((x0 + c * cell, y0 + r * cell), cell, cell,
                                       facecolor=dark if (r + c) % 2 else light, edgecolor="none"))
        image, _ = cv.save(fig, ctx, img_id)
        return image, {"rows": R, "cols": C, "origin": [x0, y0], "cell": cell, "colors": list(colors)}

    def _gen_board(self, rng, d, ctx, item):
        R = C = 8
        if d["both_axes"]:
            R2, C2 = 8 + d["delta"], 8 + d["delta"]
        elif d["axis"] == "rows":
            R2, C2 = 8 + d["delta"], 8
        else:
            R2, C2 = 8, 8 + d["delta"]
        ask = d["axis"]
        q = {"rows": ["How many rows of squares does this board have?", "Count the rows on this board."],
             "cols": ["How many columns of squares does this board have?", "Count the columns on this board."]}[ask]
        specs = []
        for role, (r, c) in (("control", (R, C)), ("counterfactual", (R2, C2))):
            image, geom = self._render_board(ctx, r, c, d["colors"], f"{item.base_id}-{role}")
            geom["asked"] = ask
            val = r if ask == "rows" else c
            specs.append((role, image, q, Answer("count", val, 0, None, [1, 16]), 8, geom))
        return self._pair_tasks(item, d, "board", specs)

    def _render_die(self, ctx, n, tilt, img_id):
        fig, ax, W, H = cv.canvas(ctx.render)
        S = 260.0
        cx, cy = W / 2, H / 2
        die = FancyBboxPatch((cx - S / 2, cy - S / 2), S, S, boxstyle="round,pad=0,rounding_size=36",
                             facecolor="white", edgecolor="#777777", lw=cv.lw(4, ctx.render))
        ax.add_patch(die)
        pips = []
        a = math.radians(tilt)
        for c, r in DICE_LAYOUT[n]:
            ox, oy = (c - 1) * S * 0.3, (r - 1) * S * 0.3
            x = cx + ox * math.cos(a) - oy * math.sin(a)
            y = cy + ox * math.sin(a) + oy * math.cos(a)
            ax.add_patch(Circle((x, y), S * 0.085, facecolor="black", edgecolor="none"))
            pips.append([x, y])
        if tilt:
            import matplotlib.transforms as mt
            die.set_transform(mt.Affine2D().rotate_deg_around(cx, cy, tilt) + ax.transData)
        image, _ = cv.save(fig, ctx, img_id)
        return image, {"pips": pips, "n": n}

    def _gen_dice(self, rng, d, ctx, item):
        q = ["How many pips (dots) are on this die face?", "Count the dots on the die."]
        specs = []
        for role, n in (("control", d["control"]), ("counterfactual", d["cf"])):
            image, geom = self._render_die(ctx, n, d["tilt"], f"{item.base_id}-{role}")
            canonical = n if n <= 6 else 6
            specs.append((role, image, q, Answer("count", n, 0, None, [1, 12]), canonical, geom))
        return self._pair_tasks(item, d, "dice", specs)

    def _render_traffic(self, ctx, n, img_id):
        fig, ax, W, H = cv.canvas(ctx.render)
        lamp_r, gap = 32.0, 14.0
        h = n * 2 * lamp_r + (n + 1) * gap
        w = 2 * lamp_r + 2 * gap
        cx, top = W / 2, H / 2 + h / 2
        ax.add_patch(Rectangle((cx - 6, 0), 12, top - h, facecolor="#444444", edgecolor="none"))
        ax.add_patch(FancyBboxPatch((cx - w / 2, top - h), w, h, boxstyle="round,pad=0,rounding_size=14",
                                    facecolor="#2b2b2b", edgecolor="none"))
        lamps = []
        for i in range(n):
            y = top - gap - lamp_r - i * (2 * lamp_r + gap)
            ax.add_patch(Circle((cx, y), lamp_r, facecolor=LIGHT_COLORS[i % len(LIGHT_COLORS)], edgecolor="none"))
            lamps.append([cx, y])
        image, _ = cv.save(fig, ctx, img_id)
        return image, {"lamps": lamps, "n": n}

    def _gen_traffic(self, rng, d, ctx, item):
        q = ["How many lights does this traffic light have?", "Count the lamps on the traffic light."]
        specs = []
        for role, n in (("control", 3), ("counterfactual", d["cf"])):
            image, geom = self._render_traffic(ctx, n, f"{item.base_id}-{role}")
            specs.append((role, image, q, Answer("count", n, 0, None, [1, 8]), 3, geom))
        return self._pair_tasks(item, d, "traffic", specs)

    def _render_star(self, ctx, n, color, rot, img_id):
        fig, ax, W, H = cv.canvas(ctx.render)
        pts = star_points(W / 2, H / 2, n, 190.0, rot=rot)
        ax.add_patch(Polygon(pts, closed=True, facecolor=color, edgecolor="none"))
        image, _ = cv.save(fig, ctx, img_id)
        return image, {"points": n, "center": [W / 2, H / 2], "R": 190.0, "inner": 0.45}

    def _gen_star(self, rng, d, ctx, item):
        q = ["How many points does this star have?", "Count the points (tips) of the star."]
        specs = []
        for role, n in (("control", 5), ("counterfactual", d["cf"])):
            image, geom = self._render_star(ctx, n, d["color"], d["rot"], f"{item.base_id}-{role}")
            specs.append((role, image, q, Answer("count", n, 0, None, [3, 12]), 5, geom))
        return self._pair_tasks(item, d, "star", specs)

    def _gen_pattern(self, rng, d, ctx, item):
        G, k = d["grid"], d["k"]
        anomaly_k = k + d["delta"]
        ar, ac = randint(rng, 0, G - 1), randint(rng, 0, G - 1)
        cells = [(r, c) for r in range(G) for c in range(G) if (r, c) != (ar, ac)]
        nr, nc = pick(rng, cells)
        fig, ax, W, H = cv.canvas(ctx.render)
        cell = 400 / G
        x0, y0 = (W - cell * G) / 2 + 15, (H - cell * G) / 2 - 10
        counts = {}
        for r in range(G):
            for c in range(G):
                n = anomaly_k if (r, c) == (ar, ac) else k
                counts[f"{r},{c}"] = n
                x, y = x0 + c * cell, y0 + (G - 1 - r) * cell  # row 0 is the top row
                ax.add_patch(Rectangle((x, y), cell, cell, facecolor="none", edgecolor="#333333", lw=cv.lw(2, ctx.render)))
                for (pc, pr) in DICE_LAYOUT[n]:
                    ax.add_patch(Circle((x + cell * (0.25 + 0.25 * pc), y + cell * (0.25 + 0.25 * pr)),
                                        cell * 0.07, facecolor=cv.COLORS["blue"], edgecolor="none"))
        for c in range(G):
            ax.text(x0 + (c + 0.5) * cell, y0 + G * cell + 12, "ABCDEFGH"[c], ha="center", va="bottom", fontsize=14)
        for r in range(G):
            ax.text(x0 - 12, y0 + (G - 1 - r + 0.5) * cell, str(r + 1), ha="right", va="center", fontsize=14)
        image, _ = cv.save(fig, ctx, item.base_id)
        geom = {"grid": G, "origin": [x0, y0], "cell": cell, "counts": counts}
        tasks = []
        for role, (r, c) in (("control", (nr, nc)), ("counterfactual", (ar, ac))):
            name = f"{'ABCDEFGH'[c]}{r + 1}"
            q = [f"How many dots are in cell {name}?", f"Count the dots inside cell {name}."]
            n = counts[f"{r},{c}"]
            tasks.append((role, image, q, Answer("count", n, 0, None, [0, 9]), k,
                          {**geom, "cell_rc": [r, c], "cell_name": name}))
        return self._pair_tasks(item, d, "pattern", tasks)

    # ------------------------------------------------------------------ verification
    def verify(self, task, ctx):
        g = task.meta["geom"]
        img = px.load_rgb(ctx.root / task.image)
        H = img.shape[0]
        a = task.answer.value
        checks: list[Check] = []
        sub = task.subtype
        if sub == "board":
            val = g["rows"] if g["asked"] == "rows" else g["cols"]
            checks.append(Check("answer_recomputed", val == a))
            x0, y0 = g["origin"]
            cell = g["cell"]
            dark = np.asarray(cv.rgb(g["colors"][0]))
            light = np.asarray(cv.rgb(g["colors"][1]))
            if g["asked"] == "rows":
                col = int(round(x0 + cell / 2))
                rows = range(px.to_rows(y0 + g["rows"] * cell - 2, H), px.to_rows(y0 + 2, H) + 1)
                samples = [img[r, col] for r in rows]
            else:
                row = px.to_rows(y0 + cell / 2, H)
                cols = range(int(round(x0 + 2)), int(round(x0 + g["cols"] * cell - 2)) + 1)
                samples = [img[row, c] for c in cols]
            labels = [int(np.abs(s - dark).sum() < np.abs(s - light).sum()) for s in samples]
            n = 1 + sum(labels[i] != labels[i + 1] for i in range(len(labels) - 1))
            checks.append(Check("pixel_square_scan", n == a, f"colour changes along a scan line give {n}"))
        elif sub == "dice":
            checks.append(Check("answer_recomputed", len(g["pips"]) == a))
            n = px.count_components(img.max(axis=2) < 0.25, min_size=100)
            checks.append(Check("pixel_pip_count", n == a, f"black blobs={n}"))
        elif sub == "traffic":
            checks.append(Check("answer_recomputed", len(g["lamps"]) == a))
            n = px.count_components(px.mask_saturated(img, 0.4), min_size=200)
            checks.append(Check("pixel_lamp_count", n == a, f"coloured blobs={n}"))
        elif sub == "star":
            checks.append(Check("answer_recomputed", g["points"] == a))
            mask = px.mask_ink(img, 0.9)
            cx, cy = g["center"]
            radii = []
            for t in np.linspace(0, 2 * np.pi, 720, endpoint=False):
                r = 0.0
                while r < g["R"] + 20:
                    x, y = cx + r * np.cos(t), cy + r * np.sin(t)
                    rr, cc = px.to_rows(y, H), int(round(x))
                    if not (0 <= rr < H and 0 <= cc < img.shape[1]) or not mask[rr, cc]:
                        break
                    r += 1.0
                radii.append(r)
            radii = np.asarray(radii)
            thr = (radii.max() + radii.min()) / 2
            above = radii > thr
            n = int(np.sum(above & ~np.roll(above, 1)))
            checks.append(Check("pixel_tip_count", n == a, f"radial profile peaks={n}"))
        elif sub == "pattern":
            r, c = g["cell_rc"]
            checks.append(Check("answer_recomputed", g["counts"][f"{r},{c}"] == a))
            x0, y0 = g["origin"]
            cell, G = g["cell"], g["grid"]
            xa, ya = x0 + c * cell, y0 + (G - 1 - r) * cell
            r0, r1 = px.to_rows(ya + cell - 4, H), px.to_rows(ya + 4, H)
            c0, c1 = int(xa + 4), int(xa + cell - 4)
            sub_img = img[r0:r1, c0:c1]
            n = px.count_components(px.mask_color(sub_img, cv.rgb("blue"), 0.15), min_size=10)
            checks.append(Check("pixel_dot_count", n == a, f"dots found in cell={n}"))
            from collections import Counter
            freq = Counter(g["counts"].values()).most_common()
            ok = len(freq) == 2 and freq[1][1] == 1
            checks.append(Check("single_anomaly", ok, f"cell counts {dict(freq)}: exactly one odd cell"))
        return checks
