"""Geometry family: fine visual perception (after BlindTest / VisOnlyQA).

Subtypes and their difficulty dial:
  intersections  count crossings of two polylines      dial: segments, vertical separation
  circles        do two circles overlap?                dial: gap as a fraction of diameter
  length         which of two segments is longer?       dial: length ratio, orientation
  inside         is the dot inside the outlined shape?  dial: distance to the boundary, concavity
"""

from __future__ import annotations

import math

import numpy as np
from matplotlib.patches import Circle, Polygon
from matplotlib.path import Path as MplPath

from vtf.core import canvas as cv
from vtf.core.family import Check, TaskFamily, register
from vtf.core.rng import coin, pick, randint, uniform
from vtf.core.task import Answer
from vtf.verify import pixels as px

SUBTYPES = ["intersections", "circles", "length", "inside"]

INTER_SEGMENTS = {"easy": (2, 2), "medium": (3, 3), "hard": (4, 5), "extreme": (6, 8)}
INTER_SEP = {"easy": (50, 80), "medium": (25, 45), "hard": (10, 20), "extreme": (5, 9)}  # px at the vertices
CIRCLE_GAP = {"easy": (0.25, 0.5), "medium": (0.10, 0.25), "hard": (0.03, 0.10), "extreme": (0.02, 0.04)}  # x diameter
LENGTH_RATIO = {"easy": (1.40, 1.80), "medium": (1.15, 1.35), "hard": (1.04, 1.12), "extreme": (1.015, 1.035)}
INSIDE_DIST = {"easy": (35, 70), "medium": (12, 24), "hard": (8, 11), "extreme": (7, 8.5)}  # px from boundary
DOT_R = 4
INSIDE_VERTS = {"easy": (5, 6), "medium": (8, 11), "hard": (16, 24), "extreme": (26, 34)}
INSIDE_RMIN = {"easy": 0.75, "medium": 0.45, "hard": 0.2, "extreme": 0.15}


# --------------------------------------------------------------------------- geometry helpers
# The verifier uses *different* algorithms from the generator wherever possible.

def sign_change_crossings(ya, yb) -> int:
    d = [a - b for a, b in zip(ya, yb)]
    return sum((d[i] > 0) != (d[i + 1] > 0) for i in range(len(d) - 1))


def _orient(p, q, r) -> float:
    return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])


def segment_crossings(xs, ya, yb) -> int:
    """Count proper intersections between two polylines with orientation tests."""
    A = list(zip(xs, ya))
    B = list(zip(xs, yb))
    n = 0
    for i in range(len(A) - 1):
        for j in range(len(B) - 1):
            p1, p2, q1, q2 = A[i], A[i + 1], B[j], B[j + 1]
            d1, d2 = _orient(q1, q2, p1), _orient(q1, q2, p2)
            d3, d4 = _orient(p1, p2, q1), _orient(p1, p2, q2)
            if (d1 > 0) != (d2 > 0) and (d3 > 0) != (d4 > 0):
                n += 1
    return n


def ray_cast_inside(pt, poly) -> bool:
    x, y = pt
    inside = False
    for i in range(len(poly)):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % len(poly)]
        if (y1 > y) != (y2 > y):
            xin = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if xin > x:
                inside = not inside
    return inside


def dist_to_boundary(pt, poly) -> float:
    best = float("inf")
    px_, py_ = pt
    for i in range(len(poly)):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % len(poly)]
        dx, dy = x2 - x1, y2 - y1
        t = max(0.0, min(1.0, ((px_ - x1) * dx + (py_ - y1) * dy) / (dx * dx + dy * dy)))
        best = min(best, math.hypot(px_ - (x1 + t * dx), py_ - (y1 + t * dy)))
    return best


@register
class GeometryFamily(TaskFamily):
    name = "geometry"
    capability = "fine_perception"
    description = "Line crossings, circles touching, length comparison, point inside shape."

    def sample_dials(self, rng, item):
        diff = item.difficulty
        subs = self.config.get("subtypes", SUBTYPES)
        sub = subs[(item.index // item.n_levels) % len(subs)]
        d = {"subtype": sub, "line_px": 2 if (sub == "inside" and diff in ("hard", "extreme")) else pick(rng, [2, 3, 4])}
        if sub == "intersections":
            d["segments"] = randint(rng, *INTER_SEGMENTS[diff])
            d["min_sep"] = uniform(rng, *INTER_SEP[diff])
            d["colors"] = list(pick(rng, cv.COLOR_PAIRS))
        elif sub == "circles":
            d["gap_frac"] = uniform(rng, *CIRCLE_GAP[diff])
            d["overlap"] = coin(rng)
            d["diameter"] = pick(rng, [70, 90, 110, 130])
            d["angle"] = pick(rng, [0, 45, 90, 135])
            d["filled"] = coin(rng)
            d["same_color"] = coin(rng)
        elif sub == "length":
            d["ratio"] = uniform(rng, *LENGTH_RATIO[diff])
            d["orientation"] = {"easy": "parallel", "medium": "random",
                                "hard": pick(rng, ["perpendicular", "random"])}["hard" if diff == "extreme" else diff]
            d["colors"] = list(pick(rng, cv.COLOR_PAIRS))
        else:
            d["n_verts"] = randint(rng, *INSIDE_VERTS[diff])
            d["rmin"] = INSIDE_RMIN[diff]
            d["dist"] = list(INSIDE_DIST[diff])
            d["inside"] = coin(rng)
            d["fill"] = coin(rng, 0.5)
        return d

    # ------------------------------------------------------------------ generation
    def generate(self, rng, dials, ctx, item):
        sub = dials["subtype"]
        fig, ax, W, H = cv.canvas(ctx.render)
        spec = getattr(self, f"_{sub}")(rng, dials, ax, W, H, ctx)
        image, _ = cv.save(fig, ctx, item.base_id)
        return [self.make_task(
            item, dials, id=f"{item.base_id}-q0", subtype=sub, template=f"geometry.{sub}",
            image=image, questions=spec["questions"], answer=spec["answer"],
            distractors=spec.get("distractors", {}),
            meta={"geom": spec["geom"], "canvas": [W, H]},
        )]

    def _intersections(self, rng, d, ax, W, H, ctx):
        k = d["segments"]
        target = randint(rng, 0, k)
        xs = [float(x) for x in np.linspace(60, W - 60, k + 1)]
        best = None
        for _ in range(20000):
            ya = [uniform(rng, 70, H - 70) for _ in xs]
            yb = [uniform(rng, 70, H - 70) for _ in xs]
            sep = min(abs(a - b) for a, b in zip(ya, yb))
            if sep < d["min_sep"]:
                continue
            c = sign_change_crossings(ya, yb)
            best = (ya, yb, c, sep)
            if c == target:
                break
        ya, yb, c, sep = best
        ca, cb = d["colors"]
        ax.plot(xs, ya, color=cv.COLORS[ca], lw=cv.lw(d["line_px"], ctx.render), solid_capstyle="round")
        ax.plot(xs, yb, color=cv.COLORS[cb], lw=cv.lw(d["line_px"], ctx.render), solid_capstyle="round")
        return {
            "questions": [f"How many times do the {ca} and {cb} lines intersect?",
                          f"Count the points where the {ca} line and the {cb} line cross each other."],
            "answer": Answer("count", c, 0, None, [0, k]),
            "geom": {"xs": xs, "ya": ya, "yb": yb, "min_sep": sep, "colors": [ca, cb]},
        }

    def _circles(self, rng, d, ax, W, H, ctx):
        D = d["diameter"]
        gap = d["gap_frac"] * D * (-1 if d["overlap"] else 1)
        if abs(gap) < 3:
            gap = 3 if gap >= 0 else -3
        dist = D + gap
        a = math.radians(d["angle"])
        cx, cy = W / 2, H / 2
        c1 = (cx - dist / 2 * math.cos(a), cy - dist / 2 * math.sin(a))
        c2 = (cx + dist / 2 * math.cos(a), cy + dist / 2 * math.sin(a))
        names = ["blue", "blue"] if d["same_color"] else ["blue", "orange"]
        for c, nm in zip((c1, c2), names):
            col = cv.COLORS[nm]
            ax.add_patch(Circle(c, D / 2, facecolor=col if d["filled"] else "none",
                                edgecolor=col, lw=cv.lw(d["line_px"], ctx.render)))
        overlap = gap < 0
        return {
            "questions": ["Are the two circles overlapping? Answer yes or no.",
                          "Do the two circles touch or overlap each other?"],
            "answer": Answer("yesno", "yes" if overlap else "no"),
            "geom": {"c1": list(c1), "c2": list(c2), "r": D / 2, "gap_px": gap,
                     "filled": d["filled"], "line_px": d["line_px"]},
        }

    def _length(self, rng, d, ax, W, H, ctx):
        short = uniform(rng, 90, 150)
        long_ = short * d["ratio"]
        first_longer = coin(rng)
        lens = [long_, short] if first_longer else [short, long_]
        if d["orientation"] == "parallel":
            angles = [0.0, 0.0]
        elif d["orientation"] == "perpendicular":
            angles = [0.0, 90.0] if coin(rng) else [90.0, 0.0]
        else:
            angles = [uniform(rng, 0, 180), uniform(rng, 0, 180)]
        centers = [(W * 0.27, H / 2 + uniform(rng, -60, 60)), (W * 0.73, H / 2 + uniform(rng, -60, 60))]
        names = d["colors"]
        segs = []
        for (cx, cy), L, ang, nm in zip(centers, lens, angles, names):
            a = math.radians(ang)
            p1 = (cx - L / 2 * math.cos(a), cy - L / 2 * math.sin(a))
            p2 = (cx + L / 2 * math.cos(a), cy + L / 2 * math.sin(a))
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=cv.COLORS[nm],
                    lw=cv.lw(d["line_px"] + 1, ctx.render), solid_capstyle="butt")
            segs.append([list(p1), list(p2)])
        longer = names[0] if first_longer else names[1]
        shorter = names[1] if first_longer else names[0]
        return {
            "questions": [f"Which line is longer: the {names[0]} one or the {names[1]} one?",
                          f"Which of the two lines, {names[0]} or {names[1]}, is longer?"],
            "answer": Answer("label", longer, 0, list(names)),
            "distractors": {"chose_shorter": shorter},
            "geom": {"segments": segs, "colors": names, "angles": angles},
        }

    def _inside(self, rng, d, ax, W, H, ctx):
        n = d["n_verts"]
        R = 170.0
        cx, cy = W / 2, H / 2
        angs = sorted(uniform(rng, 0, 2 * math.pi) for _ in range(n))
        poly = [(cx + R * r * math.cos(a), cy + R * r * math.sin(a))
                for a, r in zip(angs, [uniform(rng, d["rmin"], 1.0) for _ in range(n)])]
        lo, hi = d["dist"]
        pt, dist = None, None
        for _ in range(50000):
            cand = (uniform(rng, cx - R - hi, cx + R + hi), uniform(rng, cy - R - hi, cy + R + hi))
            if ray_cast_inside(cand, poly) != d["inside"]:
                continue
            dd = dist_to_boundary(cand, poly)
            if lo <= dd <= hi:
                pt, dist = cand, dd
                break
        if pt is None:  # fall back to the centroid region (still verified below)
            pt = (cx, cy)
            dist = dist_to_boundary(pt, poly)
        ax.add_patch(Polygon(poly, closed=True, facecolor="#cfe3f5" if d["fill"] else "none",
                             edgecolor="#1f3b57", lw=cv.lw(d["line_px"], ctx.render)))
        ax.add_patch(Circle(pt, DOT_R, facecolor="black", edgecolor="none"))
        inside = ray_cast_inside(pt, poly)
        return {
            "questions": ["Is the black dot inside the shape? Answer yes or no.",
                          "Does the black dot lie within the outlined shape?"],
            "answer": Answer("yesno", "yes" if inside else "no"),
            "geom": {"poly": [list(p) for p in poly], "point": list(pt), "dist_px": dist,
                     "min_dist": lo},
        }

    # ------------------------------------------------------------------ verification
    def verify(self, task, ctx):
        g = task.meta["geom"]
        sub = task.subtype
        W, H = task.meta["canvas"]
        checks: list[Check] = []
        img = px.load_rgb(ctx.root / task.image)
        if sub == "intersections":
            n = segment_crossings(g["xs"], g["ya"], g["yb"])
            checks.append(Check("answer_recomputed", n == task.answer.value,
                                f"orientation-test crossings={n} stored={task.answer.value}"))
            checks.append(Check("separation_guard", g["min_sep"] >= task.dials["min_sep"] - 1e-6,
                                f"min vertical gap {g['min_sep']:.1f}px"))
            for c in g["colors"]:
                checks.append(Check(f"pixels_{c}_visible", px.mask_color(img, cv.rgb(c)).sum() > 200))
        elif sub == "circles":
            dist = math.dist(g["c1"], g["c2"])
            overlap = dist < 2 * g["r"]
            checks.append(Check("answer_recomputed", ("yes" if overlap else "no") == task.answer.value))
            checks.append(Check("gap_guard", abs(dist - 2 * g["r"]) >= 3 - 1e-6,
                                f"boundary gap {dist - 2 * g['r']:.1f}px"))
            n = px.count_components(px.mask_ink(img), min_size=50)
            expected = 1 if overlap else 2
            checks.append(Check("pixel_components", n == expected,
                                f"connected blobs in image={n}, expected {expected}"))
        elif sub == "length":
            lens = [math.dist(*s) for s in g["segments"]]
            longer = g["colors"][int(np.argmax(lens))]
            checks.append(Check("answer_recomputed", longer == task.answer.value))
            counts = [int(px.mask_color(img, cv.rgb(c), tol=0.15).sum()) for c in g["colors"]]
            pix_longer = g["colors"][int(np.argmax(counts))]
            checks.append(Check("pixel_length_order", pix_longer == task.answer.value,
                                f"ink pixels per line={counts}"))
        elif sub == "inside":
            inside = MplPath(g["poly"]).contains_point(g["point"])
            checks.append(Check("answer_recomputed", ("yes" if inside else "no") == task.answer.value,
                                "matplotlib Path.contains_point"))
            clearance = g["dist_px"] - DOT_R - task.dials["line_px"] / 2
            checks.append(Check("boundary_guard", g["dist_px"] >= g["min_dist"] - 1e-6 and clearance >= 2,
                                f"dot centre {g['dist_px']:.1f}px from boundary, {clearance:.1f}px clear"))
            r, c = px.to_rows(g["point"][1], H), int(round(g["point"][0]))
            checks.append(Check("pixel_dot_visible", bool(img[r, c].max() < 0.2)))
        return checks
