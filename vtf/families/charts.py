"""Charts family: bar, line and pie charts.

Tests whether a model *perceives* chart geometry or just reads printed text:
  - labels on/off pairs: the same chart rendered with and without printed values
  - value-closeness dial: how close the compared items are (fraction of the axis)
  - descriptive questions (read a value), reasoning questions (compare, count, difference,
    crossings) and unanswerable questions (ask about a category that is not in the chart)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from vtf.core import render
from vtf.core.family import Check, Context, Item, TaskFamily, register
from vtf.core.rng import coin, pick, randint, sample, uniform
from vtf.core.task import Answer, Task

LABEL_POOLS = {
    "fruits": ["Apples", "Bananas", "Cherries", "Dates", "Figs", "Grapes", "Kiwis", "Lemons",
               "Mangoes", "Olives", "Pears", "Plums", "Quinces", "Melons", "Limes", "Peaches",
               "Apricots", "Guavas", "Papayas", "Lychees"],
    "letters": list("ABCDEFGHIJKLMNOPQRST"),
    "cities": ["Aldmoor", "Brightwater", "Cedarfall", "Dunmere", "Eastvale", "Fernhill",
               "Glenrock", "Harborview", "Ironbridge", "Juniper", "Kingsford", "Lakeside",
               "Millbrook", "Northgate", "Oakridge", "Pinecrest", "Queensbury", "Riverton",
               "Stonehaven", "Thornbury"],
    "codes": ["X-12", "K-07", "M-31", "R-45", "T-19", "B-88", "D-23", "F-56", "H-02", "J-74",
              "L-39", "N-61", "P-15", "S-90", "V-28", "W-43", "Y-67", "Z-05", "C-81", "G-34"],
}
SERIES_POOL = ["North", "South", "East", "West", "Online", "Retail", "Alpha", "Beta", "Gamma",
               "Delta"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
TITLES = {
    "bar": ["Quarterly Sales", "Survey Responses", "Units Produced", "Votes by Option",
            "Inventory Levels"],
    "line": ["Monthly Revenue", "Website Visitors", "Average Temperature", "Active Users",
             "Orders per Month"],
    "pie": ["Market Share", "Budget Allocation", "Time Spent", "Survey Results", "Energy Mix"],
}
Y_LABELS = ["Value", "Units", "Count", "Score", "Sales"]

# Difficulty tables
BAR_N = {"easy": (4, 5), "medium": (6, 8), "hard": (9, 12), "extreme": (13, 16)}
LINE_SERIES = {"easy": (1, 1), "medium": (2, 2), "hard": (3, 4), "extreme": (4, 5)}
LINE_POINTS = {"easy": (6, 6), "medium": (8, 10), "hard": (11, 12), "extreme": (12, 12)}
PIE_N = {"easy": (3, 4), "medium": (5, 6), "hard": (7, 8), "extreme": (9, 10)}
# Margin between the compared items, as a fraction of the axis (bar/line) or of 100% (pie)
GAP = {"easy": (0.15, 0.30), "medium": (0.06, 0.15), "hard": (0.02, 0.06), "extreme": (0.008, 0.02)}
PIE_GAP = {"easy": (0.10, 0.25), "medium": (0.05, 0.10), "hard": (0.02, 0.05), "extreme": (0.01, 0.02)}
LINE_MIN_GAP = {"easy": 0.08, "medium": 0.04, "hard": 0.02, "extreme": 0.01}  # line data is natural, not constructed


@dataclass
class QSpec:
    template: str
    questions: list[str]
    atype: str
    value: Any
    tol_on: float = 0.0
    tol_off: float = 0.0
    choices: list[str] | None = None
    range: list[float] | None = None
    distractors: dict = field(default_factory=dict)
    params: dict = field(default_factory=dict)  # what the question refers to (target, threshold...)
    margin: float | None = None  # how far the answer is from the nearest competitor (axis fraction)
    min_margin: float | None = None  # per-question guard; defaults to the difficulty's margin


def _py(x):
    """Convert numpy scalars/containers to plain Python for JSON."""
    if isinstance(x, dict):
        return {k: _py(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_py(v) for v in x]
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    return x


def _sorted_items(d: dict[str, float], reverse=True):
    return sorted(d.items(), key=lambda kv: kv[1], reverse=reverse)


# --------------------------------------------------------------------------- question templates
# Each template returns a QSpec, or None if the question would be ambiguous for this data.

def bar_max(data, rng, mm):
    s = _sorted_items(data["values"])
    m = (s[0][1] - s[1][1]) / data["axis_max"]
    if m < mm:
        return None
    word = "tallest" if data["orientation"] == "vertical" else "longest"
    return QSpec("bar.max_label",
                 ["Which category has the highest value?", f"Which bar is the {word}?"],
                 "label", s[0][0], choices=data["labels"],
                 distractors={"second_highest": s[1][0], "lowest": s[-1][0]}, margin=m)


def bar_min(data, rng, mm):
    s = _sorted_items(data["values"], reverse=False)
    m = (s[1][1] - s[0][1]) / data["axis_max"]
    if m < mm:
        return None
    word = "shortest"
    return QSpec("bar.min_label",
                 ["Which category has the lowest value?", f"Which bar is the {word}?"],
                 "label", s[0][0], choices=data["labels"],
                 distractors={"second_lowest": s[1][0], "highest": s[-1][0]}, margin=m)


def bar_second(data, rng, mm):
    s = _sorted_items(data["values"])
    if len(s) < 3:
        return None
    m = min(s[0][1] - s[1][1], s[1][1] - s[2][1]) / data["axis_max"]
    if m < mm:
        return None
    return QSpec("bar.second_label",
                 ["Which category has the second-highest value?",
                  "Which bar is the second largest?"],
                 "label", s[1][0], choices=data["labels"],
                 distractors={"highest": s[0][0], "third_highest": s[2][0]}, margin=m)


def bar_value(data, rng, mm):
    labels, vals = data["labels"], data["values"]
    i = randint(rng, 0, len(labels) - 1)
    x = labels[i]
    adj = [vals[labels[j]] for j in (i - 1, i + 1) if 0 <= j < len(labels)]
    return QSpec("bar.value",
                 [f"What is the value of {x}?", f"What value does the bar for {x} show?"],
                 "number", vals[x], tol_on=0.5 * data["unit"], tol_off=0.05 * data["axis_max"],
                 range=[0, data["axis_max"]], distractors={"adjacent_bar": adj},
                 params={"target": x})


def bar_diff(data, rng, mm):
    s = _sorted_items(data["values"])
    x = s[0][0]
    y = pick(rng, [k for k, _ in s[1:]])
    d = data["values"][x] - data["values"][y]
    return QSpec("bar.diff",
                 [f"What is the difference between the values of {x} and {y}?",
                  f"By how much does {x} exceed {y}?"],
                 "number", d, tol_on=0.5 * data["unit"], tol_off=0.07 * data["axis_max"],
                 range=[0, data["axis_max"]], params={"target": x, "other": y})


def bar_count_above(data, rng, mm):
    vals = sorted(data["values"].values())
    gaps = [(vals[i + 1] - vals[i], i) for i in range(len(vals) - 1)]
    g, i = max(gaps)
    if g / data["axis_max"] < 0.10:  # threshold must sit in a clearly visible gap
        return None
    step = 5 * data["unit"]
    t = round((vals[i] + vals[i + 1]) / 2 / step) * step
    if not (vals[i] < t < vals[i + 1]):
        t = (vals[i] + vals[i + 1]) / 2
    t = int(t) if float(t).is_integer() else t
    count = sum(v > t for v in vals)
    margin = min(t - vals[i], vals[i + 1] - t) / data["axis_max"]
    if margin < 0.04:
        return None
    return QSpec("bar.count_above",
                 [f"How many bars have a value greater than {t}?",
                  f"Count the bars whose value exceeds {t}."],
                 "count", count, range=[0, len(vals)], params={"threshold": t}, margin=margin,
                 min_margin=0.04)


def bar_unanswerable(data, rng, mm):
    pool = [p for p in LABEL_POOLS[data["pool"]] if p not in data["labels"]]
    z = pick(rng, pool)
    return QSpec("bar.unanswerable",
                 [f"What is the value of {z}?", f"What value does the bar for {z} show?"],
                 "none", None, range=[0, data["axis_max"]], params={"target": z})


def _line_ref(data, s):
    return f"the {s} line" if len(data["series"]) > 1 else "the line"


def line_peak(data, rng, mm):
    s = pick(rng, list(data["series"]))
    vals = data["series"][s]
    order = sorted(range(len(vals)), key=lambda i: vals[i], reverse=True)
    m = (vals[order[0]] - vals[order[1]]) / data["axis_max"]
    if m < mm:
        return None
    months = data["months"]
    ref = _line_ref(data, s)
    return QSpec("line.peak_month",
                 [f"In which month does {ref} reach its highest value?",
                  f"Which month shows the peak of {ref}?"],
                 "label", months[order[0]], choices=months,
                 distractors={"second_peak": months[order[1]]}, params={"series": s}, margin=m)


def line_value(data, rng, mm):
    s = pick(rng, list(data["series"]))
    i = randint(rng, 0, len(data["months"]) - 1)
    vals = data["series"][s]
    adj = [vals[j] for j in (i - 1, i + 1) if 0 <= j < len(vals)]
    others = [v[i] for k, v in data["series"].items() if k != s]
    ref = _line_ref(data, s)
    m = data["months"][i]
    return QSpec("line.value",
                 [f"What is the value of {ref} in {m}?", f"Read the value of {ref} at {m}."],
                 "number", vals[i], tol_off=0.05 * data["axis_max"],
                 range=[0, data["axis_max"]],
                 distractors={"adjacent_month": adj, "other_series": others},
                 params={"series": s, "month": m})


def line_top_series(data, rng, mm):
    if len(data["series"]) < 2:
        return None
    months = data["months"]
    i = randint(rng, 0, len(months) - 1)
    col = sorted(((v[i], k) for k, v in data["series"].items()), reverse=True)
    m = (col[0][0] - col[1][0]) / data["axis_max"]
    if m < mm:
        return None
    return QSpec("line.top_series",
                 [f"Which series has the highest value in {months[i]}?",
                  f"In {months[i]}, which line is on top?"],
                 "label", col[0][1], choices=list(data["series"]),
                 distractors={"second_series": col[1][1]}, params={"month": months[i]}, margin=m)


def line_crossings(data, rng, mm):
    names = list(data["series"])
    if len(names) < 2:
        return None
    a, b = sample(rng, names, 2)
    d = [x - y for x, y in zip(data["series"][a], data["series"][b])]
    closest = min(abs(v) for v in d) / data["axis_max"]
    if closest < 0.04:  # lines nearly touch at a data point: ambiguous
        return None
    n = sum(1 for i in range(len(d) - 1) if (d[i] > 0) != (d[i + 1] > 0))
    return QSpec("line.crossings",
                 [f"How many times do the {a} and {b} lines cross each other?",
                  f"Count the points where the {a} line and the {b} line intersect."],
                 "count", n, range=[0, len(d) - 1], params={"a": a, "b": b}, margin=closest,
                 min_margin=0.04)


def line_drop(data, rng, mm):
    s = pick(rng, list(data["series"]))
    v = data["series"][s]
    drops = sorted(((v[i - 1] - v[i], i) for i in range(1, len(v))), reverse=True)
    if drops[0][0] <= 0 or len(drops) < 2:
        return None
    m = (drops[0][0] - max(drops[1][0], 0)) / data["axis_max"]
    if m < mm:
        return None
    months = data["months"]
    ref = _line_ref(data, s)
    return QSpec("line.largest_drop",
                 [f"In which month did {ref} fall the most compared with the previous month?",
                  f"Which month shows the largest month-over-month decrease for {ref}?"],
                 "label", months[drops[0][1]], choices=months,
                 distractors={"second_largest_drop": months[drops[1][1]],
                              "previous_month": months[drops[0][1] - 1]},
                 params={"series": s}, margin=m)


def line_unanswerable(data, rng, mm):
    absent = MONTHS[len(data["months"]):]
    s = pick(rng, list(data["series"]))
    ref = _line_ref(data, s)
    if absent:
        m = pick(rng, absent)
        q = [f"What is the value of {ref} in {m}?", f"Read the value of {ref} at {m}."]
        params = {"series": s, "month": m}
    else:
        z = pick(rng, [n for n in SERIES_POOL if n not in data["series"]])
        m = pick(rng, data["months"])
        q = [f"What is the value of the {z} line in {m}?", f"Read the value of the {z} line at {m}."]
        params = {"series": z, "month": m}
    return QSpec("line.unanswerable", q, "none", None, range=[0, data["axis_max"]], params=params)


def pie_max(data, rng, mm):
    s = _sorted_items(data["values"])
    m = (s[0][1] - s[1][1]) / 100
    if m < mm:
        return None
    return QSpec("pie.max_label",
                 ["Which category has the largest share?", "Which slice of the pie is the biggest?"],
                 "label", s[0][0], choices=data["labels"],
                 distractors={"second_largest": s[1][0]}, margin=m)


def pie_min(data, rng, mm):
    s = _sorted_items(data["values"], reverse=False)
    m = (s[1][1] - s[0][1]) / 100
    if m < mm:
        return None
    return QSpec("pie.min_label",
                 ["Which category has the smallest share?", "Which slice of the pie is the smallest?"],
                 "label", s[0][0], choices=data["labels"],
                 distractors={"second_smallest": s[1][0]}, margin=m)


def pie_pct(data, rng, mm):
    x = pick(rng, data["labels"])
    return QSpec("pie.percent",
                 [f"What percentage of the total does {x} represent?",
                  f"What share of the pie is {x}, in percent?"],
                 "number", data["values"][x], tol_on=0.5, tol_off=4.0, range=[0, 100],
                 params={"target": x})


def pie_compare(data, rng, mm):
    labels = data["labels"]
    pairs = [(a, b) for a in labels for b in labels
             if a != b and abs(data["values"][a] - data["values"][b]) / 100 >= mm]
    if not pairs:
        return None
    a, b = pick(rng, pairs)
    ans = "yes" if data["values"][a] > data["values"][b] else "no"
    return QSpec("pie.compare",
                 [f"Is the {a} slice larger than the {b} slice?",
                  f"Does {a} have a bigger share than {b}?"],
                 "yesno", ans, params={"target": a, "other": b},
                 margin=abs(data["values"][a] - data["values"][b]) / 100)


def pie_unanswerable(data, rng, mm):
    z = pick(rng, [p for p in LABEL_POOLS[data["pool"]] if p not in data["labels"]])
    return QSpec("pie.unanswerable",
                 [f"What percentage of the total does {z} represent?",
                  f"What share of the pie is {z}, in percent?"],
                 "none", None, range=[0, 100], params={"target": z})


TEMPLATES: dict[str, list[Callable]] = {
    "bar": [bar_max, bar_min, bar_second, bar_value, bar_diff, bar_count_above, bar_unanswerable],
    "line": [line_peak, line_value, line_top_series, line_crossings, line_drop, line_unanswerable],
    "pie": [pie_max, pie_min, pie_pct, pie_compare, pie_unanswerable],
}


# --------------------------------------------------------------------------- independent recompute
# Deliberately separate from the templates: recomputes each answer from the stored chart data.

def recompute(template: str, data: dict, p: dict):
    kind, q = template.split(".", 1)
    if kind in ("bar", "pie"):
        v = data["values"]
        ranked = sorted(v, key=v.get, reverse=True)
        if q == "max_label":
            return ranked[0]
        if q == "min_label":
            return ranked[-1]
        if q == "second_label":
            return ranked[1]
        if q in ("value", "percent"):
            return v[p["target"]]
        if q == "diff":
            return v[p["target"]] - v[p["other"]]
        if q == "count_above":
            return len([x for x in v.values() if x > p["threshold"]])
        if q == "compare":
            return "yes" if v[p["target"]] > v[p["other"]] else "no"
        if q == "unanswerable":
            return None if p["target"] not in v else "PRESENT"
    if kind == "line":
        months, series = data["months"], data["series"]
        if q == "peak_month":
            vals = series[p["series"]]
            return months[vals.index(max(vals))]
        if q == "value":
            return series[p["series"]][months.index(p["month"])]
        if q == "top_series":
            i = months.index(p["month"])
            return max(series, key=lambda k: series[k][i])
        if q == "crossings":
            a, b = series[p["a"]], series[p["b"]]
            signs = [x > y for x, y in zip(a, b)]
            return sum(signs[i] != signs[i + 1] for i in range(len(signs) - 1))
        if q == "largest_drop":
            vals = series[p["series"]]
            drops = [vals[i - 1] - vals[i] for i in range(1, len(vals))]
            return months[drops.index(max(drops)) + 1]
        if q == "unanswerable":
            present = p["series"] in series and p["month"] in months
            return "PRESENT" if present else None
    raise KeyError(template)


# --------------------------------------------------------------------------- the family

@register
class ChartsFamily(TaskFamily):
    name = "charts"
    capability = "chart_reading"
    description = "Bar, line and pie charts; labels on/off pairs; descriptive, reasoning and unanswerable questions."

    # ---- dials
    def sample_dials(self, rng, item):
        difficulty = item.difficulty
        style = "hard" if difficulty == "extreme" else difficulty  # extreme = hard styling, tighter data dials
        subtypes = self.config.get("subtypes", ["bar", "line", "pie"])
        # Difficulty cycles every item; cycle subtypes every 3 items so each
        # subtype gets every difficulty in equal measure.
        sub = subtypes[(item.index // item.n_levels) % len(subtypes)]
        d: dict[str, Any] = {
            "subtype": sub,
            "font": pick(rng, render.FONTS),
            "palette": pick(rng, list(render.QUALITATIVE)),
            "label_pool": pick(rng, list(LABEL_POOLS)),
            "grid": coin(rng, 0.6),
            "labels_mode": self.config.get("labels_mode", "paired"),
        }
        if sub == "bar":
            d["n"] = randint(rng, *BAR_N[difficulty])
            d["gap"] = uniform(rng, *GAP[difficulty])
            d["min_gap"] = GAP[difficulty][0]
            d["orientation"] = "vertical" if style == "easy" else pick(rng, ["vertical", "horizontal"])
            d["rotation"] = {"easy": 0, "medium": pick(rng, [0, 30]), "hard": pick(rng, [30, 45, 60])}[style]
            d["unit"] = pick(rng, [1, 1, 5, 10])
            d["multicolor"] = coin(rng, 0.4)
        elif sub == "line":
            d["n_series"] = randint(rng, *LINE_SERIES[difficulty])
            d["n_points"] = randint(rng, *LINE_POINTS[difficulty])
            d["markers"] = {"easy": True, "medium": coin(rng), "hard": False}[style]
            d["similar_colors"] = difficulty in ("hard", "extreme") and coin(rng)
            d["volatility"] = {"easy": 12.0, "medium": 10.0, "hard": 8.0}[style]
        else:
            d["n"] = randint(rng, *PIE_N[difficulty])
            d["gap"] = uniform(rng, *PIE_GAP[difficulty])
            d["min_gap"] = PIE_GAP[difficulty][0]
            d["legend"] = {"easy": False, "medium": coin(rng), "hard": True}[style]
            d["similar_colors"] = difficulty in ("hard", "extreme")
            d["startangle"] = randint(rng, 0, 359)
        return d

    def _min_margin(self, sub, difficulty):
        if sub == "line":
            return LINE_MIN_GAP[difficulty]
        return (PIE_GAP if sub == "pie" else GAP)[difficulty][0]

    # ---- data
    def _bar_data(self, rng, d):
        n, unit = d["n"], d["unit"]
        lo, hi = max(d["min_gap"], d["gap"] * 0.85), d["gap"] * 1.15
        vals = None
        for _ in range(5000):
            v = sorted((randint(rng, 5, 100) for _ in range(n)), reverse=True)
            if any(v[i] - v[i + 1] < 2 for i in range(n - 1)):
                continue
            axis = render.nice_ceil(v[0] * 1.12)
            if lo <= (v[0] - v[1]) / axis <= max(hi, lo + 0.01):
                vals = v
                break
        if vals is None:  # deterministic fallback: evenly spaced below a top bar
            g = max(2, round(d["gap"] * 100))
            vals = [100] + [100 - g - i * max(2, (90 - g) // max(1, n - 1)) for i in range(n - 1)]
        vals = [x * unit for x in vals]
        labels = sample(rng, LABEL_POOLS[d["label_pool"]], n)
        order = rng.permutation(n)
        values = {labels[i]: vals[int(order[i])] for i in range(n)}
        return {"labels": labels, "values": values, "unit": unit, "pool": d["label_pool"],
                "orientation": d["orientation"], "axis_max": render.nice_ceil(max(vals) * 1.12),
                "title": pick(rng, TITLES["bar"]), "ylabel": pick(rng, Y_LABELS)}

    def _line_data(self, rng, d):
        names = sample(rng, SERIES_POOL, d["n_series"])
        series = {}
        for s in names:
            v = [uniform(rng, 25, 75)]
            for _ in range(d["n_points"] - 1):
                v.append(min(95, max(5, v[-1] + float(rng.normal(0, d["volatility"])))))
            series[s] = [int(round(x)) for x in v]
        top = max(max(v) for v in series.values())
        return {"months": MONTHS[: d["n_points"]], "series": series,
                "axis_max": render.nice_ceil(top * 1.1), "title": pick(rng, TITLES["line"]),
                "ylabel": pick(rng, Y_LABELS)}

    def _pie_data(self, rng, d):
        n = d["n"]
        lo, hi = max(d["min_gap"], d["gap"] * 0.8) * 100, d["gap"] * 100 * 1.25 + 1
        v = None
        for _ in range(5000):
            w = rng.dirichlet(np.ones(n) * 2.0)
            c = [int(round(x * 100)) for x in w]
            c[int(np.argmax(c))] += 100 - sum(c)
            c = sorted(c, reverse=True)
            if c[-1] < 4 or len(set(c)) < n:
                continue
            if lo <= c[0] - c[1] <= hi:
                v = c
                break
        if v is None:
            base = [100 // n] * n
            base[0] += 100 - sum(base) + 4
            base[-1] -= 4
            v = sorted(base, reverse=True)
        labels = sample(rng, LABEL_POOLS[d["label_pool"]], n)
        order = rng.permutation(n)
        values = {labels[i]: v[int(order[i])] for i in range(n)}
        return {"labels": labels, "values": values, "pool": d["label_pool"],
                "title": pick(rng, TITLES["pie"])}

    # ---- rendering
    def _render(self, sub, data, d, labeled, ctx, png, svg):
        fig, ax = render.new_figure(ctx.render, d["font"])
        info: dict[str, Any] = {}
        if sub == "bar":
            info = self._render_bar(fig, ax, data, d, labeled)
        elif sub == "line":
            info = self._render_line(fig, ax, data, d)
        else:
            info = self._render_pie(fig, ax, data, d, labeled)
        render.apply_font(fig, d["font"])
        render.save_figure(fig, png, svg, ctx.render.get("dpi", 100))
        return info

    def _render_bar(self, fig, ax, data, d, labeled):
        labels = data["labels"]
        vals = [data["values"][k] for k in labels]
        n = len(labels)
        cols = render.palette(d["palette"], n) if d["multicolor"] else [render.palette(d["palette"], 1)[0]] * n
        vertical = data["orientation"] == "vertical"
        if vertical:
            bars = ax.bar(range(n), vals, color=cols, width=0.65)
            ax.set_xticks(range(n))
            ax.set_xticklabels(labels)
            ax.set_ylim(0, data["axis_max"])
            ax.set_ylabel(data["ylabel"])
            ticks = ax.get_xticklabels()
        else:
            bars = ax.barh(range(n), vals, color=cols, height=0.65)
            ax.set_yticks(range(n))
            ax.set_yticklabels(labels)
            ax.invert_yaxis()
            ax.set_xlim(0, data["axis_max"])
            ax.set_xlabel(data["ylabel"])
            ticks = ax.get_yticklabels()
        for b, lab in zip(bars, labels):
            b.set_gid(f"bar::{lab}")
        if d["grid"]:
            ax.grid(axis="y" if vertical else "x", alpha=0.4)
            ax.set_axisbelow(True)
        ax.set_title(data["title"])
        vtexts = ax.bar_label(bars, labels=[f"{v:g}" for v in vals], padding=2, fontsize=9) if labeled else []
        rotation, overlap = d["rotation"], True
        for rot in ([rotation, 45, 90] if vertical else [0]):
            if vertical:
                for t in ticks:
                    t.set_rotation(rot)
                    t.set_ha("right" if 0 < rot < 90 else "center")
            fig.tight_layout()
            overlap = render.texts_overlap(fig, list(ticks) + list(vtexts))
            rotation = rot
            if not overlap:
                break
        return {"rotation": rotation, "overlap": overlap}

    def _render_line(self, fig, ax, data, d):
        names = list(data["series"])
        cols = render.palette(d["palette"], len(names), similar=d["similar_colors"])
        x = list(range(len(data["months"])))
        for s, c in zip(names, cols):
            ax.plot(x, data["series"][s], color=c, linewidth=2, label=s, gid=f"line::{s}",
                    marker="o" if d["markers"] else None, markersize=4)
        ax.set_xticks(x)
        ax.set_xticklabels(data["months"])
        ax.set_ylim(0, data["axis_max"])
        ax.set_ylabel(data["ylabel"])
        ax.set_title(data["title"])
        if d["grid"]:
            ax.grid(alpha=0.4)
            ax.set_axisbelow(True)
        if len(names) > 1:
            ax.legend(loc="best", fontsize=9)
        fig.tight_layout()
        overlap = render.texts_overlap(fig, ax.get_xticklabels())
        return {"overlap": overlap}

    def _render_pie(self, fig, ax, data, d, labeled):
        labels = data["labels"]
        vals = [data["values"][k] for k in labels]
        cols = render.palette(d["palette"], len(labels), similar=d["similar_colors"])
        start, overlap, texts = d["startangle"], True, []
        for attempt in range(8):
            ax.clear()
            res = ax.pie(vals, labels=None if d["legend"] else labels, colors=cols,
                         startangle=start, counterclock=False,
                         autopct=(lambda p: f"{p:.0f}%") if labeled else None,
                         pctdistance=0.72, wedgeprops={"edgecolor": "white"})
            wedges = res[0]
            texts = list(res[1]) + (list(res[2]) if labeled else [])
            for w, lab in zip(wedges, labels):
                w.set_gid(f"wedge::{lab}")
            ax.set_aspect("equal")
            ax.set_title(data["title"])
            if d["legend"]:
                ax.legend(wedges, labels, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=9)
            fig.tight_layout()
            overlap = render.texts_overlap(fig, texts)
            if not overlap:
                break
            start = (start + 37) % 360
        return {"startangle": start, "overlap": overlap}

    # ---- generate
    def generate(self, rng, dials, ctx, item):
        sub = dials["subtype"]
        mm = self._min_margin(sub, item.difficulty)
        k = int(self.config.get("questions_per_image", 3))
        # Resample (deterministically) until the data supports k unambiguous questions.
        best = None
        for _ in range(30):
            data = _py(getattr(self, f"_{sub}_data")(rng, dials))
            specs = [s for s in (t(data, rng, mm) for t in TEMPLATES[sub]) if s is not None]
            n_ok = sum(s.atype != "none" for s in specs)
            if best is None or n_ok > best[0]:
                best = (n_ok, data, specs)
            if n_ok >= k:
                break
        _, data, specs = best
        unans = [s for s in specs if s.atype == "none"]
        others = [s for s in specs if s.atype != "none"]
        chosen = sample(rng, others, min(k, len(others)))
        if unans and coin(rng, float(self.config.get("unanswerable_rate", 0.2))):
            if len(chosen) >= k:
                chosen[-1] = unans[0]
            else:
                chosen.append(unans[0])

        mode = dials["labels_mode"]
        if sub != "line" and mode == "paired":
            variants = [("L", True), ("U", False)]
        else:
            variants = [("", sub != "line" and mode == "on")]

        tasks: list[Task] = []
        for suffix, labeled in variants:
            img_id = item.base_id + (f"-{suffix}" if suffix else "")
            png = ctx.image_dir / f"{img_id}.png"
            svg = ctx.svg_dir / f"{img_id}.svg"
            info = self._render(sub, data, dials, labeled, ctx, png, svg)
            for j, s in enumerate(chosen):
                tasks.append(self.make_task(
                    item, dials,
                    id=f"{img_id}-q{j}", subtype=sub, template=s.template,
                    image=f"images/{img_id}.png", svg=f"svg/{img_id}.svg",
                    questions=s.questions,
                    answer=Answer(s.atype, _py(s.value), s.tol_on if labeled else s.tol_off,
                                  s.choices, s.range),
                    distractors=_py(s.distractors),
                    pair={"id": f"{item.base_id}-q{j}", "role": "labels_on" if labeled else "labels_off"}
                    if len(variants) > 1 else None,
                    meta={"labeled": labeled, "params": _py(s.params), "margin": s.margin,
                          "min_margin": s.min_margin if s.min_margin is not None else mm,
                          "data": data, "render": info},
                ))
        return tasks

    # ---- verify
    def _svg_check(self, task, ctx) -> Check:
        """Re-derive the answer from shapes measured in the rendered SVG."""
        from vtf.verify.svg_chart import chart_values

        m = task.meta
        try:
            measured = chart_values(m["data"], task.subtype, ctx.root / task.svg)
            r = recompute(task.template, measured, m["params"])
        except Exception as e:  # noqa: BLE001
            return Check("svg_rederived", False, f"error: {e}")
        a = task.answer.value
        if task.answer.type in ("number",):
            tol = 1.0 if task.subtype == "pie" else 0.01 * m["data"].get("axis_max", 100)
            ok = r is not None and abs(r - a) <= tol
        else:
            ok = r == a
        shown = f"{r:.2f}" if isinstance(r, float) else repr(r)
        return Check("svg_rederived", ok, f"from drawn shapes={shown} stored={a!r}")

    def verify(self, task, ctx):
        m = task.meta
        checks = []
        try:
            r = recompute(task.template, m["data"], m["params"])
            a = task.answer.value
            ok = (abs(r - a) < 1e-9) if isinstance(a, (int, float)) and isinstance(r, (int, float)) else r == a
            checks.append(Check("answer_recomputed", ok, f"recomputed={r!r} stored={a!r}"))
        except Exception as e:  # noqa: BLE001
            checks.append(Check("answer_recomputed", False, f"error: {e}"))
        if m.get("margin") is not None:
            checks.append(Check("margin_guard", m["margin"] >= m["min_margin"] - 1e-9,
                                f"margin={m['margin']:.3f} min={m['min_margin']:.3f}"))
        checks.append(Check("no_text_overlap", not m["render"].get("overlap", False)))
        checks.append(self._svg_check(task, ctx))
        if task.answer.type == "label":
            checks.append(Check("answer_in_choices", task.answer.value in (task.answer.choices or [])))
        if task.subtype == "pie":
            checks.append(Check("slices_visible", min(m["data"]["values"].values()) >= 4))
        return checks
