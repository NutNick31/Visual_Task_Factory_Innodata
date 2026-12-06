"""Analysis behind the report: statistics, paired experiments, breaking points, diagnosis,
recommendations, variation metrics and validation evidence. Pure data in, plain dicts out."""

from __future__ import annotations

import copy
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from vtf.pipeline import read_jsonl

LEVELS = ["easy", "medium", "hard", "extreme"]
BASELINES = ("oracle", "random", "majority")
WEAK = 0.75  # accuracy below this at some level marks a breaking point

ERROR_DESC = {
    "off_by_one": "Count is one too many or too few",
    "wrong_value": "Number is far from the answer",
    "imprecise": "Number is close, but outside the tolerance",
    "adjacent_bar": "Read the value of a neighbouring bar",
    "adjacent_month": "Read the value at a neighbouring month",
    "other_series": "Read the value of a different line",
    "highest": "Picked the highest item instead of the asked one",
    "second_highest": "Picked the runner-up instead of the maximum",
    "third_highest": "Picked the third-highest item",
    "lowest": "Picked the lowest item",
    "second_lowest": "Picked the runner-up instead of the minimum",
    "second_largest": "Picked the runner-up slice",
    "second_smallest": "Picked the runner-up slice",
    "second_peak": "Picked the second-highest point of the line",
    "second_series": "Picked the runner-up line",
    "second_largest_drop": "Picked the second-largest drop",
    "previous_month": "Off by one month on the x-axis",
    "wrong_label": "Picked an unrelated category",
    "invalid_label": "Answered with a label that is not in the image",
    "wrong_yesno": "Wrong yes/no judgement",
    "hallucination": "Answered a question about something that is not in the image",
    "false_refusal": "Said NONE although the answer is in the image",
    "format_error": "No parsable answer",
    "prior_bias": "Gave the familiar, memorised count instead of what is shown",
    "familiar_five": "Answered 5 (the familiar Olympic-rings count)",
    "counted_lines": "Counted grid lines instead of cells",
    "swapped_rows_cols": "Swapped rows and columns",
    "counted_all_of_shape": "Counted every shape of that kind, ignoring colour",
    "counted_all_of_color": "Counted every shape of that colour, ignoring kind",
    "chose_shorter": "Picked the shorter line",
}

CHECK_DESC = {
    "image_exists": "The image file the task points to exists",
    "has_question": "Every phrasing of the question is non-empty",
    "answer_type_valid": "The answer has a known type (number, count, label, yes/no, none)",
    "answer_in_range": "A numeric answer lies inside its declared range",
    "answer_in_choices": "The answer is one of the offered choices",
    "label_choices_present": "A label answer is one of the labels shown in the image",
    "distractors_differ": "No recorded wrong answer equals the correct answer",
    "answer_recomputed": "Answer recomputed from the generating data by separate code",
    "svg_rederived": "Answer re-derived from shapes measured in the rendered SVG",
    "deterministic": "Regenerating from the seed gives a byte-identical image",
    "margin_guard": "Compared items differ by at least the minimum margin (no near-ties)",
    "no_text_overlap": "No two text labels overlap",
    "pixel_components": "Blob count in the PNG matches overlap / no-overlap",
    "pixel_object_count": "Every object is visible as its own blob in the PNG",
    "pixel_line_scan": "A scan line across the PNG crosses the expected number of grid lines",
    "pixel_square_scan": "A scan line across the board finds the expected number of squares",
    "pixel_square_count": "Nested outlines in the PNG equal the answer",
    "pixel_rings_connected": "Overlapping rings form one connected shape in the PNG",
    "pixel_pip_count": "Black blobs on the die equal the answer",
    "pixel_lamp_count": "Coloured blobs on the traffic light equal the answer",
    "pixel_tip_count": "Peaks in the star's radial profile equal the answer",
    "pixel_dot_count": "Dots found inside the asked cell equal the answer",
    "pixel_length_order": "Ink pixels per line give the same longer/shorter order",
    "pixel_dot_visible": "The dot is visible at its location",
    "gap_guard": "Circle boundary gap or overlap is at least 3 px",
    "boundary_guard": "Dot is clear of the shape's outline",
    "separation_guard": "Lines are well apart at every vertex",
    "rings_distinct": "Ring centres are distinct",
    "single_anomaly": "Exactly one grid cell breaks the pattern",
    "slices_visible": "Every pie slice is at least 4%",
    "all_objects_placed": "Every requested object was placed without overlap",
}



def check_desc(name: str) -> str:
    if name.startswith("pixels_") and name.endswith("_visible"):
        return f"The {name[7:-8]} shape asked about is visible in the PNG"
    return CHECK_DESC.get(name, "")

def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def acc(rows) -> float | None:
    return sum(r["correct"] for r in rows) / len(rows) if rows else None


# --------------------------------------------------------------------------- model naming
# Any model name works. "openai:gpt-6-luna[effort=low,detail=auto]" is shown as "gpt-6-luna + reasoning";
# the same model at a low image detail as "gpt-6-luna · low-res". Variants are compared with their base.

PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2", "#d6336c", "#0b7285", "#8f5b00"]
GRAY = "#8a8a8a"
_COLORS: dict[str, str] = {}
REASONING, LOWRES = " + reasoning", " · low-res"


def parse_name(model: str) -> tuple[str, str, dict]:
    """'provider:model[k=v,...]' -> (provider, model, options)."""
    base, _, opts = model.partition("[")
    prov, _, mid = base.partition(":")
    o = dict(kv.split("=", 1) for kv in opts.rstrip("]").split(",") if "=" in kv)
    return prov, mid or prov, o


def display(model: str) -> str:
    if model in BASELINES:
        return model
    _, mid, o = parse_name(model)
    name = mid
    if o.get("effort") not in (None, "", "none"):
        name += REASONING
    if o.get("detail") == "low":
        name += LOWRES
    return name


def is_aux(name: str) -> bool:
    return "token cap)" in name


def base_of(name: str) -> str:
    return name.split(" (")[0].replace(REASONING, "").replace(LOWRES, "")


def assign_colors(names) -> None:
    """Colour follows the model, in a fixed order: base models first, then their variants."""
    _COLORS.clear()
    real = sorted({n for n in names if n not in BASELINES and not is_aux(n)},
                  key=lambda n: (n != base_of(n), n))
    for i, n in enumerate(real):
        _COLORS[n] = PALETTE[i] if i < len(PALETTE) else GRAY


def color(name: str) -> str:
    return _COLORS.get(name, _COLORS.get(display(name), GRAY))


BASE_MODELS: list[str] = []  # filled by set_models(): the plain models (no reasoning / low-res variant)


def set_models(datasets) -> list[str]:
    names = {n for d in datasets for n in d.results}
    assign_colors(names)
    BASE_MODELS[:] = sorted(n for n in names if n not in BASELINES and not is_aux(n) and base_of(n) == n)
    return BASE_MODELS


# Datasets play a role in the analysis by suite name.
ROLES = {"standard": "main", "quick": "main", "demo": "main", "stress": "stress",
         "counting": "counting", "count_sweep": "counting"}


def role(ds) -> str:
    return ROLES.get(ds.manifest.get("suite") or ds.name, "other")


def by_role(datasets, r: str):
    for d in datasets:
        if role(d) == r:
            return d
    return None


# --------------------------------------------------------------------------- loading

@dataclass
class Dataset:
    name: str
    root: Path
    manifest: dict
    tasks: dict
    verification: list
    results: dict = field(default_factory=dict)  # display name -> rows


def load_dataset(root: Path) -> Dataset:
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    tasks = {t["id"]: t for t in read_jsonl(root / "tasks.jsonl")}
    ds = Dataset(root.name, root, manifest, tasks, read_jsonl(root / "verification.jsonl"))
    runs = defaultdict(list)
    for p in sorted((root / "results").glob("*.jsonl")):
        rows = read_jsonl(p)
        if rows:
            for r in rows:
                t = tasks.get(r["task_id"], {})
                r["family"] = t.get("family", r.get("family"))
            runs[display(rows[0]["model"])].append(rows)
    for name, group in runs.items():
        # the same setting run with several output-token caps: the largest cap keeps the name
        group.sort(key=lambda rows: -int(parse_name(rows[0]["model"])[2].get("max_tokens", 400)))
        ds.results[name] = group[0]
        for rows in group[1:]:
            cap = parse_name(rows[0]["model"])[2].get("max_tokens", 400)
            ds.results[f"{name} ({cap}-token cap)"] = rows
    return ds


def primary(rows: list[dict]) -> list[dict]:
    """One answer per task: the first question wording."""
    return [r for r in rows if r["variant"] == 0]


# --------------------------------------------------------------------------- overview

def overview(datasets: list[Dataset]) -> list[dict]:
    out = []
    for ds in datasets:
        for name, rows in ds.results.items():
            rows0 = primary(rows)
            k, n = sum(r["correct"] for r in rows0), len(rows0)
            lo, hi = wilson(k, n)
            out.append({"dataset": ds.name, "model": name, "n": n, "acc": k / n if n else 0,
                        "lo": lo, "hi": hi, "chance": sum(r["chance"] for r in rows0) / max(1, n),
                        "cost": sum(r.get("cost_usd", 0) for r in rows), "calls": len(rows),
                        "baseline": name in BASELINES, "aux": is_aux(name)})
    return out


def level_table(datasets: list[Dataset], models=None) -> dict:
    """(family, subtype) -> model -> level -> (k, n). Main + stress sets combined."""
    tab: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: [0, 0])))
    for ds in datasets:
        if role(ds) == "counting":
            continue
        for m in models or BASE_MODELS:
            for r in primary(ds.results.get(m, [])):
                cell = tab[(r["family"], r["subtype"])][m][r["difficulty"]]
                cell[0] += int(r["correct"])
                cell[1] += 1
    return tab


def breaking_point(levels: dict) -> str | None:
    for lv in LEVELS:
        k, n = levels.get(lv, [0, 0])
        if n >= 3 and k / n < WEAK:
            return lv
    return None


def count_curve(ds: Dataset) -> dict:
    """model -> list of (bin label, k, n, mean signed error) for the counting sweep."""
    bins = [(5, 8), (9, 12), (13, 16), (17, 20)]
    out = {}
    for m, rows in ds.results.items():
        if m in BASELINES:
            continue
        series = []
        for lo, hi in bins:
            rs = [r for r in rows if lo <= r["answer"] <= hi]
            errs = [float(r["value"]) - r["answer"] for r in rs if r["value"] is not None and not r["correct"]]
            series.append((f"{lo}–{hi}", sum(r["correct"] for r in rs), len(rs),
                           sum(1 for e in errs if e > 0), len(errs)))
        out[m] = series
    return out


# --------------------------------------------------------------------------- paired experiments

def _by_task(rows):
    return {(r["task_id"], r["variant"]): r for r in rows}


def _compare(name, question, model, a_label, b_label, pairs, note=""):
    """pairs: list of (a_correct, b_correct)."""
    n = len(pairs)
    if n == 0:
        return None
    a = sum(x for x, _ in pairs) / n
    b = sum(y for _, y in pairs) / n
    return {"name": name, "question": question, "model": model, "a_label": a_label, "b_label": b_label,
            "n": n, "a": a, "b": b, "delta": b - a,
            "fixed": sum(1 for x, y in pairs if not x and y), "broke": sum(1 for x, y in pairs if x and not y),
            "note": note}


def experiments(datasets: list[Dataset]) -> list[dict]:
    exps = []
    demo, stress = by_role(datasets, "main"), by_role(datasets, "stress")

    # Labels on vs off (same chart data, printed values removed)
    if demo:
        for m in BASE_MODELS:
            groups = defaultdict(dict)
            for r in primary(demo.results.get(m, [])):
                if r.get("pair") and r["pair"]["role"] in ("labels_on", "labels_off"):
                    groups[r["pair"]["id"]][r["pair"]["role"]] = r["correct"]
            pairs = [(g["labels_on"], g["labels_off"]) for g in groups.values() if len(g) == 2]
            e = _compare("Printed values removed", "Does the model read printed numbers or the chart geometry?",
                         m, "values printed", "values removed", pairs)
            if e:
                exps.append(e)

    # Control vs counterfactual
    for m in BASE_MODELS:
        pairs, bias, cf_err = [], 0, 0
        for ds in (demo, stress):
            if not ds:
                continue
            groups = defaultdict(dict)
            for r in primary(ds.results.get(m, [])):
                if r["family"] == "counterfactual":
                    groups[(ds.name, r["pair"]["id"], r["template"])].setdefault(r["pair"]["role"], r)
            for g in groups.values():
                if "control" in g and "counterfactual" in g:
                    pairs.append((g["control"]["correct"], g["counterfactual"]["correct"]))
                    if not g["counterfactual"]["correct"]:
                        cf_err += 1
                        bias += g["counterfactual"]["error_type"] == "prior_bias"
        e = _compare("Familiar object edited", "Does the model answer from memory instead of looking?",
                     m, "familiar object", "edited object", pairs,
                     note=f"{bias} of {cf_err} errors on edited objects gave the memorised count" if cf_err else "no errors on edited objects")
        if e:
            exps.append(e)

    # Question wording
    if demo:
        for m in BASE_MODELS:
            t = _by_task(demo.results.get(m, []))
            pairs = [(t[(tid, 0)]["correct"], t[(tid, 1)]["correct"]) for (tid, v) in t if v == 0 and (tid, 1) in t]
            e = _compare("Question reworded", "Is the answer stable when the question is phrased differently?",
                         m, "wording 1", "wording 2", pairs)
            if e:
                exps.append(e)

    # Resolution
    for m in BASE_MODELS:
        if demo and m + LOWRES in demo.results and m in demo.results:
            a = _by_task(demo.results[m])
            b = _by_task(demo.results[m + LOWRES])
            pairs = [(a[k]["correct"], b[k]["correct"]) for k in b if k in a]
            e = _compare("Lower image resolution", "Are failures caused by image resolution?",
                         m, "full resolution", "low detail (512 px)", pairs)
            if e:
                exps.append(e)

    # Reasoning
    for ds, base in [(d, m) for d in datasets for m in BASE_MODELS]:
        reasoning = base + REASONING
        if reasoning in ds.results and base in ds.results:
            a = _by_task(ds.results[base])
            b = _by_task(ds.results[reasoning])
            pairs = [(a[k]["correct"], b[k]["correct"]) for k in b if k in a]
            ca = sum(r["cost_usd"] for r in ds.results[base]) / max(1, len(ds.results[base]))
            cb = sum(r["cost_usd"] for r in ds.results[reasoning]) / max(1, len(ds.results[reasoning]))
            capinfo = None
            note = f"{ds.name} set · cost per question ${ca:.5f} → ${cb:.5f} ({cb / ca:.1f}×)" if ca else ds.name
            for cname, capped in ds.results.items():
                if is_aux(cname) and cname.startswith(reasoning + " ("):
                    cap = cname.split("(")[1].split("-")[0]
                    top = parse_name(ds.results[reasoning][0]["model"])[2].get("max_tokens", 400)
                    cut = sum(1 for r in capped if not r["raw"].strip())
                    ccap = sum(r["correct"] for r in capped) / len(capped)
                    note += (f" · with a {cap}-token output cap {cut} of {len(capped)} answers were cut off "
                             f"mid-reasoning and accuracy was {100 * ccap:.0f}%; the result shown uses a "
                             f"{top}-token cap")
                    capinfo = (int(cap), cut, len(capped), ccap)
            e = _compare("Reasoning turned on", "Does letting the model think fix perception errors?",
                         base, "direct answer", "reasoning (effort=low)", pairs, note=note)
            if e:
                e["dataset"], e["capped"], e["cost_ratio"] = ds.name, capinfo, (cb / ca if ca else None)
                exps.append(e)
    return exps


def subtype_deltas(datasets: list[Dataset], base: str, variant: str) -> dict:
    """(family, subtype) -> (acc base, acc variant, n) over tasks answered by both."""
    out = defaultdict(lambda: [0, 0, 0])
    for ds in datasets:
        if variant not in ds.results or base not in ds.results:
            continue
        a = _by_task(ds.results[base])
        for k, r in _by_task(ds.results[variant]).items():
            if k in a:
                c = out[(r["family"], r["subtype"])]
                c[0] += a[k]["correct"]
                c[1] += r["correct"]
                c[2] += 1
    return {k: (v[0] / v[2], v[1] / v[2], v[2]) for k, v in out.items() if v[2]}


# --------------------------------------------------------------------------- errors

def error_profile(datasets: list[Dataset], models) -> dict:
    out = {}
    for m in models:
        c = Counter()
        for ds in datasets:
            for r in primary(ds.results.get(m, [])):
                if not r["correct"]:
                    c[r["error_type"]] += 1
        out[m] = c
    return out


# --------------------------------------------------------------------------- diagnosis + recommendations

def recommendations(datasets: list[Dataset]) -> list[dict]:
    tab = level_table(datasets)
    reasoning = {m: subtype_deltas(datasets, m, f"{m} + reasoning") for m in BASE_MODELS}
    lowres = {m: subtype_deltas(datasets, m, m + LOWRES) for m in BASE_MODELS}
    exps = {(e["name"], e["model"]): e for e in experiments(datasets)}
    sw = by_role(datasets, "counting")
    sweep = count_curve(sw) if sw else {}
    recs = []
    for (fam, sub), models in tab.items():
        for m in BASE_MODELS:
            levels = models.get(m)
            if not levels:
                continue
            bp = breaking_point(levels)
            if bp is None:
                continue
            k = sum(v[0] for v in levels.values())
            n = sum(v[1] for v in levels.values())
            worst = min((v[0] / v[1], lv) for lv, v in levels.items() if v[1] >= 3)
            errs = Counter()
            over = under = 0
            for ds in datasets:
                for r in primary(ds.results.get(m, [])):
                    if r["family"] == fam and r["subtype"] == sub and not r["correct"]:
                        errs[r["error_type"]] += 1
                        if r["answer_type"] == "count" and r["value"] is not None:
                            over += float(r["value"]) > r["answer"]
                            under += float(r["value"]) < r["answer"]
            diag, fixes = [], []
            total_err = sum(errs.values())
            if total_err:
                top, cnt = errs.most_common(1)[0]
                diag.append(f"Most common error: {ERROR_DESC.get(top, top).lower()} ({cnt} of {total_err}).")
            if over + under >= 3:
                diag.append(f"Counting errors are {'over-counts' if over >= under else 'under-counts'} "
                            f"({max(over, under)} of {over + under}).")
            rd = reasoning[m].get((fam, sub))
            if rd and rd[2] >= 3:
                d = rd[1] - rd[0]
                if d >= 0.10:
                    fixes.append(f"Turn reasoning on for this task type: {100 * rd[0]:.0f}% → {100 * rd[1]:.0f}% "
                                 f"on {rd[2]} paired questions.")
                elif d <= -0.15:
                    fixes.append(f"Keep reasoning off here: it lowered accuracy {100 * rd[0]:.0f}% → {100 * rd[1]:.0f}% "
                                 f"({rd[2]} questions; small sample, confirm before relying on it).")
                elif abs(d) < 0.10 and rd[0] < 0.9:  # only meaningful when direct answers were failing
                    diag.append(f"Reasoning made little difference ({100 * rd[0]:.0f}% → {100 * rd[1]:.0f}%), "
                                "so the limit is perceptual rather than a reasoning shortcut.")
            ld = lowres[m].get((fam, sub))
            if ld and ld[2] >= 3 and ld[0] - ld[1] >= 0.10:
                fixes.append(f"Send full-resolution images: low detail costs {100 * (ld[0] - ld[1]):.0f} points here.")
            if fam == "charts":
                e = exps.get(("Printed values removed", m))
                if e and e["a"] - e["b"] >= 0.10:
                    diag.append(f"Chart accuracy drops {100 * (e['a'] - e['b']):.0f} points when printed values are "
                                "removed: the model leans on reading text.")
                    fixes.append("Fine-tune on charts without printed values so the model learns to read geometry.")
            if "prior_bias" in errs:
                fixes.append("Add counterfactual training images (familiar objects with altered counts).")
            if errs.get("counted_lines"):
                fixes.append("Grid errors include counting lines instead of cells: add grid-counting examples with explicit cell counts.")
            if fam == "counting" and sub == "disjoint" and m in sweep:
                pts = [f"{b}: {100 * kk / nn:.0f}%" for b, kk, nn, _, _ in sweep[m] if nn]
                diag.append("Counting sweep (target objects): " + ", ".join(pts) + ".")
            fixes.append(f"Generate targeted training/eval data at the breaking point: "
                         f"<code>vtf generate --families {fam} --subtypes {sub} --difficulties "
                         f"{','.join(LEVELS[LEVELS.index(bp):])} --images 500 --dataset out/train_{sub}</code>")
            recs.append({"model": m, "family": fam, "subtype": sub, "breaking": bp, "worst": worst,
                         "acc": k / n, "n": n, "diagnosis": diag, "fixes": fixes})
    recs.sort(key=lambda r: (r["worst"][0], r["model"]))
    return recs


# --------------------------------------------------------------------------- validation

def validation(datasets: list[Dataset]) -> dict:
    per_ds, checks, rejected = [], defaultdict(lambda: [0, 0]), []
    for ds in datasets:
        if not ds.verification:
            continue
        passed = sum(r["passed"] for r in ds.verification)
        per_ds.append({"dataset": ds.name, "tasks": len(ds.verification), "passed": passed,
                       "images": ds.manifest.get("num_images")})
        for r in ds.verification:
            for c in r["checks"]:
                checks[c["name"]][0] += int(c["passed"])
                checks[c["name"]][1] += 1
            if not r["passed"]:
                bad = [c for c in r["checks"] if not c["passed"]]
                rejected.append({"dataset": ds.name, "id": r["id"],
                                 "why": "; ".join(f"{c['name']}: {c['detail']}" for c in bad)})
    baselines = []
    for ds in datasets:
        row = {"dataset": ds.name}
        for b in BASELINES:
            rs = primary(ds.results.get(b, []))
            if rs:
                row[b] = acc(rs)
                row["chance"] = sum(r["chance"] for r in rs) / len(rs)
        if len(row) > 1:
            baselines.append(row)
    return {"datasets": per_ds, "checks": dict(checks), "rejected": rejected, "baselines": baselines}


def corruption_test(ds: Dataset) -> dict:
    """Corrupt every answer and count how many corrupted tasks the verifier rejects."""
    from vtf.core.family import Context, get_family
    from vtf.core.task import Task

    ctx = Context(ds.root, ds.manifest.get("render", {}))
    fams = {}
    out = defaultdict(lambda: [0, 0])
    for d in ds.tasks.values():
        t = Task.from_dict(d)
        a = t.answer
        if a.type == "none":
            continue
        bad = copy.deepcopy(t)
        if a.type == "count":
            bad.answer.value = a.value + 1
        elif a.type == "number":
            bad.answer.value = a.value + 10 * max(a.tolerance, 1) + 0.2 * (a.range[1] if a.range else 100)
        elif a.type == "label":
            bad.answer.value = next(c for c in a.choices if c != a.value)
        else:
            bad.answer.value = "no" if a.value == "yes" else "yes"
        fam = fams.setdefault(t.family, get_family(t.family, ds.manifest.get("family_config", {}).get(t.family, {})))
        caught = not all(c.passed for c in fam.verify(bad, ctx))
        out[t.family][0] += caught
        out[t.family][1] += 1
    return dict(out)


# --------------------------------------------------------------------------- variation

HASH_SIDE = 16          # 256-bit difference hash; 8x8 is too coarse for sparse drawings on white
NEAR_DUP_BITS = 8


def _dhash(path: Path) -> int:
    from PIL import Image

    img = Image.open(path).convert("L").resize((HASH_SIDE + 1, HASH_SIDE))
    a = np.asarray(img, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def _entropy(counter: Counter) -> float:
    n = sum(counter.values())
    if n == 0 or len(counter) < 2:
        return 0.0
    h = -sum(c / n * math.log2(c / n) for c in counter.values())
    return h / math.log2(len(counter))


def variation(ds: Dataset) -> list[dict]:
    by_fam = defaultdict(list)
    for t in ds.tasks.values():
        by_fam[t["family"]].append(t)
    rows = []
    for fam, ts in sorted(by_fam.items()):
        item_of = {t["image"]: t["item_index"] for t in ts}
        answers_of = defaultdict(set)
        for t in ts:
            answers_of[t["image"]].add((t["template"], str(t["answer"]["value"])))
        images = sorted(item_of)
        shas = {t["image_sha256"] for t in ts}
        hashes = [_dhash(ds.root / im) for im in images]
        # pairs rendered from the same item on purpose (labels on/off, control vs edited) are not duplicates
        pairs = [(bin(hashes[i] ^ hashes[j]).count("1"), item_of[images[i]] == item_of[images[j]])
                 for i in range(len(images)) for j in range(i + 1, len(images))]
        dists = [d for d, same in pairs if not same]
        close = [(images[i], images[j]) for i in range(len(images)) for j in range(i + 1, len(images))
                 if item_of[images[i]] != item_of[images[j]]
                 and bin(hashes[i] ^ hashes[j]).count("1") <= NEAR_DUP_BITS]
        # a look-alike only matters if it also asks the same thing with the same answer
        near = sum(1 for a, b in close if answers_of[a] & answers_of[b])
        lookalike = len(close)
        templates = defaultdict(Counter)
        for t in ts:
            if t["answer"]["type"] != "none":  # unanswerable questions are always NONE by design
                templates[t["template"]][str(t["answer"]["value"])] += 1
        spread = [c for c in templates.values() if sum(c.values()) >= 4]
        ents = [_entropy(c) for c in spread]
        top_share = float(np.mean([c.most_common(1)[0][1] / sum(c.values()) for c in spread])) if spread else 0.0
        dial_keys = Counter()
        for t in ts:
            for k, v in t["dials"].items():
                if isinstance(v, (int, float, str, bool)):
                    dial_keys[(k, str(round(v, 3) if isinstance(v, float) else v))] += 1
        rows.append({
            "family": fam, "tasks": len(ts), "images": len(images), "unique_images": len(shas),
            "subtypes": len({t["subtype"] for t in ts}), "templates": len({t["template"] for t in ts}),
            "mean_hash_distance": float(np.mean(dists)) if dists else 0.0, "near_duplicates": near,
            "lookalike": lookalike,
            "pairs": len(dists), "answer_entropy": float(np.mean(ents)) if ents else 0.0,
            "top_answer_share": top_share, "dial_values": len(dial_keys),
            "difficulties": dict(Counter(t["difficulty"] for t in ts)),
        })
    return rows
