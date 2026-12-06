"""Self-contained HTML report across one or more datasets (all images embedded)."""

from __future__ import annotations

import base64
import html
import io
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from vtf.report import analysis as A  # noqa: E402

TEXT, TEXT2, GRID, AXIS = "#191919", "#666666", "#ececec", "#c8c8c8"
SEQ = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0",
       "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]

CSS = """
.viz-root{color-scheme:light;--surface:#ffffff;--surface-2:#f6f7f9;--text:#191919;--text-2:#666666;--line:#e3e5e8;--accent:#257de0}
body{margin:0;background:var(--surface-2);font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;color:var(--text);line-height:1.5}
main{max-width:1120px;margin:0 auto;padding:2rem 1.25rem 4rem}
header h1{font-size:2rem;margin:.2rem 0}.sub{color:var(--text-2);margin:0 0 1.2rem}
nav{display:flex;flex-wrap:wrap;gap:.4rem;margin:1rem 0 1.6rem}nav a{font-size:.85rem;color:var(--text);text-decoration:none;background:var(--surface);border:1px solid var(--line);padding:.25rem .6rem;border-radius:999px}
section{background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:1.3rem 1.5rem;margin:1.1rem 0}
h2{font-size:1.3rem;margin:.1rem 0 .6rem}h3{font-size:1.02rem;margin:1.1rem 0 .4rem}
.lead{color:var(--text-2);margin-top:0}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:.8rem;margin:1rem 0}
.tile{background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:.8rem 1rem}
.tile .v{font-size:1.7rem;font-weight:650;font-variant-numeric:tabular-nums}.tile .l{color:var(--text-2);font-size:.85rem}
table{border-collapse:collapse;width:100%;font-size:.88rem;margin:.6rem 0 1rem}
th,td{border-bottom:1px solid var(--line);padding:.4rem .55rem;text-align:left;vertical-align:top}
th{color:var(--text-2);font-weight:600;background:var(--surface-2)}td.n,th.n{text-align:right;font-variant-numeric:tabular-nums}
.heat td.c{text-align:center;font-variant-numeric:tabular-nums;font-weight:600;min-width:3.2rem;border:2px solid #fff}
.swatch{display:inline-block;width:.8rem;height:.8rem;border-radius:3px;margin-right:.35rem;vertical-align:-1px}
.finding{border-left:3px solid var(--accent);padding:.15rem 0 .15rem .8rem;margin:.7rem 0}
.rec{border:1px solid var(--line);border-radius:8px;padding:.7rem .9rem;margin:.7rem 0}
.rec h4{margin:0 0 .3rem;font-size:.98rem}.rec ul{margin:.2rem 0 .2rem 1.1rem;padding:0}
.tag{display:inline-block;font-size:.75rem;padding:.05rem .45rem;border-radius:999px;background:var(--surface-2);border:1px solid var(--line);color:var(--text-2);margin-left:.3rem}
.gallery{display:grid;grid-template-columns:repeat(auto-fill,minmax(250px,1fr));gap:.9rem}
.card{border:1px solid var(--line);border-radius:8px;padding:.55rem;font-size:.82rem;background:var(--surface)}
.card img{width:100%;border-radius:4px;border:1px solid var(--line)}
.muted{color:var(--text-2)}code{background:var(--surface-2);padding:.05rem .3rem;border-radius:4px;font-size:.82em}
figure{margin:.6rem 0 1rem}figure img{max-width:100%}figcaption{color:var(--text-2);font-size:.85rem}
details summary{cursor:pointer;color:var(--text-2);font-size:.88rem}
.ok{color:#1a7f37;font-weight:600}.bad{color:#b42318;font-weight:600}
"""


def esc(x) -> str:
    return html.escape(str(x))


def pct(x, d=0) -> str:
    return "—" if x is None else f"{100 * x:.{d}f}%"


def _style_axes(ax):
    ax.spines[["top", "right"]].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=TEXT2, labelsize=8)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _uri(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _img_uri(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(Path(path).read_bytes()).decode()


def _table(headers, rows, num=()):
    h = "".join(f"<th class='n'>{esc(x)}</th>" if i in num else f"<th>{esc(x)}</th>" for i, x in enumerate(headers))
    body = "".join("<tr>" + "".join(f"<td class='n'>{c}</td>" if i in num else f"<td>{c}</td>"
                                    for i, c in enumerate(r)) + "</tr>" for r in rows)
    return f"<table><tr>{h}</tr>{body}</table>"


def _heat_cell(k, n):
    if not n:
        return "<td class='c muted'>·</td>"
    a = k / n
    bg = SEQ[min(len(SEQ) - 1, int(a * (len(SEQ) - 1) + 0.5))]
    fg = "#ffffff" if a >= 0.55 else TEXT
    return f"<td class='c' style='background:{bg};color:{fg}' title='{k}/{n} correct'>{100 * a:.0f}<span style='font-weight:400;font-size:.7em'> /{n}</span></td>"


# --------------------------------------------------------------------------- charts

def _figure(src: str, alt: str) -> str:
    return f"<figure><img alt='{alt}' src='{src}'></figure>" if src else ""


TITLES = {"quick": "Quick set (easy · medium · hard)", "main": "Main set (easy · medium · hard)", "stress": "Stress set (extreme)", "counting": "Counting sweep"}
ROLE_OF: dict[str, str] = {}  # dataset name -> role, filled by build_report


def chart_overview(ov):
    names = list(dict.fromkeys(o["dataset"] for o in ov))
    dsets = [d for d in names if any(o["dataset"] == d and not o["baseline"] for o in ov)]
    if not dsets:
        return ""
    titles = {d: TITLES.get(d) or TITLES.get(ROLE_OF.get(d), d) for d in dsets}
    fig, axes = plt.subplots(1, len(dsets), figsize=(3.7 * len(dsets), 2.6), sharex=True)
    axes = [axes] if len(dsets) == 1 else axes
    for ax, d in zip(axes, dsets):
        rows = [o for o in ov if o["dataset"] == d and not o["baseline"] and not o["aux"]]
        rows.sort(key=lambda o: o["acc"])
        y = range(len(rows))
        ax.barh(list(y), [100 * o["acc"] for o in rows], color=[A.color(o["model"]) for o in rows],
                height=0.6, edgecolor="white", linewidth=2)
        for i, o in enumerate(rows):
            ax.plot([100 * o["lo"], 100 * o["hi"]], [i, i], color=TEXT2, linewidth=1)
            ax.text(100 * o["hi"] + 2, i, f"{100 * o['acc']:.0f}%", va="center", fontsize=8, color=TEXT)
        ax.set_yticks(list(y))
        ax.set_yticklabels([o["model"] for o in rows], fontsize=8, color=TEXT)
        ax.set_xlim(0, 115)
        ax.set_xticks([0, 20, 40, 60, 80, 100])
        ax.set_title(titles.get(d, d), fontsize=9, color=TEXT, loc="left")
        _style_axes(ax)
        ax.yaxis.grid(False)
        ax.xaxis.grid(True, color=GRID)
        ax.set_xlabel("accuracy (%) · line = 95% interval", fontsize=8, color=TEXT2)
    fig.tight_layout()
    return _uri(fig)


def chart_levels(tab):
    keys = sorted(k for k, v in tab.items() if any(v.get(m) for m in A.BASE_MODELS))
    if not keys:
        return ""
    cols = 4
    rows = (len(keys) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(11, 2.3 * rows), sharey=True)
    for ax, key in zip(axes.flat, keys):
        for m in A.BASE_MODELS:
            lv = tab[key].get(m, {})
            xs, ys = [], []
            for i, L in enumerate(A.LEVELS):
                k, n = lv.get(L, [0, 0])
                if n:
                    xs.append(i)
                    ys.append(100 * k / n)
            if xs:
                ax.plot(xs, ys, color=A.color(m), linewidth=2, marker="o", markersize=5,
                        markeredgecolor="white", markeredgewidth=1.2, label=m)
        ax.axhline(100 * A.WEAK, color=AXIS, linewidth=0.8, linestyle=(0, (3, 3)))
        ax.set_xticks(range(4))
        ax.set_xticklabels(["easy", "med", "hard", "extr"], fontsize=7)
        ax.set_ylim(-5, 105)
        ax.set_title(f"{key[0]} · {key[1]}", fontsize=8.5, color=TEXT, loc="left")
        _style_axes(ax)
    for ax in list(axes.flat)[len(keys):]:
        ax.axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=2, fontsize=8, frameon=False, bbox_to_anchor=(1, 1.02))
    fig.supylabel("accuracy (%)", fontsize=8, color=TEXT2)
    fig.tight_layout()
    return _uri(fig)


def chart_counting(curve):
    if not curve:
        return ""
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    for m, series in curve.items():
        xs = list(range(len(series)))
        ys = [100 * k / n if n else None for _, k, n, _, _ in series]
        ax.plot(xs, ys, color=A.color(m), linewidth=2, marker="o", markersize=6,
                markeredgecolor="white", markeredgewidth=1.2, label=m)
        ax.annotate(m, (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points", fontsize=8,
                    color=TEXT, va="center")
    ax.set_xticks(range(len(next(iter(curve.values())))))
    ax.set_xticklabels([b for b, *_ in next(iter(curve.values()))], fontsize=8)
    ax.set_xlabel("number of target objects to count (plus distractors)", fontsize=8, color=TEXT2)
    ax.set_ylabel("accuracy (%)", fontsize=8, color=TEXT2)
    ax.set_ylim(-5, 108)
    ax.set_xlim(-0.2, len(xs) - 1 + 1.3)
    _style_axes(ax)
    ax.legend(fontsize=8, frameon=False, loc="lower left")
    fig.tight_layout()
    return _uri(fig)


def chart_experiments(exps):
    fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(exps) + 0.8))
    for i, e in enumerate(reversed(exps)):
        a, b = 100 * e["a"], 100 * e["b"]
        ax.plot([a, b], [i, i], color=AXIS, linewidth=2, zorder=1)
        ax.scatter([a], [i], s=55, color="white", edgecolor=A.color(e["model"]), linewidth=2, zorder=2)
        ax.scatter([b], [i], s=55, color=A.color(e["model"]), edgecolor="white", linewidth=1.2, zorder=3)
        ax.text(max(a, b) + 2, i, f"{b - a:+.0f} pts", va="center", fontsize=8, color=TEXT)
    ax.set_yticks(range(len(exps)))
    ax.set_yticklabels([f"{e['name']} — {e['model']}" for e in reversed(exps)], fontsize=8, color=TEXT)
    ax.set_xlim(0, 115)
    ax.set_xlabel("accuracy (%)   ○ before   ● after", fontsize=8, color=TEXT2)
    _style_axes(ax)
    ax.yaxis.grid(False)
    ax.xaxis.grid(True, color=GRID)
    fig.tight_layout()
    return _uri(fig)


# --------------------------------------------------------------------------- page

def build_report(roots: list[Path], out: Path, cache_dir: Path | str = ".cache") -> Path:
    datasets = [A.load_dataset(r) for r in roots if (Path(r) / "manifest.json").exists()]
    datasets.sort(key=lambda d: (["main", "stress", "counting", "other"].index(A.role(d)), d.name != "standard", d.name))
    A.set_models(datasets)
    ROLE_OF.clear()
    ROLE_OF.update({d.name: A.role(d) for d in datasets})
    ov = A.overview(datasets)
    tab = A.level_table(datasets)
    exps = A.experiments(datasets)
    recs = A.recommendations(datasets)
    val = A.validation(datasets)
    paid = [o for o in ov if not o["baseline"]]
    total_cost = sum(o["cost"] for o in paid)
    total_calls = sum(o["calls"] for o in paid)
    ledger = Path(cache_dir) / "spend.json"
    if ledger.exists():  # what was actually paid, pilots and re-runs included; cached answers are free
        led = json.loads(ledger.read_text())
        total_cost, total_calls = led.get("total_usd", total_cost), led.get("calls", total_calls)
    n_tasks = sum(len(d.tasks) for d in datasets)
    n_verified = sum(v["passed"] for v in val["datasets"])

    P = [f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
         f"<title>Visual Task Factory — report</title><style>{CSS}</style></head><body class='viz-root'><main>"]
    tested = ", ".join(esc(m) for m in A.BASE_MODELS) or "the models tested"
    P.append("<header><h1>Visual Task Factory</h1><p class='sub'>Synthetic visual tasks with independently "
             f"verified answers, and what they reveal about {tested}.</p></header>")
    P.append("<nav>" + "".join(f"<a href='#{a}'>{t}</a>" for a, t in [
        ("findings", "Key findings"), ("models", "Models"), ("profile", "Capability profile"),
        ("breaking", "Breaking points"), ("experiments", "Controlled experiments"), ("errors", "Error types"),
        ("recs", "Where to improve"), ("gallery", "Failures"), ("validation", "Validation"),
        ("variation", "Variation"), ("method", "Method")]) + "</nav>")
    P.append("<div class='tiles'>" + "".join(
        f"<div class='tile'><div class='v'>{v}</div><div class='l'>{l}</div></div>" for v, l in [
            (f"{n_tasks}", "tasks generated"), (f"{n_verified}/{n_tasks}", "passed every verification check"),
            (f"{len({o['model'] for o in paid})}", "model settings evaluated"),
            (f"{total_calls}", "paid API calls (all runs)"), (f"${total_cost:.2f}", "total API spend")]) + "</div>")

    # ---- key findings (numbers computed from the data, for whichever models were tested)
    P.append("<section id='findings'><h2>Key findings</h2>")
    F = []
    main_ds, stress_ds, sweep_ds = (A.by_role(datasets, r) for r in ("main", "stress", "counting"))
    main = {o["model"]: o for o in ov if main_ds and o["dataset"] == main_ds.name}
    stress = {o["model"]: o for o in ov if stress_ds and o["dataset"] == stress_ds.name}
    ranked = sorted(A.BASE_MODELS, key=lambda m: -(main.get(m) or stress.get(m) or {"acc": 0})["acc"])

    def scores(group):
        return ", ".join(f"{esc(m)} {pct(group[m]['acc'], 1)}" for m in ranked if m in group)
    if main or stress:
        head = "The tasks separate the models." if len(ranked) > 1 else f"Overall accuracy of {esc(ranked[0])}." if ranked else ""
        parts = ([f"main set: {scores(main)}"] if main else []) + ([f"extreme stress set: {scores(stress)}"] if stress else [])
        if head:
            F.append(f"<b>{head}</b> " + "; ".join(parts) + ".")
    if sweep_ds:
        cc = A.count_curve(sweep_ds)
        for m in [m for m in ranked if m in cc][:2]:
            t = cc[m]
            perfect = [b for b, k, n, *_ in t if n and k == n]
            first_miss = next(((b, k, n) for b, k, n, *_ in t if n and k < n), None)
            over, errs = sum(o for *_, o, _ in t), sum(e for *_, e in t)
            if first_miss is None:
                F.append(f"<b>{esc(m)} counts every sweep scene correctly</b> (up to 20 objects).")
                continue
            lead = (f"{esc(m)} counts perfectly up to {perfect[-1].split('–')[1]} objects, then "
                    if perfect and t[0][0] in perfect else f"{esc(m)} already misses at small counts: ")
            F.append(f"<b>Counting breaks down as objects are added.</b> {lead}"
                     + ", ".join(f"{b}: {pct(k / n)}" for b, k, n, *_ in t if n and b not in perfect)
                     + (f". {over} of its {errs} misses are over-counts." if errs else "."))
    for e in exps:
        if e["name"] != "Reasoning turned on":
            continue
        txt = (f"<b>Reasoning {'helps' if e['delta'] > 0.05 else 'barely changes' if e['delta'] > -0.05 else 'hurts'} "
               f"{esc(e['model'])}</b>: {pct(e['a'], 1)} → {pct(e['b'], 1)} on the {esc(e['dataset'])} set"
               + (f", at {e['cost_ratio']:.1f}× the cost per question" if e.get("cost_ratio") else ""))
        if e.get("capped"):
            cap, cut, n, ca = e["capped"]
            txt += (f", but only with room to think: with a {cap}-token output cap it scored {pct(ca, 1)} because "
                    f"{cut} of {n} answers were cut off mid-reasoning")
        F.append(txt + ".")
    if ranked:
        weakest = ranked[-1]
        lv = next((L for L in reversed(A.LEVELS)
                   if sum(v.get(weakest, {}).get(L, [0, 0])[1] for v in tab.values()) > 0), None)
        weak = sorted(((k[1], v[weakest][lv]) for k, v in tab.items()
                       if lv and v.get(weakest, {}).get(lv, [0, 0])[1] >= 3), key=lambda x: x[1][0] / x[1][1])[:3]
        weak = [w for w in weak if w[1][0] / w[1][1] < A.WEAK]
        if weak:
            F.append(f"<b>{esc(weakest)} shows the classic 'blind' failures</b> at {lv} difficulty: "
                     + ", ".join(f"{s} {pct(k / n)}" for s, (k, n) in weak) + ".")
    fam = [e for e in exps if e["name"] == "Familiar object edited"]
    if fam:
        F.append("<b>Memorised answers on edited familiar objects</b> (boards, dice, traffic lights, stars, "
                 "patterned grids): " + "; ".join(f"{esc(e['model'])} {pct(e['a'])} on the familiar version vs "
                                                 f"{pct(e['b'])} on the edited one" for e in fam) + ".")
    for e in exps:
        if e["name"] == "Lower image resolution":
            F.append(f"<b>Lower resolution changes {esc(e['model'])}'s accuracy by {100 * e['delta']:+.1f} points</b> "
                     f"({pct(e['a'], 1)} → {pct(e['b'], 1)} at 512 px); per-subtype effects are under Where to improve.")
    P += [f"<p class='finding'>{f}</p>" for f in F]
    P.append("<p class='muted'>Small samples: many subtype-level numbers rest on 3–12 tasks. Intervals are shown "
             "where they matter; treat single-subtype differences under ~20 points as indicative.</p></section>")

    # ---- models
    P.append("<section id='models'><h2>Models and datasets</h2><p class='lead'>Accuracy with 95% Wilson intervals. "
             "Baselines check the scorer: the oracle must be perfect, random guessing must sit near chance.</p>")
    P.append(_figure(chart_overview(ov), "accuracy per model and dataset"))
    P.append(_table(["dataset", "model", "answers", "accuracy", "95% interval", "chance", "cost"],
                    [[o["dataset"], f"<span class='swatch' style='background:{A.color(o['model'])}'></span>{esc(o['model'])}",
                      o["n"], pct(o["acc"], 1), f"{pct(o['lo'])}–{pct(o['hi'])}", pct(o["chance"], 1),
                      f"${o['cost']:.4f}"] for o in ov], num={2, 3, 4, 5, 6}))
    P.append("</section>")

    # ---- capability profile heatmap
    P.append("<section id='profile'><h2>Capability profile</h2><p class='lead'>Accuracy (%) by subtype and "
             "difficulty, main set plus stress set. Small number = tasks in the cell.</p>")
    head = "<tr><th rowspan=2>family · subtype</th>" + "".join(
        f"<th colspan=4 style='text-align:center'><span class='swatch' style='background:{A.color(m)}'></span>{m}</th>"
        for m in A.BASE_MODELS) + "</tr><tr>" + "".join(f"<th class='n'>{L}</th>" for _ in A.BASE_MODELS for L in A.LEVELS) + "</tr>"
    body = ""
    for key in sorted(tab):
        body += f"<tr><td>{esc(key[0])} · {esc(key[1])}</td>"
        for m in A.BASE_MODELS:
            for L in A.LEVELS:
                k, n = tab[key].get(m, {}).get(L, [0, 0])
                body += _heat_cell(k, n)
        body += "</tr>"
    P.append(f"<table class='heat'>{head}{body}</table></section>")

    # ---- breaking points
    P.append("<section id='breaking'><h2>Breaking points</h2><p class='lead'>Accuracy as each family's "
             f"difficulty dial is turned up. Dashed line = {pct(A.WEAK)}.</p>")
    P.append(_figure(chart_levels(tab), "accuracy by difficulty for each subtype"))
    if sweep_ds and A.count_curve(sweep_ds):
        cc = A.count_curve(sweep_ds)
        P.append(f"<h3>Counting sweep</h3><p class='lead'>{len(sweep_ds.tasks)} scenes of 5–20 target shapes among distractors.</p>")
        P.append(_figure(chart_counting(cc), "counting accuracy by number of objects"))
        P.append(_table(["model"] + [b for b, *_ in next(iter(cc.values()))] + ["over-counts / misses"],
                        [[esc(m)] + [f"{pct(k / n)} <span class='muted'>({k}/{n})</span>" if n else "—" for _, k, n, _, _ in s]
                         + [f"{sum(o for *_, o, _ in s)}/{sum(e for *_, e in s)}"] for m, s in cc.items()], num={1, 2, 3, 4, 5}))
    P.append("</section>")

    # ---- experiments
    P.append("<section id='experiments'><h2>Controlled experiments</h2><p class='lead'>Each row changes one "
             "thing and compares the same tasks before and after. 'Fixed' and 'broke' count individual tasks that flipped.</p>")
    if exps:
        P.append(_figure(chart_experiments(exps), "paired experiments"))
        P.append(_table(["experiment", "question it answers", "model", "n", "before", "after", "change", "fixed", "broke", "note"],
                        [[esc(e["name"]), esc(e["question"]), esc(e["model"]), e["n"],
                          f"{pct(e['a'])} <span class='muted'>{esc(e['a_label'])}</span>",
                          f"{pct(e['b'])} <span class='muted'>{esc(e['b_label'])}</span>",
                          f"{100 * e['delta']:+.0f} pts", e["fixed"], e["broke"], esc(e["note"])] for e in exps],
                        num={3, 6, 7, 8}))
    P.append("</section>")

    # ---- errors
    models = [v for m in ranked for v in (m, m + A.REASONING) if any(v in d.results for d in datasets)]
    prof = A.error_profile(datasets, models)
    types = sorted({t for c in prof.values() for t in c}, key=lambda t: -sum(c[t] for c in prof.values()))
    P.append("<section id='errors'><h2>Error types</h2><p class='lead'>Every wrong answer is classified "
             "automatically, because plausible wrong answers are known when a task is generated.</p>")
    P.append(_table(["error type", "meaning"] + models,
                    [[f"<code>{esc(t)}</code>", esc(A.ERROR_DESC.get(t, ""))] + [prof[m].get(t, 0) or "" for m in models]
                     for t in types] + [["<b>total errors</b>", ""] + [f"<b>{sum(prof[m].values())}</b>" for m in models]],
                    num=set(range(2, 2 + len(models)))))
    P.append("</section>")

    # ---- recommendations
    P.append("<section id='recs'><h2>Where to improve</h2><p class='lead'>Generated from the results: each "
             f"weakness is a subtype where a model falls below {pct(A.WEAK)} at some difficulty. "
             "Diagnosis uses the error types and the paired experiments; fixes are only suggested when the data supports them.</p>")
    for r in recs:
        P.append(f"<div class='rec'><h4><span class='swatch' style='background:{A.color(r['model'])}'></span>"
                 f"{esc(r['model'])} — {esc(r['family'])} · {esc(r['subtype'])}"
                 f"<span class='tag'>breaks at {esc(r['breaking'])}</span><span class='tag'>worst {pct(r['worst'][0])} at {esc(r['worst'][1])}</span>"
                 f"<span class='tag'>overall {pct(r['acc'])} of {r['n']}</span></h4>"
                 + ("<b>Diagnosis</b><ul>" + "".join(f"<li>{d}</li>" for d in r["diagnosis"]) + "</ul>" if r["diagnosis"] else "")
                 + "<b>What to do</b><ul>" + "".join(f"<li>{f}</li>" for f in r["fixes"]) + "</ul></div>")
    P.append("</section>")

    # ---- gallery
    P.append("<section id='gallery'><h2>Failure examples</h2><p class='lead'>Real model answers on verified tasks.</p><div class='gallery'>")
    seen, cards = set(), []
    for d in sorted(datasets, key=lambda d: {"stress": 0, "counting": 1}.get(A.role(d), 2)):
        for m in ranked:
            for r in A.primary(d.results.get(m, [])):
                key = (m, r["subtype"])
                if r["correct"] or key in seen:
                    continue
                seen.add(key)
                t = d.tasks[r["task_id"]]
                cards.append(f"<div class='card'><img alt='' src='{_img_uri(d.root / t['image'])}'>"
                             f"<p><b>Q:</b> {esc(t['questions'][0])}<br><b>Correct:</b> {esc(r['answer'])} · "
                             f"<b>Model:</b> {esc(r['extracted'])}<br><span class='muted'>"
                             f"<span class='swatch' style='background:{A.color(m)}'></span>{esc(m)} · {esc(r['error_type'])} · "
                             f"{esc(r['difficulty'])}</span></p></div>")
    P += cards[:18]
    P.append("</div></section>")

    # ---- validation
    P.append("<section id='validation'><h2>Validation evidence</h2><p class='lead'>Why the answers can be trusted.</p>")
    P.append(_table(["dataset", "images", "tasks", "passed all checks"],
                    [[v["dataset"], v["images"], v["tasks"],
                      f"<span class='{'ok' if v['passed'] == v['tasks'] else 'bad'}'>{v['passed']}/{v['tasks']}</span>"]
                     for v in val["datasets"]], num={1, 2, 3}))
    P.append("<h3>Checks</h3>")
    P.append(_table(["check", "what it proves", "passed"],
                    [[f"<code>{esc(k)}</code>", esc(A.check_desc(k)), f"{p}/{t}"]
                     for k, (p, t) in sorted(val["checks"].items(), key=lambda kv: kv[0])], num={2}))
    if val["rejected"]:
        P.append("<h3>Rejected tasks</h3><p class='lead'>Tasks that failed a check are excluded from evaluation automatically.</p>")
        P.append(_table(["dataset", "task", "reason"], [[r["dataset"], esc(r["id"]), esc(r["why"])] for r in val["rejected"]]))
    if main_ds:
        ct = A.corruption_test(main_ds)
        P.append("<h3>Do the checks catch wrong answers?</h3><p class='lead'>Every answer in the main set was "
                 "deliberately corrupted (count +1, another label, flipped yes/no, value far off) and re-verified.</p>")
        P.append(_table(["family", "corrupted tasks caught"], [[f, f"{c}/{n}"] for f, (c, n) in sorted(ct.items())], num={1}))
    P.append("<h3>Scorer sanity baselines</h3>")
    P.append(_table(["dataset", "oracle (must be 100%)", "random guessing", "chance", "majority answer"],
                    [[b["dataset"], pct(b.get("oracle"), 1), pct(b.get("random"), 1), pct(b.get("chance"), 1),
                      pct(b.get("majority"), 1)] for b in val["baselines"]], num={1, 2, 3, 4}))
    P.append("</section>")

    # ---- variation
    if main_ds:
        var = A.variation(main_ds)
        P.append("<section id='variation'><h2>Meaningful variation</h2><p class='lead'>Main set. Near-duplicate "
                 "images are pairs from different items whose 256-bit perceptual hashes differ in 8 bits or fewer "
                 "(renders of the same item, such as labels on/off or control vs edited, are compared on purpose and "
                 "excluded). Answer spread is the normalised entropy of correct answers per question template "
                 "(1 = perfectly spread); top answer share is how often, on average, a template's most common "
                 "answer is the right one, which is the ceiling for a model that always guesses it. Unanswerable "
                 "questions are left out of both. Counterfactual controls repeat on purpose: the familiar object "
                 "is the same each time.</p>")
        P.append(_table(["family", "tasks", "images", "unique images", "subtypes", "question templates",
                         "look-alike pairs", "near-duplicates (same answer)", "mean hash distance (of 256)", "answer spread", "top answer share", "distinct dial values"],
                        [[v["family"], v["tasks"], v["images"], v["unique_images"], v["subtypes"], v["templates"],
                          f"{v['lookalike']} of {v['pairs']}", v["near_duplicates"], f"{v['mean_hash_distance']:.1f}",
                          f"{v['answer_entropy']:.2f}", pct(v["top_answer_share"]), v["dial_values"]] for v in var],
                        num=set(range(1, 12))))
        P.append("</section>")

    # ---- method
    P.append("<section id='method'><h2>Method</h2>"
             "<p><b>Generation.</b> Each task family is a plugin that draws images from seeded random parameters "
             "(\"dials\") at a chosen difficulty, so the correct answer is known by construction. The same seed "
             "always reproduces the same image byte for byte.</p>"
             "<p><b>Verification.</b> Answers are recomputed by separate code, re-derived from the rendered SVG "
             "(charts) or measured in the rendered PNG (shapes), and guarded against ambiguity: near-ties, "
             "overlapping labels, gaps too small to see. Failing tasks are dropped before evaluation.</p>"
             "<p><b>Evaluation.</b> Models receive the image and a question asking for <code>ANSWER: …</code>. "
             "Replies are normalised (numbers, number words, label aliases, NONE) and scored with per-question "
             "tolerances; wrong answers are matched against known distractors to classify the error. Responses "
             "are cached and every paid call is checked against a hard budget.</p>"
             "<p><b>Datasets.</b> " + "; ".join(f"<code>{esc(d.name)}</code>: {len(d.tasks)} tasks, difficulties "
                                                  f"{', '.join(d.manifest.get('difficulties', ['easy', 'medium', 'hard']))}"
                                                  for d in datasets) + ".</p></section>")
    P.append("</main></body></html>")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(P))
    return out
