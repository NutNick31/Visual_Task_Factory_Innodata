"""Static HTML report (Phase 1: basic tables; Phase 4 adds curves, diagnosis, recommendations)."""

from __future__ import annotations

import base64
import html
import io
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from vtf.pipeline import read_jsonl  # noqa: E402

BASELINES = ("oracle", "random", "majority")

CSS = """
body{font-family:-apple-system,Segoe UI,Roboto,sans-serif;max-width:1100px;margin:2rem auto;padding:0 1rem;color:#1f2328}
h1{margin-bottom:.2rem} h2{border-bottom:1px solid #d0d7de;padding-bottom:.3rem;margin-top:2.2rem}
table{border-collapse:collapse;margin:.6rem 0 1.2rem;font-size:.92rem}
th,td{border:1px solid #d0d7de;padding:.35rem .6rem;text-align:left} th{background:#f6f8fa}
td.num{text-align:right;font-variant-numeric:tabular-nums}
.muted{color:#656d76}.ok{color:#1a7f37}.bad{color:#cf222e}
.gallery{display:grid;grid-template-columns:repeat(auto-fill,minmax(320px,1fr));gap:1rem}
.card{border:1px solid #d0d7de;border-radius:6px;padding:.6rem;font-size:.85rem}
.card img{width:100%;border-radius:4px}
"""


def _pct(x: float | None) -> str:
    return "—" if x is None else f"{100 * x:.1f}%"


def _table(headers: list[str], rows: list[list], num_cols: set[int] | None = None) -> str:
    num_cols = num_cols or set()
    out = ["<table><tr>" + "".join(f"<th>{html.escape(str(h))}</th>" for h in headers) + "</tr>"]
    for r in rows:
        cells = []
        for i, c in enumerate(r):
            cls = ' class="num"' if i in num_cols else ""
            cells.append(f"<td{cls}>{c}</td>")
        out.append("<tr>" + "".join(cells) + "</tr>")
    out.append("</table>")
    return "\n".join(out)


def _acc(rows: list[dict]) -> float | None:
    return sum(r["correct"] for r in rows) / len(rows) if rows else None


def _group(rows, *keys):
    g = defaultdict(list)
    for r in rows:
        g[tuple(r.get(k) for k in keys)].append(r)
    return g


def _fig_to_data_uri(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _difficulty_chart(results: dict[str, list[dict]]) -> str:
    diffs = ["easy", "medium", "hard"]
    models = list(results)
    fig, ax = plt.subplots(figsize=(7, 3.2))
    w = 0.8 / max(1, len(models))
    for i, m in enumerate(models):
        g = _group(results[m], "difficulty")
        accs = [(_acc(g.get((d,), [])) or 0) * 100 for d in diffs]
        ax.bar([j + i * w for j in range(len(diffs))], accs, width=w, label=m)
    ax.set_xticks([j + w * (len(models) - 1) / 2 for j in range(len(diffs))])
    ax.set_xticklabels(diffs)
    ax.set_ylabel("accuracy (%)")
    ax.set_ylim(0, 105)
    ax.legend(fontsize=8, ncol=len(models))
    ax.spines[["top", "right"]].set_visible(False)
    return _fig_to_data_uri(fig)


def build_report(root: Path) -> Path:
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    tasks = {r["id"]: r for r in read_jsonl(root / "tasks.jsonl")}
    ver = read_jsonl(root / "verification.jsonl")
    results: dict[str, list[dict]] = {}
    for p in sorted((root / "results").glob("*.jsonl")):
        rows = read_jsonl(p)
        if rows:
            results[rows[0]["model"]] = rows

    parts = [f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Visual Task Factory report</title><style>{CSS}</style></head><body>"]
    parts.append("<h1>Visual Task Factory — evaluation report</h1>")
    parts.append(f"<p class='muted'>Dataset <code>{html.escape(root.name)}</code> · seed {manifest['seed']} · "
                 f"{manifest['num_images']} images · {manifest['num_tasks']} tasks · families: "
                 f"{', '.join(manifest['families'])}</p>")

    # Dataset composition
    comp = Counter((t["family"], t["subtype"], t["difficulty"]) for t in tasks.values())
    parts.append("<h2>Dataset</h2>")
    parts.append(_table(["family", "subtype", "difficulty", "tasks"],
                        [[f, s, d, n] for (f, s, d), n in sorted(comp.items())], {3}))
    tmpl = Counter(t["template"] for t in tasks.values())
    parts.append(_table(["question template", "tasks"], [[k, v] for k, v in sorted(tmpl.items())], {1}))

    # Verification
    parts.append("<h2>Verification</h2>")
    if ver:
        npass = sum(r["passed"] for r in ver)
        parts.append(f"<p><b class='{'ok' if npass == len(ver) else 'bad'}'>{npass}/{len(ver)}</b> tasks passed every check.</p>")
        checks = defaultdict(lambda: [0, 0])
        for r in ver:
            for c in r["checks"]:
                checks[c["name"]][0] += int(c["passed"])
                checks[c["name"]][1] += 1
        parts.append(_table(["check", "passed", "total", "rate"],
                            [[k, p, t, _pct(p / t)] for k, (p, t) in sorted(checks.items())], {1, 2, 3}))
    else:
        parts.append("<p class='bad'>Not verified yet: run <code>vtf verify</code>.</p>")

    if not results:
        parts.append("<h2>Results</h2><p class='muted'>No results yet: run <code>vtf eval</code>.</p>")
    else:
        parts.append("<h2>Overall</h2>")
        rows = []
        for m, rs in results.items():
            chance = sum(r["chance"] for r in rs) / len(rs)
            cost = sum(r.get("cost_usd", 0) for r in rs)
            rows.append([m, len(rs), _pct(_acc(rs)), _pct(chance), f"${cost:.4f}"])
        parts.append(_table(["model", "answers", "accuracy", "chance (random guessing)", "cost"], rows, {1, 2, 3, 4}))
        parts.append(f"<img src='{_difficulty_chart(results)}' alt='accuracy by difficulty'>")

        for m, rs in results.items():
            parts.append(f"<h2>Model: {html.escape(m)}</h2>")
            g = _group(rs, "family", "subtype", "difficulty")
            parts.append(_table(["family", "subtype", "difficulty", "n", "accuracy"],
                                [[f, s, d, len(v), _pct(_acc(v))] for (f, s, d), v in sorted(g.items())], {3, 4}))
            g = _group(rs, "template")
            parts.append(_table(["template", "n", "accuracy"],
                                [[k[0], len(v), _pct(_acc(v))] for k, v in sorted(g.items())], {1, 2}))
            paired = [r for r in rs if r.get("labeled") is not None and r.get("pair")]
            if paired:
                on = [r for r in paired if r["labeled"]]
                off = [r for r in paired if not r["labeled"]]
                parts.append("<p><b>Labels on vs off</b> (same charts, printed values removed): "
                             f"{_pct(_acc(on))} with labels → {_pct(_acc(off))} without.</p>")
            errs = Counter(r["error_type"] for r in rs if not r["correct"])
            if errs:
                parts.append(_table(["error type", "count"], [[k, v] for k, v in errs.most_common()], {1}))
            if m not in BASELINES:
                fails = [r for r in rs if not r["correct"]][:12]
                if fails:
                    parts.append("<h3>Failure examples</h3><div class='gallery'>")
                    for r in fails:
                        t = tasks.get(r["task_id"], {})
                        q = t.get("questions", ["?"])[r["variant"] % max(1, len(t.get("questions", [1])))]
                        parts.append(
                            f"<div class='card'><img src='../{html.escape(t.get('image', ''))}'>"
                            f"<p><b>Q:</b> {html.escape(q)}<br><b>Expected:</b> {html.escape(str(r['answer']))}"
                            f"<br><b>Model:</b> {html.escape(str(r['extracted']))}"
                            f"<br><span class='muted'>{html.escape(str(r['error_type']))} · {r['difficulty']}</span></p></div>")
                    parts.append("</div>")

    parts.append("</body></html>")
    out = root / "report" / "index.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(parts))
    return out
