"""Copy a small, curated slice of the evaluated datasets into samples/ for the submission.

    python scripts/make_samples.py            (after the datasets under out/ have been evaluated)

Writes samples/report.html, one example image per family/subtype with its task, verification record
and model answers, and summary.json with every model's accuracy, interval and cost.
"""

from __future__ import annotations

import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from vtf.report import analysis as A  # noqa: E402
from vtf.report.build import build_report  # noqa: E402

OUT = ROOT / "out"
SAMPLES = ROOT / "samples"
DATASETS = ["standard", "stress", "counting"]


def main() -> None:
    roots = [OUT / d for d in DATASETS if (OUT / d / "manifest.json").exists()]
    if SAMPLES.exists():
        shutil.rmtree(SAMPLES)
    (SAMPLES / "images").mkdir(parents=True)
    build_report(roots, SAMPLES / "report.html", ROOT / ".cache")

    datasets = [A.load_dataset(r) for r in roots]
    A.set_models(datasets)
    tasks_out, ver_out, res_out = [], [], []
    for ds in datasets:
        picked = {}
        for t in ds.tasks.values():  # first task of each family/subtype, hardest level available
            key = (t["family"], t["subtype"])
            rank = A.LEVELS.index(t["difficulty"])
            if key not in picked or rank > A.LEVELS.index(picked[key]["difficulty"]):
                picked[key] = t
        if A.role(ds) == "counting":
            picked = dict(list(picked.items())[:1])
        for t in list(picked.values()):  # show the edited image next to its familiar control
            if t["family"] == "counterfactual":
                partner = next((u for u in ds.tasks.values() if u["pair"] and u["pair"]["id"] == t["pair"]["id"]
                                and u["id"] != t["id"] and u["template"] == t["template"]), None)
                if partner:
                    picked[(t["family"], t["subtype"], "edited")] = partner
        ver = {r["id"]: r for r in ds.verification}
        for t in picked.values():
            src = ds.root / t["image"]
            dst = SAMPLES / "images" / f"{ds.name}-{src.name}"
            shutil.copy(src, dst)
            tasks_out.append({"dataset": ds.name, **t, "image": f"images/{dst.name}"})
            ver_out.append({"dataset": ds.name, **ver[t["id"]]})
            for model, rows in ds.results.items():
                for r in rows:
                    if r["task_id"] == t["id"] and r["variant"] == 0:
                        res_out.append({"dataset": ds.name, "model_name": model,
                                        **{k: r[k] for k in ("task_id", "model", "answer", "raw", "extracted",
                                                             "correct", "error_type", "cost_usd")}})
    for name, rows in [("tasks.jsonl", tasks_out), ("verification.jsonl", ver_out), ("answers.jsonl", res_out)]:
        with open(SAMPLES / name, "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = defaultdict(dict)
    for o in A.overview(datasets):
        summary[o["dataset"]][o["model"]] = {"n": o["n"], "accuracy": round(o["acc"], 4),
                                             "interval_95": [round(o["lo"], 4), round(o["hi"], 4)],
                                             "chance": round(o["chance"], 4), "cost_usd": round(o["cost"], 4)}
    val = A.validation(datasets)
    spend = json.loads((ROOT / ".cache" / "spend.json").read_text()) if (ROOT / ".cache" / "spend.json").exists() else {}
    (SAMPLES / "summary.json").write_text(json.dumps({
        "accuracy": summary,
        "verification": val["datasets"],
        "corruption_test": {f: {"caught": c, "total": n} for f, (c, n) in A.corruption_test(datasets[0]).items()},
        "api_spend_usd": round(spend.get("total_usd", 0), 4), "api_calls": spend.get("calls"),
    }, indent=2, ensure_ascii=False))
    size = sum(p.stat().st_size for p in SAMPLES.rglob("*") if p.is_file())
    print(f"samples -> {SAMPLES} ({len(tasks_out)} example tasks, {size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
