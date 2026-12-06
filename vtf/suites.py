"""Ready-made test suites and the one-call `test_model` API.

    from vtf import test_model
    result = test_model("anthropic:claude-sonnet-5-5", api_key="...", suite="quick")
    print(result)                 # accuracy, cost, per-family scores
    result.report_path            # HTML report

A suite is generated (and verified) the first time it is used and reused afterwards. Suites use a
fixed seed, so every user gets byte-identical tasks and results are comparable across machines.
"""

from __future__ import annotations

import copy
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from vtf.pipeline import generate_dataset, load_config, load_tasks

BASELINES = ("oracle", "random", "majority")


def suite_names(cfg: dict) -> list[str]:
    return list((cfg.get("suites") or {}))


def out_root(cfg: dict) -> Path:
    return Path(cfg.get("dataset", {}).get("out_dir", "vtf_out"))


def ensure_suite(cfg: dict, name: str, root: Path | None = None, log: Callable = print) -> Path:
    """Generate and verify a suite unless an identical copy already exists. Returns its directory."""
    import json

    from vtf.verify.runner import verify_dataset

    suites = cfg.get("suites") or {}
    if name not in suites:
        raise ValueError(f"unknown suite '{name}'; choose from: {', '.join(suites)}")
    spec = suites[name] or {}
    root = Path(root) if root else out_root(cfg) / name
    seed = int(cfg.get("dataset", {}).get("seed", 0))
    manifest = root / "manifest.json"
    if manifest.exists() and (root / "verification.jsonl").exists():
        m = json.loads(manifest.read_text())
        if m.get("suite", root.name) == name and m.get("seed") == seed:
            return root

    c = copy.deepcopy(cfg)
    only = spec.get("families")
    images = spec.get("images")
    for fam, subs in (spec.get("subtypes") or {}).items():
        c["families"][fam] = {**(c["families"].get(fam) or {}), "subtypes": subs}
    if isinstance(images, dict):
        for fam, n in images.items():
            c["families"][fam] = {**(c["families"].get(fam) or {}), "images": n}
        images = None
    log(f"generating suite '{name}' -> {root}")
    tasks = generate_dataset(c, root, only=only, seed=seed, images=images, levels=spec.get("difficulties"))
    m = json.loads(manifest.read_text())
    m.update({"suite": name, "name": name})
    manifest.write_text(json.dumps(m, indent=2))
    log(f"verifying {len(tasks)} tasks (independent re-derivation, pixel checks, regeneration)")
    summary = verify_dataset(root, load_tasks(root / "tasks.jsonl"), m)
    log(f"verified: {summary['passed']}/{summary['tasks']} tasks passed every check"
        + (" (failures are excluded from scoring)" if summary["failed_ids"] else ""))
    return root


def configure(cfg: dict | None = None, *, api_key: str | None = None, max_usd: float | None = None,
              max_calls: int | None = None, price_in: float | None = None, price_out: float | None = None,
              out_dir: str | Path | None = None) -> dict:
    """Config with command-line style overrides applied (nothing is written to disk)."""
    cfg = copy.deepcopy(cfg if cfg is not None else load_config())
    if api_key:
        cfg["api_key"] = api_key
    if max_usd is not None:
        cfg.setdefault("budget", {})["max_usd"] = float(max_usd)
    if max_calls is not None:
        cfg.setdefault("budget", {})["max_calls"] = int(max_calls)
    if price_in is not None or price_out is not None:
        cfg["price_override"] = {"input": float(price_in or 0), "output": float(price_out or 0)}
    if out_dir:
        cfg.setdefault("dataset", {})["out_dir"] = str(out_dir)
    return cfg


def with_price(spec: str, cfg: dict) -> str:
    """Fold a --price-in/--price-out override into the model spec."""
    p = cfg.get("price_override")
    if not p or not isinstance(spec, str) or "price_in=" in spec:
        return spec
    sep = "&" if "?" in spec else "?"
    return f"{spec}{sep}price_in={p['input']}&price_out={p['output']}"


@dataclass
class TestResult:
    model: str
    suite: str
    n: int
    accuracy: float
    chance: float
    cost_usd: float
    spent_usd: float
    by_family: dict = field(default_factory=dict)
    errors: int = 0
    report_path: Path | None = None
    results_path: Path | None = None

    def __str__(self) -> str:
        lines = [f"{self.model} on '{self.suite}': {100 * self.accuracy:.1f}% of {self.n} tasks "
                 f"(chance {100 * self.chance:.1f}%) · cost ${self.cost_usd:.4f}"]
        for fam, (k, n) in sorted(self.by_family.items()):
            lines.append(f"  {fam:16} {100 * k / n:5.1f}%  ({k}/{n})")
        if self.errors:
            lines.append(f"  {self.errors} calls failed and were not scored")
        if self.report_path:
            lines.append(f"  report: {self.report_path}")
        return "\n".join(lines)


def estimate(model, tasks, variants) -> float:
    from vtf.scoring.score import build_prompt

    return sum(model.estimate(build_prompt(t, v)) for t in tasks for v in variants)


def test_model(model, api_key: str | None = None, suite: str = "quick", *, max_usd: float | None = None,
               max_calls: int | None = None, price_in: float | None = None, price_out: float | None = None,
               workers: int = 6, variants: list[int] | None = None, out_dir: str | Path | None = None,
               config: dict | None = None, report: bool = True, name: str | None = None,
               log: Callable = print) -> TestResult:
    """Generate (once) and verify a suite, ask the model every verified question, score it, build the report.

    model: a spec such as "openai:gpt-6-luna", "anthropic:<model>", "gemini:<model>?effort=low",
           "openrouter:<vendor>/<model>", "ollama:<model>", "compat:<model>?base_url=...",
           or a Python function fn(image_path, prompt) -> str.
    """
    from vtf.evaluate import evaluate, summarize_results
    from vtf.models.base import make_model
    from vtf.verify.runner import passed_ids

    cfg = configure(config, api_key=api_key, max_usd=max_usd, max_calls=max_calls,
                    price_in=price_in, price_out=price_out, out_dir=out_dir)
    root = ensure_suite(cfg, suite, log=log)
    ok = passed_ids(root)
    tasks = [t for t in load_tasks(root / "tasks.jsonl") if ok is None or t.id in ok]
    variants = variants or cfg.get("eval", {}).get("variants", [0])

    for b in BASELINES:  # free scorer sanity checks, shown in the report
        if not (root / "results" / f"{b}.jsonl").exists():
            evaluate(root, tasks, make_model(b), variants, progress=False)

    m = make_model(with_price(model, cfg), cfg)
    if name:
        m.name = name
    rows = evaluate(root, tasks, m, variants, workers=workers, progress=log is print)
    s = summarize_results(rows)
    fam = defaultdict(lambda: [0, 0])
    for r in rows:
        fam[r["family"]][0] += int(r["correct"])
        fam[r["family"]][1] += 1
    from vtf.evaluate import safe_name

    result = TestResult(model=m.name, suite=suite, n=s["n"], accuracy=s["accuracy"], chance=s["chance"],
                        cost_usd=s["cost_usd"], spent_usd=s.get("spent_usd", 0.0),
                        by_family={k: tuple(v) for k, v in fam.items()},
                        errors=len(tasks) * len(variants) - len(rows),
                        results_path=root / "results" / f"{safe_name(m.name)}.jsonl")
    if report and rows:
        from vtf.report.build import build_report

        base = out_root(cfg)
        roots = sorted(p.parent for p in base.glob("*/manifest.json"))
        result.report_path = build_report(roots, base / "report" / "index.html", cfg.get("cache_dir", ".cache"))
    return result


if __name__ == "__main__":  # pragma: no cover
    print(test_model(sys.argv[1], suite=sys.argv[2] if len(sys.argv) > 2 else "quick"))
