"""Command-line interface: vtf families | generate | verify | eval | report | run."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _dataset_dir(args, cfg) -> Path:
    if getattr(args, "dataset", None):
        return Path(args.dataset)
    d = cfg.get("dataset", {})
    return Path(d.get("out_dir", "out")) / d.get("name", "demo")


def cmd_families(args) -> int:
    from vtf.core.family import discover
    from vtf.pipeline import load_config

    cfg = load_config(args.config)
    conf = cfg.get("families") or {}
    for name, cls in sorted(discover().items()):
        state = "enabled" if (conf.get(name) or {}).get("enabled", name in conf) else "disabled"
        print(f"{name:16} {cls.capability:18} {state:9} {cls.description}")
    return 0


def cmd_generate(args) -> int:
    import shutil

    from vtf.pipeline import generate_dataset, load_config

    cfg = load_config(args.config)
    out = _dataset_dir(args, cfg)
    if out.exists() and args.clean:
        shutil.rmtree(out)
    only = args.families.split(",") if args.families else None
    levels = args.difficulties.split(",") if args.difficulties else None
    if args.subtypes:
        for name in (only or list((cfg.get("families") or {}))):
            cfg.setdefault("families", {}).setdefault(name, {})
            cfg["families"][name] = {**(cfg["families"][name] or {}), "subtypes": args.subtypes.split(",")}
    tasks = generate_dataset(cfg, out, only=only, seed=args.seed, images=args.images, levels=levels)
    print(f"generated {len(tasks)} tasks from {len({t.image for t in tasks})} images -> {out}")
    return 0


def cmd_verify(args) -> int:
    from vtf.pipeline import load_config, load_tasks
    from vtf.verify.runner import verify_dataset

    cfg = load_config(args.config)
    root = _dataset_dir(args, cfg)
    manifest = json.loads((root / "manifest.json").read_text())
    summary = verify_dataset(root, load_tasks(root / "tasks.jsonl"), manifest,
                             determinism=not args.no_determinism)
    print(f"verified: {summary['passed']}/{summary['tasks']} tasks passed all checks")
    for name, c in summary["checks"].items():
        print(f"  {name:24} {c['passed']}/{c['total']}")
    if summary["failed_ids"]:
        print("  failed:", ", ".join(summary["failed_ids"][:20]))
    return 0 if not summary["failed_ids"] else 1


def cmd_eval(args) -> int:
    from vtf.evaluate import evaluate, summarize_results
    from vtf.models.base import make_model
    from vtf.pipeline import load_config, load_tasks
    from vtf.verify.runner import passed_ids

    cfg = load_config(args.config)
    root = _dataset_dir(args, cfg)
    tasks = load_tasks(root / "tasks.jsonl")
    ok = passed_ids(root)
    if ok is None and not args.include_unverified:
        print("dataset not verified: run `vtf verify` first (or pass --include-unverified)")
        return 1
    if ok is not None and not args.include_unverified:
        tasks = [t for t in tasks if t.id in ok]
    if args.families:
        fams = set(args.families.split(","))
        tasks = [t for t in tasks if t.family in fams]
    if args.sample:
        from vtf.evaluate import stratified_sample

        tasks = stratified_sample(tasks, args.sample)
    if args.limit:
        tasks = tasks[: args.limit]
    variants = [int(v) for v in args.variants.split(",")] if args.variants else cfg.get("eval", {}).get("variants", [0])
    model = make_model(args.model, cfg)
    if not model.offline:
        from vtf.scoring.score import build_prompt

        est = sum(model.estimate(build_prompt(t, v)) for t in tasks for v in variants)
        print(f"{model.name}: {len(tasks) * len(variants)} calls, estimated ${est:.4f} "
              f"(spent so far ${model.budget.spent():.4f} of ${model.budget.max_usd:.2f} cap)")
        if args.dry_run:
            return 0
    rows = evaluate(root, tasks, model, variants, workers=args.workers)
    s = summarize_results(rows)
    print(f"{model.name}: {s['n']} answers · accuracy {100 * s['accuracy']:.1f}% "
          f"(chance {100 * s['chance']:.1f}%) · cost ${s['cost_usd']:.4f} (spent now ${s['spent_usd']:.4f}, rest from cache)")
    return 0


def cmd_report(args) -> int:
    from vtf.pipeline import load_config
    from vtf.report.build import build_report

    cfg = load_config(args.config)
    if getattr(args, "datasets", None):
        roots = [Path(p) for p in args.datasets.split(",")]
    elif getattr(args, "dataset", None):
        roots = [Path(args.dataset)]
    else:  # every dataset under the output directory
        base = Path(cfg.get("dataset", {}).get("out_dir", "out"))
        roots = sorted(p.parent for p in base.glob("*/manifest.json"))
    out = Path(args.out) if getattr(args, "out", None) else roots[0].parent / "report" / "index.html"
    out = build_report(roots, out)
    print(f"report -> {out}")
    return 0


def cmd_run(args) -> int:
    """Offline end-to-end: generate, verify, evaluate baselines, report."""
    args.clean = True
    rc = cmd_generate(args)
    rc = rc or cmd_verify(argparse.Namespace(**{**vars(args), "no_determinism": False}))
    for m in ("oracle", "random", "majority"):
        cmd_eval(argparse.Namespace(**{**vars(args), "model": m, "limit": None, "variants": None,
                                       "include_unverified": False, "sample": None, "workers": 1,
                                       "dry_run": False}))
    return rc or cmd_report(args)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="vtf", description="Visual Task Factory")
    p.add_argument("--config", help="config file (default: config.yaml)")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("families", help="list task families")
    sp.set_defaults(fn=cmd_families)

    def ds(sp):
        sp.add_argument("--dataset", help="dataset directory (default: out/<dataset.name>)")

    sp = sub.add_parser("generate", help="generate images and tasks")
    ds(sp)
    sp.add_argument("--families", help="comma-separated families (default: enabled in config)")
    sp.add_argument("--seed", type=int)
    sp.add_argument("--images", type=int, help="images per family (overrides config)")
    sp.add_argument("--clean", action="store_true", help="delete the dataset directory first")
    sp.add_argument("--difficulties", help="difficulty cycle, e.g. hard,extreme for a stress set")
    sp.add_argument("--subtypes", help="restrict the selected families to these subtypes")
    sp.set_defaults(fn=cmd_generate)

    sp = sub.add_parser("verify", help="verify answers, guards and determinism")
    ds(sp)
    sp.add_argument("--no-determinism", action="store_true")
    sp.set_defaults(fn=cmd_verify)

    sp = sub.add_parser("eval", help="evaluate a model")
    ds(sp)
    sp.add_argument("--model", required=True, help="oracle | random | majority | openai:<model>")
    sp.add_argument("--families")
    sp.add_argument("--limit", type=int, help="first N tasks")
    sp.add_argument("--sample", type=int, help="about N tasks, balanced across families/subtypes, pairs kept together")
    sp.add_argument("--variants", help="question phrasings to ask, e.g. 0,1")
    sp.add_argument("--workers", type=int, default=6, help="parallel calls for API models")
    sp.add_argument("--dry-run", action="store_true", help="only print the cost estimate")
    sp.add_argument("--include-unverified", action="store_true")
    sp.set_defaults(fn=cmd_eval)

    sp = sub.add_parser("report", help="build the HTML report (all datasets under out/ by default)")
    ds(sp)
    sp.add_argument("--datasets", help="comma-separated dataset directories")
    sp.add_argument("--out", help="output HTML path (default: out/report/index.html)")
    sp.set_defaults(fn=cmd_report)

    sp = sub.add_parser("run", help="offline end-to-end: generate, verify, baselines, report")
    ds(sp)
    sp.add_argument("--families")
    sp.add_argument("--seed", type=int)
    sp.add_argument("--images", type=int)
    sp.set_defaults(fn=cmd_run)

    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
