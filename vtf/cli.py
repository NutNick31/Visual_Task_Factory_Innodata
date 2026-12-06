"""Command-line interface.

  vtf test --model <provider>:<model> [--suite quick]    test any vision model end to end
  vtf suites | providers | families                     what is available
  vtf generate | verify | eval | report | run           the individual steps
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from vtf import __version__


def _dataset_dir(args, cfg) -> Path:
    if getattr(args, "dataset", None):
        return Path(args.dataset)
    d = cfg.get("dataset", {})
    return Path(d.get("out_dir", "vtf_out")) / d.get("name", "standard")


def _config(args) -> dict:
    """Config file + command-line overrides (API key, budget, prices, output folder)."""
    from vtf.pipeline import load_config
    from vtf.suites import configure

    return configure(load_config(args.config), api_key=getattr(args, "api_key", None),
                     max_usd=getattr(args, "max_usd", None), max_calls=getattr(args, "max_calls", None),
                     price_in=getattr(args, "price_in", None), price_out=getattr(args, "price_out", None),
                     out_dir=getattr(args, "out_dir", None))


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
    from vtf.suites import with_price
    from vtf.verify.runner import passed_ids

    cfg = _config(args)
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
    model = make_model(with_price(args.model, cfg), cfg)
    if not model.offline:
        print(_estimate_line(model, tasks, variants))
        if args.dry_run:
            return 0
    rows = evaluate(root, tasks, model, variants, workers=args.workers)
    s = summarize_results(rows)
    print(f"{model.name}: {s['n']} answers · accuracy {100 * s['accuracy']:.1f}% "
          f"(chance {100 * s['chance']:.1f}%) · cost ${s['cost_usd']:.4f} (spent now ${s['spent_usd']:.4f}, rest from cache)")
    return 0


def _estimate_line(model, tasks, variants) -> str:
    from vtf.suites import estimate

    n = len(tasks) * len(variants)
    if getattr(model, "price_known", True):
        return (f"{model.name}: {n} calls, estimated ${estimate(model, tasks, variants):.4f} "
                f"(spent so far ${model.budget.spent():.4f} of ${model.budget.max_usd:.2f} cap)")
    return (f"{model.name}: {n} calls; price unknown, so no USD estimate or cap (pass --price-in/--price-out). "
            f"Capped at {model.max_calls} calls.")


def cmd_test(args) -> int:
    """Test any model end to end: suite -> verify -> ask -> score -> report."""
    from vtf.models.base import make_model
    from vtf.pipeline import load_tasks
    from vtf.suites import ensure_suite, test_model, with_price
    from vtf.verify.runner import passed_ids

    cfg = _config(args)
    variants = [int(v) for v in args.variants.split(",")] if args.variants else None
    root = ensure_suite(cfg, args.suite)
    ok = passed_ids(root)
    tasks = [t for t in load_tasks(root / "tasks.jsonl") if ok is None or t.id in ok]
    for spec in args.model:
        try:
            model = make_model(with_price(spec, cfg), cfg)
        except ValueError as e:
            print(f"error: {e}")
            return 2
        if not model.offline:
            print(_estimate_line(model, tasks, variants or cfg.get("eval", {}).get("variants", [0])))
            if getattr(model, "needs_key", False) and not model.api_key:
                print(f"error: {model._missing_key()}")
                return 2
            if args.dry_run:
                continue
            if not args.yes and sys.stdin.isatty():
                if input("continue? [y/N] ").strip().lower() not in ("y", "yes"):
                    print("cancelled")
                    continue
        if args.dry_run:
            continue
        result = test_model(spec, suite=args.suite, config=cfg, workers=args.workers, variants=variants,
                            report=not args.no_report)
        print(result)
    return 0


def cmd_suites(args) -> int:
    from vtf.pipeline import load_config

    cfg = load_config(args.config)
    for name, spec in (cfg.get("suites") or {}).items():
        print(f"{name:10} {spec.get('description', '')}")
    return 0


def cmd_providers(args) -> int:
    from vtf.models.providers import PROVIDERS

    rows = [("openai", "OPENAI_API_KEY", "OpenAI Responses API", "openai:gpt-6-luna")]
    for name, cls in sorted(PROVIDERS.items()):
        doc = (cls.__doc__ or "").strip().splitlines()[0]
        example = {"compat": "compat:<model>?base_url=http://host:port/v1", "anthropic": "anthropic:<model>",
                   "gemini": "gemini:<model>", "litellm": "litellm:<provider>/<model>",
                   "openrouter": "openrouter:<vendor>/<model>"}.get(name, f"{name}:<model>")
        rows.append((name, cls.key_env or "-", doc, example))
    print(f"{'provider':11} {'key variable':20} {'example spec':42} about")
    for name, env, doc, ex in rows:
        print(f"{name:11} {env:20} {ex:42} {doc}")
    print("\noptions after '?': effort=low|medium|high  detail=low|high  max_tokens=N  "
          "price_in=X&price_out=Y  base_url=URL  key_env=NAME")
    return 0


def cmd_report(args) -> int:
    from vtf.report.build import build_report

    cfg = _config(args)
    if getattr(args, "datasets", None):
        roots = [Path(p) for p in args.datasets.split(",")]
    elif getattr(args, "dataset", None):
        roots = [Path(args.dataset)]
    else:  # every dataset under the output directory
        base = Path(cfg.get("dataset", {}).get("out_dir", "vtf_out"))
        roots = sorted(p.parent for p in base.glob("*/manifest.json"))
    out = Path(args.out) if getattr(args, "out", None) else roots[0].parent / "report" / "index.html"
    if not roots:
        print("no datasets found: run `vtf test --model ...` or `vtf generate` first")
        return 1
    out = build_report(roots, out, cfg.get("cache_dir", ".cache"))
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
    p = argparse.ArgumentParser(prog="vtf", description="Visual Task Factory: verified visual tasks for testing "
                                "multimodal models. Start with: vtf test --model <provider>:<model>")
    p.add_argument("--version", action="version", version=f"vtf {__version__}")
    p.add_argument("--config", help="config file (default: ./vtf.yaml or ./config.yaml over built-in defaults)")
    p.add_argument("--plugin", action="append", help="extra task-family module or .py file (repeatable)")
    sub = p.add_subparsers(dest="cmd", required=True)

    def paid(sp):
        sp.add_argument("--api-key", help="API key (default: the provider's environment variable or .env)")
        sp.add_argument("--max-usd", type=float, help="spending cap across runs (default: budget.max_usd = 1.0)")
        sp.add_argument("--max-calls", type=int, help="call cap for models with unknown price (default 1000)")
        sp.add_argument("--price-in", type=float, help="USD per 1M input tokens, for estimates and the USD cap")
        sp.add_argument("--price-out", type=float, help="USD per 1M output tokens")

    sp = sub.add_parser("test", help="test a vision model end to end (suite, verify, ask, score, report)")
    sp.add_argument("--model", required=True, action="append",
                    help="<provider>:<model>[?options], repeatable; see `vtf providers`")
    sp.add_argument("--suite", default="quick", help="quick | standard | stress | counting (see `vtf suites`)")
    sp.add_argument("--out-dir", help="where suites and the report go (default: vtf_out)")
    paid(sp)
    sp.add_argument("--variants", help="question phrasings to ask, e.g. 0,1")
    sp.add_argument("--workers", type=int, default=6, help="parallel API calls")
    sp.add_argument("--dry-run", action="store_true", help="only show the cost estimate")
    sp.add_argument("--yes", "-y", action="store_true", help="do not ask before paid calls")
    sp.add_argument("--no-report", action="store_true")
    sp.set_defaults(fn=cmd_test)

    sp = sub.add_parser("suites", help="list ready-made test suites")
    sp.set_defaults(fn=cmd_suites)
    sp = sub.add_parser("providers", help="list supported model providers and their key variables")
    sp.set_defaults(fn=cmd_providers)

    sp = sub.add_parser("families", help="list task families")
    sp.set_defaults(fn=cmd_families)

    def ds(sp):
        sp.add_argument("--dataset", help="dataset directory (default: <out_dir>/<dataset.name>)")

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
    sp.add_argument("--model", required=True, help="<provider>:<model> (see `vtf providers`) | oracle | random | majority")
    paid(sp)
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
    if args.plugin:  # extra task families, e.g. --plugin my_families.py
        import os

        os.environ["VTF_PLUGINS"] = ",".join(filter(None, [os.environ.get("VTF_PLUGINS", ""), *args.plugin]))
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
