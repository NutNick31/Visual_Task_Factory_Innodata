"""Dataset generation and I/O."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from vtf.core.family import DIFFICULTIES, Context, Item, discover, get_family
from vtf.core.render import sha256_file
from vtf.core.rng import derive_seed, make_rng
from vtf.core.task import Task

DEFAULT_CONFIG = Path(__file__).resolve().parent / "default_config.yaml"
LOCAL_CONFIGS = ("vtf.yaml", "config.yaml")


def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in (over or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path: str | Path | None = None) -> dict:
    """Built-in defaults, overridden by --config <file> or a vtf.yaml/config.yaml in the working directory."""
    cfg = yaml.safe_load(DEFAULT_CONFIG.read_text()) or {}
    local = Path(path) if path else next((Path(n) for n in LOCAL_CONFIGS if Path(n).exists()), None)
    if local is not None:
        cfg = _merge(cfg, yaml.safe_load(local.read_text()) or {})
    return cfg


def enabled_families(cfg: dict, only: list[str] | None = None) -> dict[str, dict]:
    discover()
    fams = {}
    for name, fcfg in (cfg.get("families") or {}).items():
        fcfg = fcfg or {}
        if only is not None:
            if name in only:
                fams[name] = fcfg
        elif fcfg.get("enabled", True):
            fams[name] = fcfg
    if only:
        missing = set(only) - set(fams)
        for name in missing:  # allowed even if absent from config: use defaults
            fams[name] = {}
    return fams


def item_for(family: str, index: int, master_seed: int, levels=DIFFICULTIES) -> Item:
    return Item(family=family, index=index, seed=derive_seed(master_seed, family, index),
                difficulty=levels[index % len(levels)], n_levels=len(levels))


def generate_item(fam, item: Item, ctx: Context) -> list[Task]:
    """Generate one item. Replaying this with the same item reproduces it exactly."""
    ctx.ensure()
    rng = make_rng(item.seed)
    dials = fam.sample_dials(rng, item)
    tasks = fam.generate(rng, dials, ctx, item)
    hashes: dict[str, str] = {}
    for t in tasks:
        if t.image not in hashes:
            hashes[t.image] = sha256_file(ctx.root / t.image)
        t.image_sha256 = hashes[t.image]
    return tasks


def generate_dataset(cfg: dict, out_dir: Path, only: list[str] | None = None,
                     seed: int | None = None, images: int | None = None,
                     levels: list[str] | None = None) -> list[Task]:
    master = seed if seed is not None else int(cfg.get("dataset", {}).get("seed", 0))
    levels = tuple(levels or cfg.get("dataset", {}).get("difficulties") or DIFFICULTIES)
    ctx = Context(root=Path(out_dir), render=cfg.get("render", {}))
    ctx.ensure()
    all_tasks: list[Task] = []
    for name, fcfg in enabled_families(cfg, only).items():
        fam = get_family(name, fcfg)
        n = images if images is not None else int(fcfg.get("images", 30))
        for i in range(n):
            all_tasks.extend(generate_item(fam, item_for(name, i, master, levels), ctx))
    save_tasks(all_tasks, Path(out_dir) / "tasks.jsonl")
    manifest = {"seed": master, "difficulties": list(levels), "families": list(enabled_families(cfg, only)),
                "num_tasks": len(all_tasks),
                "num_images": len({t.image for t in all_tasks}),
                "render": ctx.render, "family_config": enabled_families(cfg, only)}
    (Path(out_dir) / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return all_tasks


def save_tasks(tasks: list[Task], path: Path) -> None:
    with open(path, "w") as f:
        for t in tasks:
            f.write(json.dumps(t.to_dict()) + "\n")


def load_tasks(path: Path) -> list[Task]:
    with open(path) as f:
        return [Task.from_dict(json.loads(line)) for line in f if line.strip()]


def read_jsonl(path: Path) -> list[dict]:
    if not Path(path).exists():
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(rows: list[dict], path: Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
