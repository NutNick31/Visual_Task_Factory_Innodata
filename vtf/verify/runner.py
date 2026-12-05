"""Verification: prove every task's answer is correct, unambiguous and reproducible.

Checks per task:
  generic     image exists, answer well-formed, distractors differ from the answer
  family      independent re-derivation of the answer + unambiguity guards (family.verify)
  determinism regenerate the item from its seed in a scratch directory; image hash must match
"""

from __future__ import annotations

import tempfile
from collections import defaultdict
from pathlib import Path

from vtf.core.family import Check, Context, Item, get_family
from vtf.core.task import ANSWER_TYPES, Task
from vtf.pipeline import generate_item, load_config, write_jsonl


def generic_checks(task: Task, root: Path) -> list[Check]:
    a = task.answer
    checks = [
        Check("image_exists", (root / task.image).exists(), task.image),
        Check("answer_type_valid", a.type in ANSWER_TYPES, a.type),
        Check("has_question", bool(task.questions) and all(q.strip() for q in task.questions)),
    ]
    if a.type == "label":
        checks.append(Check("label_choices_present", bool(a.choices) and a.value in a.choices))
    if a.type in ("number", "count") and a.range:
        checks.append(Check("answer_in_range", a.range[0] <= float(a.value) <= a.range[1],
                            f"{a.value} in {a.range}"))
    clash = [k for k, d in task.distractors.items()
             if (d == a.value) or (isinstance(d, list) and a.type == "label" and a.value in d)]
    checks.append(Check("distractors_differ", not clash, ",".join(clash)))
    return checks


def determinism_checks(tasks: list[Task], family_cfgs: dict, render_cfg: dict, n_levels: int = 3) -> dict[str, Check]:
    """Regenerate each item from its seed and compare image hashes. Returns image -> Check."""
    by_item: dict[tuple, list[Task]] = defaultdict(list)
    for t in tasks:
        by_item[(t.family, t.item_index, t.seed, t.difficulty)].append(t)
    out: dict[str, Check] = {}
    with tempfile.TemporaryDirectory() as tmp:
        ctx = Context(root=Path(tmp), render=render_cfg)
        ctx.ensure()
        for (fam_name, idx, seed, diff), group in by_item.items():
            fam = get_family(fam_name, family_cfgs.get(fam_name, {}))
            regen = generate_item(fam, Item(fam_name, idx, seed, diff, n_levels), ctx)
            regen_hash = {t.image: t.image_sha256 for t in regen}
            regen_ids = {t.id for t in regen}
            for t in group:
                same = regen_hash.get(t.image) == t.image_sha256 and t.id in regen_ids
                out[t.image] = Check("deterministic", same, "image hash matches regeneration" if same else "MISMATCH")
    return out


def verify_dataset(root: Path, tasks: list[Task], manifest: dict, determinism: bool = True) -> dict:
    root = Path(root)
    fam_cfgs = manifest.get("family_config", {})
    families = {name: get_family(name, cfg) for name, cfg in fam_cfgs.items()}
    ctx = Context(root=root, render=manifest.get("render", {}))
    det = determinism_checks(tasks, fam_cfgs, ctx.render, len(manifest.get("difficulties", [1, 2, 3]))) if determinism else {}
    rows = []
    for t in tasks:
        fam = families.get(t.family) or get_family(t.family)
        checks = generic_checks(t, root) + fam.verify(t, ctx)
        if t.image in det:
            checks.append(det[t.image])
        rows.append({"id": t.id, "family": t.family, "subtype": t.subtype,
                     "passed": all(c.passed for c in checks),
                     "checks": [c.__dict__ for c in checks]})
    write_jsonl(rows, root / "verification.jsonl")
    summary = summarize(rows)
    return summary


def summarize(rows: list[dict]) -> dict:
    by_check: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for r in rows:
        for c in r["checks"]:
            by_check[c["name"]][0] += int(c["passed"])
            by_check[c["name"]][1] += 1
    return {
        "tasks": len(rows),
        "passed": sum(r["passed"] for r in rows),
        "failed_ids": [r["id"] for r in rows if not r["passed"]],
        "checks": {k: {"passed": v[0], "total": v[1]} for k, v in sorted(by_check.items())},
    }


def passed_ids(root: Path) -> set[str] | None:
    from vtf.pipeline import read_jsonl

    rows = read_jsonl(Path(root) / "verification.jsonl")
    if not rows:
        return None
    return {r["id"] for r in rows if r["passed"]}
