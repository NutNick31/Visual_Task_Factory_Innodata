"""Run a model over a dataset and score every reply."""

from __future__ import annotations

import time
from pathlib import Path

from vtf.core.family import get_family
from vtf.core.task import Task
from vtf.models.base import Model
from vtf.pipeline import write_jsonl
from vtf.scoring.score import build_prompt, chance_accuracy, score


def safe_name(model_name: str) -> str:
    return model_name.replace(":", "_").replace("/", "_")


def evaluate(root: Path, tasks: list[Task], model: Model, variants: list[int],
             progress: bool = True) -> list[dict]:
    root = Path(root)
    model.prepare(tasks)
    families = {}
    rows = []
    total = len(tasks) * len(variants)
    done = 0
    for t in tasks:
        fam = families.setdefault(t.family, get_family(t.family))
        for v in variants:
            prompt = build_prompt(t, v)
            start = time.time()
            reply = model.answer(t, prompt, root / t.image, v)
            res = score(t, reply.text if reply.error is None else None, fam)
            rows.append({
                "task_id": t.id, "variant": v, "model": model.name,
                "family": t.family, "subtype": t.subtype, "template": t.template,
                "capability": t.capability, "difficulty": t.difficulty,
                "pair": t.pair, "answer": t.answer.value, "answer_type": t.answer.type,
                "raw": reply.text, "extracted": res.extracted, "value": res.value,
                "correct": res.correct, "error_type": res.error_type if reply.error is None else "api_error",
                "api_error": reply.error, "chance": chance_accuracy(t),
                "cost_usd": reply.cost_usd, "cached": reply.cached,
                "latency_s": reply.latency_s or round(time.time() - start, 4),
                "margin": t.meta.get("margin"), "labeled": t.meta.get("labeled"),
            })
            done += 1
            if progress and not model.offline and done % 10 == 0:
                print(f"  {done}/{total}")
    write_jsonl(rows, root / "results" / f"{safe_name(model.name)}.jsonl")
    return rows


def summarize_results(rows: list[dict]) -> dict:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    acc = sum(r["correct"] for r in rows) / n
    chance = sum(r["chance"] for r in rows) / n
    cost = sum(r["cost_usd"] for r in rows)
    return {"n": n, "accuracy": acc, "chance": chance, "cost_usd": cost}
