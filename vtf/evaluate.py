"""Run a model over a dataset and score every reply."""

from __future__ import annotations

import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from vtf.core.family import get_family
from vtf.core.rng import derive_seed, make_rng
from vtf.core.task import Task
from vtf.models.base import Model
from vtf.models.budget import BudgetExceeded
from vtf.pipeline import write_jsonl
from vtf.scoring.score import build_prompt, chance_accuracy, score


def safe_name(model_name: str) -> str:
    for ch in ":/?&=[],":
        model_name = model_name.replace(ch, "_")
    return model_name.strip("_")


def stratified_sample(tasks: list[Task], n: int, seed: int = 0) -> list[Task]:
    """About n tasks, balanced over (family, subtype), keeping paired tasks together."""
    groups: dict[str, list[Task]] = defaultdict(list)
    for t in tasks:
        groups[(t.pair or {}).get("id") or t.id].append(t)
    strata: dict[tuple, list[list[Task]]] = defaultdict(list)
    for g in groups.values():
        strata[(g[0].family, g[0].subtype)].append(g)
    rng = make_rng(derive_seed("sample", seed))
    for k in strata:
        order = rng.permutation(len(strata[k]))
        strata[k] = [strata[k][int(i)] for i in order]
    chosen: list[Task] = []
    keys = sorted(strata)
    i = 0
    while len(chosen) < n and any(strata[k] for k in keys):
        k = keys[i % len(keys)]
        if strata[k]:
            chosen.extend(strata[k].pop())
        i += 1
    ids = {t.id for t in chosen}
    return [t for t in tasks if t.id in ids]  # keep dataset order


def _row(t: Task, v: int, model: Model, reply, res, latency: float) -> dict:
    return {
        "task_id": t.id, "variant": v, "model": model.name,
        "family": t.family, "subtype": t.subtype, "template": t.template,
        "capability": t.capability, "difficulty": t.difficulty,
        "pair": t.pair, "answer": t.answer.value, "answer_type": t.answer.type,
        "raw": reply.text, "extracted": res.extracted, "value": res.value,
        "correct": res.correct, "error_type": res.error_type, "chance": chance_accuracy(t),
        "cost_usd": reply.cost_usd, "cached": reply.cached, "latency_s": round(latency, 3),
        "margin": t.meta.get("margin"), "labeled": t.meta.get("labeled"),
        "dials": t.dials,
    }


def evaluate(root: Path, tasks: list[Task], model: Model, variants: list[int],
             progress: bool = True, workers: int = 6) -> list[dict]:
    root = Path(root)
    model.prepare(tasks)
    families = {t.family: get_family(t.family) for t in tasks}
    jobs = [(t, v) for t in tasks for v in variants]

    def run(job):
        t, v = job
        prompt = build_prompt(t, v)
        start = time.time()
        reply = model.answer(t, prompt, root / t.image, v)
        if reply.error:
            return None, reply.error
        res = score(t, reply.text, families[t.family])
        return _row(t, v, model, reply, res, reply.latency_s or time.time() - start), None

    rows: list[dict] = []
    errors: list[str] = []
    stopped = None
    if model.offline:
        for job in jobs:
            r, e = run(job)
            if r is not None:
                rows.append(r)
            else:
                errors.append(e)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(run, j) for j in jobs]
            for i, f in enumerate(futures, 1):
                try:
                    r, e = f.result()
                except BudgetExceeded as ex:
                    stopped = str(ex)
                    for g in futures[i:]:
                        g.cancel()
                    break
                if r is not None:
                    rows.append(r)
                else:
                    errors.append(e)
                if progress and i % 25 == 0:
                    spent = sum(x["cost_usd"] for x in rows if not x["cached"])
                    print(f"  {i}/{len(jobs)} done · ${spent:.4f} this run")
    if errors:
        print(f"  {len(errors)} calls failed (not scored). First error: {errors[0][:200]}")
    if stopped:
        print(f"  STOPPED: {stopped}")
    write_jsonl(rows, root / "results" / f"{safe_name(model.name)}.jsonl")
    return rows


def summarize_results(rows: list[dict]) -> dict:
    n = len(rows)
    if n == 0:
        return {"n": 0, "accuracy": 0.0, "chance": 0.0, "cost_usd": 0.0}
    acc = sum(r["correct"] for r in rows) / n
    chance = sum(r["chance"] for r in rows) / n
    cost = sum(r["cost_usd"] for r in rows)  # list price of every answer, cached or not
    fresh = sum(r["cost_usd"] for r in rows if not r.get("cached"))
    return {"n": n, "accuracy": acc, "chance": chance, "cost_usd": cost, "spent_usd": fresh}
