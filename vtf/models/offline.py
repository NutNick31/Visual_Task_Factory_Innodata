"""Offline baseline models. They cost nothing and validate the scorer:

- oracle:   always correct, but phrased in varied surface forms. Must score 100%.
- random:   uniform guess over the answer space. Should score close to chance.
- majority: the most common answer for each question template. Shows how much a model could
            score by exploiting answer-distribution bias instead of looking at the image.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from vtf.core.rng import derive_seed, make_rng, pick
from vtf.core.task import Task
from vtf.models.base import Model, Reply

NUMBER_NAMES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
                "ten"]


class OracleModel(Model):
    name = "oracle"

    def answer(self, task: Task, prompt: str, image_path: Path, variant: int) -> Reply:
        a = task.answer
        rng = make_rng(derive_seed("oracle", task.id, variant))
        style = int(rng.integers(4))
        if a.type == "none":
            body = pick(rng, ["NONE", "none", "N/A", "Cannot be determined"])
        elif a.type == "count":
            v = int(a.value)
            body = NUMBER_NAMES[v] if style == 0 and v < len(NUMBER_NAMES) else str(v)
        elif a.type == "number":
            v = float(a.value)
            body = [f"{v:g}", f"{v:.1f}", f"{v:,g}", f"about {v:g}"][style]
        elif a.type == "label":
            body = [a.value, a.value.upper(), a.value.lower(), f"{a.value}."][style]
        else:
            body = [a.value, a.value.capitalize(), f"{a.value}.", a.value.upper()][style]
        preamble = ["", "Looking at the image carefully.\n", "Reasoning: done.\n", "Sure!\n"][style]
        return Reply(f"{preamble}ANSWER: {body}")


class RandomModel(Model):
    name = "random"

    def __init__(self, seed: int = 0):
        self.seed = seed

    def answer(self, task: Task, prompt: str, image_path: Path, variant: int) -> Reply:
        a = task.answer
        rng = make_rng(derive_seed("random", self.seed, task.id, variant))
        lo, hi = a.range or [0, 100]
        if a.type == "label":
            body = pick(rng, a.choices or ["?"])
        elif a.type == "yesno":
            body = pick(rng, ["yes", "no"])
        elif a.type == "count":
            body = str(int(rng.integers(int(lo), int(hi) + 1)))
        else:  # number, and "none" (a guesser never refuses)
            body = f"{rng.uniform(lo, hi):.1f}"
        return Reply(f"ANSWER: {body}")


def visible_key(task: Task) -> str:
    """What a model can tell from the question wording alone. Unanswerable questions are worded
    exactly like their answerable counterparts, so they share a key."""
    disguise = {"bar.unanswerable": "bar.value", "line.unanswerable": "line.value",
                "pie.unanswerable": "pie.percent"}
    return disguise.get(task.template, task.template)


class MajorityModel(Model):
    name = "majority"

    def __init__(self):
        self.best: dict[str, str] = {}

    def prepare(self, tasks: list[Task]) -> None:
        groups: dict[str, list] = defaultdict(list)
        for t in tasks:
            groups[visible_key(t)].append(t.answer)
        for key, answers in groups.items():
            nums = [float(a.value) for a in answers if a.type in ("number", "count")]
            nones = sum(a.type == "none" for a in answers)
            if nones > len(answers) / 2:
                self.best[key] = "NONE"
            elif nums:
                self.best[key] = f"{median(nums):g}"
            else:
                self.best[key] = Counter(str(a.value) for a in answers if a.type != "none").most_common(1)[0][0]

    def answer(self, task: Task, prompt: str, image_path: Path, variant: int) -> Reply:
        return Reply(f"ANSWER: {self.best.get(visible_key(task), 'NONE')}")
