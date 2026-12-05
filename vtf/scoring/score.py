"""Score a model reply against a task's verified answer and classify the error."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from vtf.core.task import Task
from vtf.scoring.normalize import (
    extract_answer,
    is_none_answer,
    match_label,
    parse_number,
    parse_yesno,
)

PROMPT_TEMPLATE = (
    "Look at the image and answer the question.\n"
    "Question: {question}\n\n"
    "Give your final answer on the last line in the form 'ANSWER: <answer>'. "
    "Use a number for numeric answers (no units), the label exactly as shown in the image for "
    "categories, and yes or no for yes/no questions. "
    "If the question cannot be answered from the image, reply 'ANSWER: NONE'."
)


def build_prompt(task: Task, variant: int = 0) -> str:
    q = task.questions[variant % len(task.questions)]
    return PROMPT_TEMPLATE.format(question=q)


@dataclass
class ScoreResult:
    extracted: str | None
    value: Any
    correct: bool
    error_type: str | None

    def to_dict(self) -> dict:
        return asdict(self)


def _matches(distractor: Any, value: Any, tol: float) -> bool:
    items = distractor if isinstance(distractor, list) else [distractor]
    for d in items:
        if isinstance(d, (int, float)) and isinstance(value, (int, float)):
            if abs(d - value) <= max(tol, 1e-9):
                return True
        elif d == value:
            return True
    return False


def _distractor_error(task: Task, value: Any) -> str | None:
    for key, d in task.distractors.items():
        if _matches(d, value, task.answer.tolerance):
            return key
    return None


def score(task: Task, raw: str | None, family=None) -> ScoreResult:
    ans = task.answer
    text = extract_answer(raw)
    if text is None:
        return ScoreResult(None, None, False, "format_error")

    if is_none_answer(text):
        if ans.type == "none":
            return ScoreResult(text, None, True, None)
        return ScoreResult(text, None, False, "false_refusal")

    if ans.type == "none":
        return ScoreResult(text, text, False, "hallucination")

    value: Any
    err: str | None = None
    if ans.type in ("number", "count"):
        value = parse_number(text)
        if value is None:
            return ScoreResult(text, None, False, "format_error")
        diff = abs(value - float(ans.value))
        correct = diff <= ans.tolerance + 1e-9
        if not correct:
            err = _distractor_error(task, value)
            if err is None:
                if ans.type == "count" and abs(diff - 1) < 1e-9:
                    err = "off_by_one"
                elif ans.type == "number" and diff <= 3 * max(ans.tolerance, 1e-9):
                    err = "imprecise"
                else:
                    err = "wrong_value"
    elif ans.type == "label":
        value = match_label(text, ans.choices or [])
        if value is None:
            return ScoreResult(text, text, False, "invalid_label")
        correct = value == ans.value
        if not correct:
            err = _distractor_error(task, value) or "wrong_label"
    elif ans.type == "yesno":
        value = parse_yesno(text)
        if value is None:
            return ScoreResult(text, text, False, "format_error")
        correct = value == ans.value
        if not correct:
            err = "wrong_yesno"
    else:
        raise ValueError(f"unknown answer type {ans.type}")

    if not correct and family is not None:
        err = family.classify_error(task, value) or err
    return ScoreResult(text, value, correct, err)


def chance_accuracy(task: Task) -> float:
    """Expected accuracy of uniform random guessing over the answer space."""
    a = task.answer
    if a.type == "label":
        return 1.0 / max(1, len(a.choices or []))
    if a.type == "yesno":
        return 0.5
    if a.type == "count":
        lo, hi = a.range or [0, 10]
        return 1.0 / (int(hi) - int(lo) + 1)
    if a.type == "number":
        lo, hi = a.range or [0, 100]
        width = max(hi - lo, 1e-9)
        return min(1.0, 2 * a.tolerance / width)
    if a.type == "none":
        return 0.0  # a guesser that never says NONE
    return 0.0
