"""Task data model: one record per (image, question)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

ANSWER_TYPES = ("number", "count", "label", "yesno", "none")


@dataclass
class Answer:
    """The verified answer to a task.

    type:
      number  - real value, correct if |reply - value| <= tolerance
      count   - integer, correct if exact (tolerance usually 0)
      label   - one of `choices`
      yesno   - "yes" or "no"
      none    - the question is unanswerable from the image; expected reply is NONE
    """

    type: str
    value: Any
    tolerance: float = 0.0
    choices: list[str] | None = None  # valid labels (label type); also used by baselines
    range: list[float] | None = None  # plausible numeric range [lo, hi] (baselines, chance)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Answer":
        return cls(**d)


@dataclass
class Task:
    id: str
    family: str
    subtype: str
    capability: str
    template: str  # question template key, e.g. "bar.max_label"
    difficulty: str
    seed: int
    item_index: int
    dials: dict
    image: str  # path relative to the dataset directory
    questions: list[str]  # alternative phrasings of the same question
    answer: Answer
    distractors: dict[str, Any] = field(default_factory=dict)  # error_type -> plausible wrong value
    pair: dict | None = None  # {"id": ..., "role": ...} for paired experiments
    svg: str | None = None
    image_sha256: str | None = None
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["answer"] = self.answer.to_dict()
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Task":
        d = dict(d)
        d["answer"] = Answer.from_dict(d["answer"])
        return cls(**d)
