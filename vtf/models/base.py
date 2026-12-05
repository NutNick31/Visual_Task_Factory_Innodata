"""Model adapter interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

from vtf.core.task import Task


@dataclass
class Reply:
    text: str
    cost_usd: float = 0.0
    cached: bool = False
    latency_s: float = 0.0
    error: str | None = None


class Model(ABC):
    name: str = "model"
    offline: bool = True  # offline models cost nothing and need no network

    def prepare(self, tasks: list[Task]) -> None:
        """Optional: see the whole dataset first (used by the majority baseline)."""

    @abstractmethod
    def answer(self, task: Task, prompt: str, image_path: Path, variant: int) -> Reply:
        ...


def make_model(spec: str, config: dict | None = None) -> Model:
    """Model from a spec string: 'oracle', 'random', 'majority', later 'openai:<model>'."""
    from vtf.models import offline

    kind, _, arg = spec.partition(":")
    if kind == "oracle":
        return offline.OracleModel()
    if kind == "random":
        return offline.RandomModel(seed=int(arg) if arg else 0)
    if kind == "majority":
        return offline.MajorityModel()
    if kind == "openai":
        from vtf.models.openai_model import OpenAIModel  # added in Phase 3

        return OpenAIModel(arg, config or {})
    raise ValueError(f"unknown model spec '{spec}'")
