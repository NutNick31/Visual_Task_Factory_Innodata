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


def make_model(spec, config: dict | None = None) -> Model:
    """Model from a spec string, e.g. 'openai:gpt-6-luna', 'anthropic:<model>?effort=low',
    'openrouter:<vendor>/<model>', 'ollama:<model>', 'compat:<model>?base_url=...', or the offline
    baselines 'oracle', 'random', 'majority'. A Python function fn(image_path, prompt) -> str also works."""
    from vtf.models import offline

    if callable(spec) and not isinstance(spec, str):
        from vtf.models.providers import CallableModel

        return CallableModel(spec)
    kind, _, arg = spec.partition(":")
    if kind == "oracle":
        return offline.OracleModel()
    if kind == "random":
        return offline.RandomModel(seed=int(arg) if arg else 0)
    if kind == "majority":
        return offline.MajorityModel()
    if kind == "openai":
        from vtf.models.openai_model import OpenAIModel

        return OpenAIModel(arg, config or {})
    from vtf.models.providers import PROVIDERS

    if kind in PROVIDERS and arg:
        return PROVIDERS[kind](arg, config or {})
    known = ", ".join(["openai"] + sorted(PROVIDERS))
    raise ValueError(f"unknown model spec '{spec}'. Use <provider>:<model> with provider one of: {known}; "
                     "or oracle | random | majority")
