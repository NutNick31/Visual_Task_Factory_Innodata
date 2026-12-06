"""Task family base class and plugin registry.

A task family is a plugin: a module in ``vtf.families`` that defines a subclass of
``TaskFamily`` decorated with ``@register``. It is discovered automatically, so adding a family
means adding one file, and removing one means disabling it in config.yaml.
"""

from __future__ import annotations

import importlib
import os
import pkgutil
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from vtf.core.task import Task

REGISTRY: dict[str, type["TaskFamily"]] = {}
DIFFICULTIES = ("easy", "medium", "hard")  # default cycle; "extreme" exists for stress datasets
ALL_LEVELS = ("easy", "medium", "hard", "extreme")


def register(cls: type["TaskFamily"]) -> type["TaskFamily"]:
    if not cls.name:
        raise ValueError(f"{cls.__name__} has no name")
    if cls.name in REGISTRY and REGISTRY[cls.name] is not cls:
        raise ValueError(f"duplicate task family name: {cls.name}")
    REGISTRY[cls.name] = cls
    return cls


def discover() -> dict[str, type["TaskFamily"]]:
    """Built-in families plus plugins named in VTF_PLUGINS (module names or .py paths, comma-separated)."""
    import vtf.families

    for mod in pkgutil.iter_modules(vtf.families.__path__):
        if not mod.name.startswith("_"):
            importlib.import_module(f"vtf.families.{mod.name}")
    for entry in filter(None, (e.strip() for e in os.environ.get("VTF_PLUGINS", "").split(","))):
        _load_plugin(entry)
    return REGISTRY


_LOADED_PLUGINS: set[str] = set()


def _load_plugin(entry: str) -> None:
    if entry in _LOADED_PLUGINS:
        return
    if entry.endswith(".py"):
        import importlib.util

        path = Path(entry).resolve()
        spec = importlib.util.spec_from_file_location(f"vtf_plugin_{path.stem}", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    else:
        if os.getcwd() not in sys.path:
            sys.path.insert(0, os.getcwd())
        importlib.import_module(entry)
    _LOADED_PLUGINS.add(entry)


def get_family(name: str, config: dict | None = None) -> "TaskFamily":
    discover()
    if name not in REGISTRY:
        raise KeyError(f"unknown task family '{name}'. Known: {', '.join(sorted(REGISTRY))}")
    return REGISTRY[name](config or {})


@dataclass
class Context:
    """Where a family writes its files, plus render settings."""

    root: Path  # dataset directory
    render: dict = field(default_factory=dict)

    @property
    def image_dir(self) -> Path:
        return self.root / "images"

    @property
    def svg_dir(self) -> Path:
        return self.root / "svg"

    def ensure(self) -> None:
        self.image_dir.mkdir(parents=True, exist_ok=True)
        self.svg_dir.mkdir(parents=True, exist_ok=True)


@dataclass
class Item:
    """Identity of one generated image (which may yield several tasks)."""

    family: str
    index: int
    seed: int
    difficulty: str
    n_levels: int = 3  # length of the difficulty cycle; subtypes advance once per cycle

    @property
    def base_id(self) -> str:
        return f"{self.family}-{self.index:04d}"


@dataclass
class Check:
    name: str
    passed: bool
    detail: str = ""

    def __post_init__(self):
        self.passed = bool(self.passed)  # numpy bools are not JSON-serializable
        self.detail = str(self.detail)


class TaskFamily(ABC):
    name: str = ""
    capability: str = ""
    description: str = ""

    def __init__(self, config: dict):
        self.config = config

    @abstractmethod
    def sample_dials(self, rng: np.random.Generator, item: "Item") -> dict:
        """Choose the controlled factors for one image (item.difficulty, item.index)."""

    @abstractmethod
    def generate(self, rng: np.random.Generator, dials: dict, ctx: Context, item: Item) -> list[Task]:
        """Render the image(s) for one item and return its tasks."""

    def verify(self, task: Task, ctx: Context) -> list[Check]:
        """Family-specific checks: independent re-derivation and unambiguity guards."""
        return []

    def classify_error(self, task: Task, value: Any) -> str | None:
        """Optionally refine the error type of a wrong answer."""
        return None

    # Helper for subclasses
    def make_task(self, item: Item, dials: dict, **kw: Any) -> Task:
        return Task(
            family=self.name,
            capability=kw.pop("capability", self.capability),
            difficulty=item.difficulty,
            seed=item.seed,
            item_index=item.index,
            dials=dials,
            **kw,
        )
