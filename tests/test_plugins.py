"""An external task family plugs in without touching the package (examples/stripes_family.py)."""

import json
from pathlib import Path

from vtf.core.family import REGISTRY, discover
from vtf.pipeline import generate_dataset, load_config, load_tasks
from vtf.verify.runner import verify_dataset

EXAMPLE = str(Path(__file__).resolve().parent.parent / "examples" / "stripes_family.py")


def test_example_plugin_generates_and_verifies(tmp_path, monkeypatch):
    monkeypatch.setenv("VTF_PLUGINS", EXAMPLE)
    assert "stripes" in discover()
    root = tmp_path / "stripes"
    tasks = generate_dataset(load_config(), root, only=["stripes"], images=6)
    summary = verify_dataset(root, load_tasks(root / "tasks.jsonl"), json.loads((root / "manifest.json").read_text()))
    assert len(tasks) == 6 and summary["passed"] == 6
    assert summary["checks"]["pixel_red_runs"]["passed"] == 6
    REGISTRY.pop("stripes", None)
