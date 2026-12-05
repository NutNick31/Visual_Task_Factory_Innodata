import json
from vtf.core.family import Context, discover
from vtf.evaluate import evaluate, summarize_results
from vtf.models.base import make_model
from vtf.pipeline import generate_dataset, generate_item, item_for, load_config, load_tasks
from vtf.core.family import get_family
from vtf.verify.runner import verify_dataset


def test_registry_discovers_charts():
    assert "charts" in discover()


def test_same_seed_same_images(tmp_path):
    fam = get_family("charts", {"questions_per_image": 3})
    for i in range(6):
        item = item_for("charts", i, 123)
        a = generate_item(fam, item, Context(tmp_path / "a"))
        b = generate_item(fam, item, Context(tmp_path / "b"))
        assert [t.to_dict() for t in a] == [t.to_dict() for t in b]


def test_end_to_end_offline(tmp_path):
    cfg = load_config()
    root = tmp_path / "ds"
    tasks = generate_dataset(cfg, root, only=["charts"], images=9)
    assert tasks
    manifest = json.loads((root / "manifest.json").read_text())
    summary = verify_dataset(root, load_tasks(root / "tasks.jsonl"), manifest)
    assert summary["passed"] == summary["tasks"], summary["failed_ids"]

    oracle = summarize_results(evaluate(root, tasks, make_model("oracle"), [0, 1], progress=False))
    assert oracle["accuracy"] == 1.0
    rand = summarize_results(evaluate(root, tasks, make_model("random"), [0, 1], progress=False))
    assert rand["accuracy"] < 0.5


def test_generate_item_creates_files(tmp_path):
    fam = get_family("charts", {})
    tasks = generate_item(fam, item_for("charts", 0, 1), Context(tmp_path / "new"))
    assert all((tmp_path / "new" / t.image).exists() for t in tasks)


def test_report_builds_from_offline_results(tmp_path):
    from vtf.report.build import build_report

    cfg = load_config()
    root = tmp_path / "demo"
    tasks = generate_dataset(cfg, root, only=["charts", "counting"], images=8)
    verify_dataset(root, load_tasks(root / "tasks.jsonl"), json.loads((root / "manifest.json").read_text()))
    for spec in ("oracle", "random", "majority"):
        evaluate(root, tasks, make_model(spec), [0], progress=False)
    out = build_report([root], tmp_path / "report" / "index.html")
    page = out.read_text()
    assert page.startswith("<!DOCTYPE html>")
    for section in ("models", "validation", "variation", "method"):
        assert f"<section id='{section}'>" in page
