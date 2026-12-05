"""OpenAI adapter tested against a fake API: caching, cost, budget cap. No network."""

import json

import pytest

from vtf.core.family import Context, get_family
from vtf.evaluate import evaluate, summarize_results
from vtf.models.budget import BudgetExceeded
from vtf.models.openai_model import OpenAIModel, image_tokens
from vtf.pipeline import generate_item, item_for


def cfg(tmp_path, cap=1.0):
    return {"cache_dir": str(tmp_path / "cache"), "budget": {"max_usd": cap},
            "models": {"pricing": {"fake-model": {"input": 1.0, "output": 5.0}},
                       "defaults": {"effort": "none", "detail": "auto", "max_output_tokens": 50}}}


def fake_response(text, tin=500, tout=10):
    return {"status": "completed", "usage": {"input_tokens": tin, "output_tokens": tout},
            "output": [{"type": "message", "content": [{"type": "output_text", "text": text}]}]}


@pytest.fixture
def tasks(tmp_path):
    fam = get_family("geometry", {})
    ctx = Context(tmp_path / "ds")
    return ctx, [t for i in range(4) for t in generate_item(fam, item_for("geometry", i, 1), ctx)]


def test_image_tokens():
    assert image_tokens(640, 480, "auto") == 360  # 20 x 15 patches x 1.2
    assert image_tokens(640, 480, "low") == 231   # resized to 512 x 384


def test_calls_cached_costed_and_scored(tmp_path, tasks, monkeypatch):
    ctx, ts = tasks
    calls = []

    def post(self, body):
        calls.append(body)
        assert body["input"][0]["content"][1]["image_url"].startswith("data:image/png;base64,")
        return fake_response("ANSWER: yes")

    monkeypatch.setattr(OpenAIModel, "_post", post)
    m = OpenAIModel("fake-model", cfg(tmp_path))
    m.api_key = "test"
    rows = evaluate(ctx.root, ts, m, [0], progress=False, workers=2)
    assert len(calls) == len(ts) and len(rows) == len(ts)
    assert abs(rows[0]["cost_usd"] - (500 * 1 + 10 * 5) / 1e6) < 1e-12
    spend = json.loads((tmp_path / "cache" / "spend.json").read_text())
    assert spend["calls"] == len(ts)

    rows2 = evaluate(ctx.root, ts, m, [0], progress=False, workers=2)
    assert len(calls) == len(ts), "second run must come from the cache"
    # cached answers keep their list price for reporting, but nothing new is spent
    assert all(r["cached"] for r in rows2)
    assert [r["cost_usd"] for r in rows2] == [r["cost_usd"] for r in rows]
    assert summarize_results(rows2)["spent_usd"] == 0
    assert json.loads((tmp_path / "cache" / "spend.json").read_text()) == spend
    assert [r["correct"] for r in rows] == [r["correct"] for r in rows2]


def test_budget_cap_stops_before_spending(tmp_path, tasks, monkeypatch):
    ctx, ts = tasks
    monkeypatch.setattr(OpenAIModel, "_post", lambda self, body: fake_response("ANSWER: no"))
    m = OpenAIModel("fake-model", cfg(tmp_path, cap=0.0005))  # room for about one call
    m.api_key = "test"
    with pytest.raises(BudgetExceeded):
        for t in ts:
            m.answer(t, "q", ctx.root / t.image, 0)
    assert m.budget.spent() <= 0.0005


def test_api_errors_are_not_scored(tmp_path, tasks, monkeypatch):
    import urllib.error

    ctx, ts = tasks

    def post(self, body):
        raise urllib.error.HTTPError("u", 401, "bad key", {}, None)

    monkeypatch.setattr(OpenAIModel, "_post", post)
    m = OpenAIModel("fake-model", cfg(tmp_path))
    m.api_key = "test"
    rows = evaluate(ctx.root, ts, m, [0], progress=False)
    assert rows == [] and m.budget.spent() == 0
