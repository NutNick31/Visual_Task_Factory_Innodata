"""Provider adapters against a local fake server (real HTTP, no internet), plus the test_model API."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from vtf.core.family import Context, get_family
from vtf.evaluate import evaluate
from vtf.models.base import make_model
from vtf.models.budget import BudgetExceeded
from vtf.pipeline import generate_item, item_for, load_config

REPLIES = {
    "/v1/chat/completions": {"choices": [{"message": {"content": "ANSWER: 3"}, "finish_reason": "stop"}],
                             "usage": {"prompt_tokens": 900, "completion_tokens": 7}},
    "/v1/messages": {"content": [{"type": "thinking", "thinking": "..."}, {"type": "text", "text": "ANSWER: 3"}],
                     "usage": {"input_tokens": 450, "output_tokens": 9}, "stop_reason": "end_turn"},
    "/v1beta/models/fake-gemini:generateContent": {
        "candidates": [{"content": {"parts": [{"text": "hm", "thought": True}, {"text": "ANSWER: 3"}]},
                        "finishReason": "STOP"}],
        "usageMetadata": {"promptTokenCount": 300, "candidatesTokenCount": 5, "thoughtsTokenCount": 20}},
}


class Handler(BaseHTTPRequestHandler):
    seen = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Handler.seen.append((self.path, {k.lower(): v for k, v in self.headers.items()}, body))
        out = json.dumps(REPLIES.get(self.path, {"error": "not found"})).encode()
        self.send_response(200 if self.path in REPLIES else 404)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *a):
        pass


@pytest.fixture(scope="module")
def server():
    srv = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


@pytest.fixture
def tasks(tmp_path):
    fam = get_family("counting", {})
    ctx = Context(tmp_path / "ds")
    return ctx, [t for i in range(3) for t in generate_item(fam, item_for("counting", i, 7), ctx)]


def cfg(tmp_path, **budget):
    return {"cache_dir": str(tmp_path / "cache"), "budget": {"max_usd": 1.0, **budget},
            "models": {"defaults": {"effort": "none", "detail": "auto", "max_output_tokens": 50}}}


def run(spec, tmp_path, tasks, key="sk-test"):
    ctx, ts = tasks
    Handler.seen.clear()
    m = make_model(spec, {**cfg(tmp_path), "api_key": key})
    rows = evaluate(ctx.root, ts, m, [0], progress=False, workers=2)
    return m, rows, list(Handler.seen)


def test_openai_compatible_chat(server, tmp_path, tasks):
    m, rows, seen = run(f"compat:qwen-vl?base_url={server}/v1&price_in=1&price_out=5", tmp_path, tasks)
    path, headers, body = seen[0]
    assert path == "/v1/chat/completions" and headers["authorization"] == "Bearer sk-test"
    parts = body["messages"][0]["content"]
    assert parts[0]["type"] == "text" and parts[1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert len(rows) == len(tasks[1]) and all(r["extracted"] == "3" for r in rows)
    assert abs(rows[0]["cost_usd"] - (900 * 1 + 7 * 5) / 1e6) < 1e-12
    assert m.name == "compat:qwen-vl"


def test_anthropic_messages_with_thinking(server, tmp_path, tasks):
    m, rows, seen = run(f"anthropic:fake-claude?base_url={server}/v1&effort=low&price_in=3&price_out=15",
                        tmp_path, tasks)
    path, headers, body = seen[0]
    assert path == "/v1/messages" and headers["x-api-key"] == "sk-test" and "anthropic-version" in headers
    img, text = body["messages"][0]["content"]
    assert img["source"]["type"] == "base64" and img["source"]["media_type"] == "image/png"
    assert body["thinking"]["budget_tokens"] == 1024 and body["max_tokens"] > 1024
    assert all(r["extracted"] == "3" for r in rows)  # thinking block ignored, text block used
    assert m.name == "anthropic:fake-claude[effort=low,detail=auto]"


def test_gemini_generate_content(server, tmp_path, tasks):
    m, rows, seen = run(f"gemini:fake-gemini?base_url={server}/v1beta&price_in=1&price_out=1", tmp_path, tasks)
    path, headers, body = seen[0]
    assert path.endswith("fake-gemini:generateContent") and headers["x-goog-api-key"] == "sk-test"
    assert body["contents"][0]["parts"][0]["inline_data"]["mime_type"] == "image/png"
    assert all(r["extracted"] == "3" for r in rows)  # thought part ignored
    assert abs(rows[0]["cost_usd"] - (300 + 25) / 1e6) < 1e-12  # thinking tokens are billed as output


def test_presets_resolve_url_and_key_variable(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENROUTER_API_KEY", "from-env")
    m = make_model("openrouter:qwen/qwen-vl", cfg(tmp_path))
    assert m.url() == "https://openrouter.ai/api/v1/chat/completions" and m.api_key == "from-env"
    local = make_model("ollama:llava", cfg(tmp_path))
    assert local.url() == "http://localhost:11434/v1/chat/completions"
    assert not local.needs_key and local.price_known and local.cost(1000, 1000) == 0


def test_missing_key_is_reported_not_scored(tmp_path, tasks, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    ctx, ts = tasks
    m = make_model("anthropic:fake?price_in=1&price_out=1", cfg(tmp_path))
    m.api_key = None
    assert evaluate(ctx.root, ts, m, [0], progress=False) == []


def test_unknown_price_is_capped_by_calls(server, tmp_path, tasks):
    ctx, ts = tasks
    m = make_model(f"compat:mystery?base_url={server}/v1&key_env=NOPE", {**cfg(tmp_path, max_calls=2), "api_key": "k"})
    assert not m.price_known
    rows = evaluate(ctx.root, ts, m, [0], progress=False, workers=1)
    assert len(rows) == 2  # stopped at the cap, nothing beyond it was sent


def test_unknown_provider_lists_choices():
    with pytest.raises(ValueError, match="anthropic"):
        make_model("nosuch:model")


def test_test_model_with_a_python_function(tmp_path):
    from vtf import test_model

    config = load_config()
    config["suites"] = {"tiny": {"families": ["counting"], "images": 6, "difficulties": ["easy", "medium", "hard"]}}
    config["cache_dir"] = str(tmp_path / "cache")

    def always_seven(image_path, prompt):
        assert image_path.exists() and "ANSWER" in prompt
        return "There are seven. ANSWER: 7"

    res = test_model(always_seven, suite="tiny", config=config, out_dir=tmp_path / "out", log=lambda *a: None)
    assert res.n == 6 and 0 <= res.accuracy < 1 and res.model == "python:always_seven"
    assert res.report_path.exists() and "always_seven" in res.report_path.read_text()
    assert (tmp_path / "out" / "tiny" / "results" / "oracle.jsonl").exists()


def test_budget_still_enforced_for_new_providers(server, tmp_path, tasks):
    ctx, ts = tasks
    m = make_model(f"compat:x?base_url={server}/v1&price_in=1000&price_out=1000", {**cfg(tmp_path), "api_key": "k"})
    m.budget.max_usd = 0.0001
    with pytest.raises(BudgetExceeded):
        m.answer(ts[0], "q", ctx.root / ts[0].image, 0)
