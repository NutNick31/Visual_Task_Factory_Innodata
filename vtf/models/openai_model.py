"""OpenAI vision models via the Responses API (stdlib only, no SDK dependency).

Spec: openai:<model>[?effort=none|low|...&detail=low|high|original|auto]
  e.g. openai:gpt-6-luna   openai:gpt-6.1-terra?effort=low   openai:gpt-6-luna?detail=low

Every response is cached on disk (a repeated call is free), and every call is checked against
the budget ledger before it is sent.
"""

from __future__ import annotations

import base64
import json
import math
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import parse_qsl

from vtf.core.task import Task
from vtf.models.base import Model, Reply
from vtf.models.budget import Budget, BudgetExceeded
from vtf.models.cache import ResponseCache

API_URL = "https://api.openai.com/v1/responses"


def load_env(path: Path = Path(".env")) -> None:
    """Minimal .env loader: KEY=VALUE lines, existing environment variables win."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def image_tokens(width: int, height: int, detail: str, multiplier: float = 1.2) -> int:
    """Patch-based image tokens (32px patches) for current OpenAI vision models."""
    if detail == "low":
        s = min(1.0, 512 / max(width, height))
        width, height = int(width * s), int(height * s)
    patches = math.ceil(width / 32) * math.ceil(height / 32)
    if detail == "high" and patches > 2500:
        f = math.sqrt(32 * 32 * 2500 / (width * height))
        width, height = int(width * f), int(height * f)
        patches = math.ceil(width / 32) * math.ceil(height / 32)
    return math.ceil(patches * multiplier)


class OpenAIModel(Model):
    offline = False

    def __init__(self, spec: str, config: dict):
        model, _, query = spec.partition("?")
        opts = dict(parse_qsl(query))
        mcfg = config.get("models", {})
        defaults = mcfg.get("defaults", {})
        self.model = model
        self.effort = opts.get("effort", defaults.get("effort", "none"))
        self.detail = opts.get("detail", defaults.get("detail", "auto"))
        self.max_output_tokens = int(opts.get("max_tokens", defaults.get("max_output_tokens", 400)))
        price = mcfg.get("pricing", {}).get(model)
        if price is None:
            raise ValueError(f"no price for {model} in config.yaml models.pricing; add it before running")
        self.price_in, self.price_out = float(price["input"]), float(price["output"])
        suffix = "" if (self.effort == defaults.get("effort", "none") and self.detail == defaults.get("detail", "auto")) \
            else f"[effort={self.effort},detail={self.detail}]"
        if self.max_output_tokens != int(defaults.get("max_output_tokens", 400)):
            suffix = f"[effort={self.effort},detail={self.detail},max_tokens={self.max_output_tokens}]"
        self.name = f"openai:{model}{suffix}"
        self.cache = ResponseCache(Path(config.get("cache_dir", ".cache")) / "responses")
        self.budget = Budget(Path(config.get("cache_dir", ".cache")) / "spend.json",
                             float(config.get("budget", {}).get("max_usd", 1.0)))
        load_env()
        self.api_key = os.environ.get("OPENAI_API_KEY")

    # ---- cost
    def cost(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens * self.price_in + output_tokens * self.price_out) / 1e6

    def estimate(self, prompt: str, width: int = 640, height: int = 480) -> float:
        tokens_in = image_tokens(width, height, self.detail) + len(prompt) // 3 + 20
        # With reasoning on, output includes hidden reasoning tokens: assume the cap is used.
        expected_output = 40 if self.effort in ("none", "", None) else self.max_output_tokens
        return self.cost(tokens_in, expected_output)

    # ---- call
    def _payload(self, prompt: str, image_path: Path) -> dict:
        b64 = base64.b64encode(Path(image_path).read_bytes()).decode()
        body = {
            "model": self.model,
            "input": [{"role": "user", "content": [
                {"type": "input_text", "text": prompt},
                {"type": "input_image", "image_url": f"data:image/png;base64,{b64}", "detail": self.detail},
            ]}],
            "max_output_tokens": self.max_output_tokens,
        }
        if self.effort:
            body["reasoning"] = {"effort": self.effort}
        return body

    def _post(self, body: dict) -> dict:
        req = urllib.request.Request(API_URL, data=json.dumps(body).encode(), method="POST", headers={
            "Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=90) as r:
            return json.load(r)

    @staticmethod
    def _text(resp: dict) -> str:
        parts = []
        for item in resp.get("output", []):
            if item.get("type") == "message":
                for c in item.get("content", []):
                    if c.get("type") in ("output_text", "text"):
                        parts.append(c.get("text", ""))
        return "\n".join(parts) or resp.get("output_text", "")

    def answer(self, task: Task, prompt: str, image_path: Path, variant: int) -> Reply:
        key_parts = {"model": self.model, "effort": self.effort, "detail": self.detail,
                     "max_out": self.max_output_tokens, "prompt": prompt, "image": task.image_sha256}
        hit = self.cache.get(key_parts)
        if hit is not None:
            u = hit.get("usage") or {}
            list_cost = self.cost(u.get("input_tokens", 0), u.get("output_tokens", 0))
            return Reply(hit["text"], list_cost, True, 0.0, hit.get("error"))
        if not self.api_key:
            return Reply("", error="OPENAI_API_KEY not set (add it to .env)")
        worst_case = self.cost(image_tokens(640, 480, self.detail) + len(prompt), self.max_output_tokens)
        self.budget.reserve(worst_case)  # raises BudgetExceeded before spending anything
        body = self._payload(prompt, image_path)
        start = time.time()
        resp, err = None, None
        for attempt in range(4):
            try:
                resp = self._post(body)
                break
            except urllib.error.HTTPError as e:
                detail = e.read()[:300].decode(errors="replace")
                err = f"HTTP {e.code}: {detail}"
                if e.code in (429, 500, 502, 503, 504) and attempt < 3:
                    time.sleep(2 ** attempt * 2)
                    continue
                break
            except (urllib.error.URLError, TimeoutError) as e:
                err = f"network: {e}"
                if attempt < 3:
                    time.sleep(2 ** attempt * 2)
                    continue
        latency = time.time() - start
        if resp is None:
            self.budget.release(worst_case, 0.0)
            return Reply("", 0.0, False, latency, err)
        usage = resp.get("usage", {})
        cost = self.cost(usage.get("input_tokens", 0), usage.get("output_tokens", 0))
        self.budget.release(worst_case, cost, self.name)
        text = self._text(resp)
        self.cache.put(key_parts, {"text": text, "usage": usage, "status": resp.get("status"),
                                   "cost_usd": cost, "model": self.model})
        return Reply(text, cost, False, latency, None)


__all__ = ["OpenAIModel", "BudgetExceeded", "image_tokens", "load_env"]
