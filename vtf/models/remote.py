"""Shared machinery for models behind an HTTP API (stdlib only, no provider SDKs).

A provider adapter only says how to build a request and read a response. Everything else lives
here and works the same for every provider:

  * response cache   a repeated question (same model, settings, prompt and image) is free
  * budget           worst-case cost is reserved before each call; the run stops at the cap
  * call cap         for models without a known price, a cap on the number of paid calls
  * retries          on rate limits, server errors and network errors, with backoff
  * API keys         --api-key / api_key=..., else the provider's environment variable or .env;
                     keys are never written to disk or into results

Spec options, after "?" in the model spec (all optional):
  effort=none|low|medium|high   reasoning effort (none = answer directly)
  detail=auto|low|high          image detail, where the API supports it
  max_tokens=N                  output-token limit (raise it for reasoning, e.g. 2000)
  price_in=X&price_out=Y        USD per 1M tokens, for cost estimates and a USD cap
  base_url=URL                  API endpoint (OpenAI-compatible servers)
  key_env=NAME                  environment variable that holds the key
"""

from __future__ import annotations

import base64
import json
import math
import os
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import parse_qsl

from vtf.core.task import Task
from vtf.models.base import Model, Reply
from vtf.models.budget import Budget, BudgetExceeded
from vtf.models.cache import ResponseCache


def load_env(path: Path = Path(".env")) -> None:
    """Minimal .env loader: KEY=VALUE lines; variables already set in the environment win."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


class CallCapExceeded(BudgetExceeded):
    pass


class RemoteModel(Model):
    offline = False
    provider = "remote"
    key_env: str | None = None      # environment variable holding the API key (None = no key needed)
    base_url: str = ""
    needs_key = True
    image_tokens_estimate = 400     # rough input tokens per 640x480 image, for estimates only
    _calls_lock = threading.Lock()

    def __init__(self, spec: str, config: dict):
        model, _, query = spec.partition("?")
        self.opts = dict(parse_qsl(query))
        mcfg = config.get("models", {})
        defaults = mcfg.get("defaults", {})
        self.model = model
        self.effort = self.opts.get("effort", defaults.get("effort", "none"))
        self.detail = self.opts.get("detail", defaults.get("detail", "auto"))
        default_max = int(defaults.get("max_output_tokens", 400))
        self.max_output_tokens = int(self.opts.get("max_tokens", default_max))
        self.base_url = self.opts.get("base_url", self.base_url).rstrip("/")
        self.key_env = self.opts.get("key_env", self.key_env)

        price = (mcfg.get("pricing") or {}).get(f"{self.provider}:{model}") or (mcfg.get("pricing") or {}).get(model)
        if "price_in" in self.opts or "price_out" in self.opts:
            price = {"input": self.opts.get("price_in", 0), "output": self.opts.get("price_out", 0)}
        if price is None and not self.needs_key:
            price = {"input": 0, "output": 0}  # local server: free
        self.price_known = price is not None
        self.price_in, self.price_out = (float(price["input"]), float(price["output"])) if price else (0.0, 0.0)

        parts = [] if (self.effort == defaults.get("effort", "none") and self.detail == defaults.get("detail", "auto")) \
            else [f"effort={self.effort}", f"detail={self.detail}"]
        if self.max_output_tokens != default_max:
            parts = [f"effort={self.effort}", f"detail={self.detail}", f"max_tokens={self.max_output_tokens}"]
        self.name = f"{self.provider}:{model}" + (f"[{','.join(parts)}]" if parts else "")

        cache_dir = Path(config.get("cache_dir", ".cache"))
        budget_cfg = config.get("budget", {})
        self.cache = ResponseCache(cache_dir / "responses")
        self.budget = Budget(cache_dir / "spend.json", float(budget_cfg.get("max_usd", 1.0)))
        self.max_calls = int(budget_cfg.get("max_calls", 1000))
        self.calls_made = 0
        load_env()
        self.api_key = config.get("api_key") or (os.environ.get(self.key_env) if self.key_env else None)

    # ---- provider hooks -------------------------------------------------------------------------
    def url(self) -> str:
        raise NotImplementedError

    def headers(self) -> dict:
        return {"Content-Type": "application/json"}

    def payload(self, prompt: str, image_b64: str) -> dict:
        raise NotImplementedError

    def parse(self, resp: dict) -> tuple[str, int, int, str | None]:
        """-> (text, input tokens, output tokens, status)."""
        raise NotImplementedError

    def cache_key(self, prompt: str, task: Task) -> dict:
        return {"provider": self.provider, "base_url": self.base_url, "model": self.model,
                "effort": self.effort, "detail": self.detail, "max_out": self.max_output_tokens,
                "prompt": prompt, "image": task.image_sha256}

    # ---- cost -----------------------------------------------------------------------------------
    def cost(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens * self.price_in + output_tokens * self.price_out) / 1e6

    def estimate(self, prompt: str, width: int = 640, height: int = 480) -> float:
        tokens_in = self.image_tokens_estimate + len(prompt) // 3 + 20
        expected_output = 40 if self.effort in ("none", "", None) else self.max_output_tokens
        return self.cost(tokens_in, expected_output)

    def worst_case(self, prompt: str) -> float:
        return self.cost(2 * self.image_tokens_estimate + len(prompt), self.max_output_tokens)

    # ---- call -----------------------------------------------------------------------------------
    def _post(self, body: dict) -> dict:
        req = urllib.request.Request(self.url(), data=json.dumps(body).encode(), method="POST", headers=self.headers())
        with urllib.request.urlopen(req, timeout=120) as r:
            return json.load(r)

    def _missing_key(self) -> str:
        return (f"no API key for {self.provider}: pass --api-key, or set {self.key_env} "
                f"(in the environment or a .env file)")

    def answer(self, task: Task, prompt: str, image_path: Path, variant: int) -> Reply:
        key_parts = self.cache_key(prompt, task)
        hit = self.cache.get(key_parts)
        if hit is not None:
            u = hit.get("usage") or {}
            tin = u.get("input_tokens", u.get("prompt_tokens", 0))
            tout = u.get("output_tokens", u.get("completion_tokens", 0))
            return Reply(hit["text"], self.cost(tin, tout), True, 0.0, hit.get("error"))
        if self.needs_key and not self.api_key:
            return Reply("", error=self._missing_key())
        with self._calls_lock:
            if not self.price_known and self.calls_made >= self.max_calls:
                raise CallCapExceeded(f"call cap of {self.max_calls} reached for {self.name} (price unknown); "
                                      "raise budget.max_calls or pass --max-calls")
            self.calls_made += 1
        worst = self.worst_case(prompt)
        self.budget.reserve(worst)  # raises BudgetExceeded before anything is spent
        body = self.payload(prompt, base64.b64encode(Path(image_path).read_bytes()).decode())
        start = time.time()
        resp, err = None, None
        for attempt in range(4):
            try:
                resp = self._post(body)
                break
            except urllib.error.HTTPError as e:
                detail = e.read()[:300].decode(errors="replace")
                err = f"HTTP {e.code}: {detail}"
                if e.code in (408, 409, 429, 500, 502, 503, 504, 529) and attempt < 3:
                    time.sleep(2 ** attempt * 2)
                    continue
                break
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                err = f"network: {e}"
                if attempt < 3:
                    time.sleep(2 ** attempt * 2)
                    continue
        latency = time.time() - start
        if resp is None:
            self.budget.release(worst, 0.0)
            return Reply("", 0.0, False, latency, err)
        text, tin, tout, status = self.parse(resp)
        cost = self.cost(tin, tout)
        self.budget.release(worst, cost, self.name)
        self.cache.put(key_parts, {"text": text, "usage": {"input_tokens": tin, "output_tokens": tout},
                                   "status": status, "cost_usd": cost, "model": self.model})
        return Reply(text, cost, False, latency, None)


def data_uri(image_b64: str) -> str:
    return f"data:image/png;base64,{image_b64}"


def openai_image_tokens(width: int, height: int, detail: str, multiplier: float = 1.2) -> int:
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
