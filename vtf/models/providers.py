"""Adapters for vision models from any provider.

  compat:<model>?base_url=URL     any OpenAI-compatible chat-completions server
  openrouter:<model>              hundreds of models (Claude, Gemini, Llama, Qwen, ...) through one key
  groq: together: fireworks: mistral: xai:   hosted OpenAI-compatible APIs
  ollama:<model>  lmstudio:<model>  vllm:<model>   local servers (no key, free)
  anthropic:<model>               Claude via the Anthropic Messages API
  gemini:<model>                  Gemini via the Google Generative Language API
  litellm:<model>                 anything LiteLLM supports (pip install litellm)
  a Python function               vtf.test_model(lambda image_path, prompt: "...")

The request formats follow each provider's public API reference. Only the OpenAI adapters have been
run against the live service in this project; the others are tested against recorded-format fakes.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable

from vtf.core.task import Task
from vtf.models.base import Model, Reply
from vtf.models.remote import RemoteModel, data_uri

# ------------------------------------------------------------------------------- OpenAI-compatible


class ChatCompletionsModel(RemoteModel):
    """POST {base_url}/chat/completions with an image_url content part (the de-facto standard)."""

    provider = "compat"
    key_env = "VTF_API_KEY"
    image_tokens_estimate = 800

    def __init__(self, spec: str, config: dict):
        super().__init__(spec, config)
        if not self.base_url:
            raise ValueError("compat:<model> needs ?base_url=https://host/v1 (the server's OpenAI-compatible root)")
        if self.provider == "compat" and "key_env" not in self.opts and not self.api_key:
            self.needs_key = False  # many self-hosted servers need no key

    def url(self) -> str:
        return f"{self.base_url}/chat/completions"

    def headers(self) -> dict:
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h

    def payload(self, prompt: str, image_b64: str) -> dict:
        image = {"url": data_uri(image_b64)}
        if self.detail in ("low", "high"):
            image["detail"] = self.detail
        body = {"model": self.model, "max_tokens": self.max_output_tokens,
                "messages": [{"role": "user", "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": image}]}]}
        if self.effort not in ("none", "", None):
            body["reasoning_effort"] = self.effort
        return body

    def parse(self, resp: dict):
        choice = (resp.get("choices") or [{}])[0]
        content = (choice.get("message") or {}).get("content") or ""
        if isinstance(content, list):  # some servers return content parts
            content = "\n".join(p.get("text", "") for p in content if isinstance(p, dict))
        u = resp.get("usage") or {}
        return content, u.get("prompt_tokens", 0), u.get("completion_tokens", 0), choice.get("finish_reason")


def _preset(name: str, url: str, env: str | None, doc: str):
    attrs = {"provider": name, "base_url": url, "key_env": env, "needs_key": env is not None, "__doc__": doc}
    return type(f"{name.title()}Model", (ChatCompletionsModel,), attrs)


PRESETS = {
    "openrouter": _preset("openrouter", "https://openrouter.ai/api/v1", "OPENROUTER_API_KEY",
                          "OpenRouter: one key for models from OpenAI, Anthropic, Google, Meta, Qwen, Mistral, ..."),
    "groq": _preset("groq", "https://api.groq.com/openai/v1", "GROQ_API_KEY", "Groq"),
    "together": _preset("together", "https://api.together.xyz/v1", "TOGETHER_API_KEY", "Together AI"),
    "fireworks": _preset("fireworks", "https://api.fireworks.ai/inference/v1", "FIREWORKS_API_KEY", "Fireworks AI"),
    "mistral": _preset("mistral", "https://api.mistral.ai/v1", "MISTRAL_API_KEY", "Mistral"),
    "xai": _preset("xai", "https://api.x.ai/v1", "XAI_API_KEY", "xAI"),
    "ollama": _preset("ollama", "http://localhost:11434/v1", None, "Ollama on this machine (free)"),
    "lmstudio": _preset("lmstudio", "http://localhost:1234/v1", None, "LM Studio on this machine (free)"),
    "vllm": _preset("vllm", "http://localhost:8000/v1", None, "vLLM server (free)"),
}

# ------------------------------------------------------------------------------------- Anthropic

THINKING_BUDGET = {"minimal": 1024, "low": 1024, "medium": 4096, "high": 16000}


class AnthropicModel(RemoteModel):
    """Claude through the Messages API: POST /v1/messages, image as a base64 content block."""

    provider = "anthropic"
    key_env = "ANTHROPIC_API_KEY"
    base_url = "https://api.anthropic.com/v1"
    image_tokens_estimate = 420  # about width*height/750 for a 640x480 image

    def url(self) -> str:
        return f"{self.base_url}/messages"

    def headers(self) -> dict:
        return {"x-api-key": self.api_key or "", "anthropic-version": "2023-06-01",
                "content-type": "application/json"}

    def payload(self, prompt: str, image_b64: str) -> dict:
        body = {"model": self.model, "max_tokens": self.max_output_tokens,
                "messages": [{"role": "user", "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": image_b64}},
                    {"type": "text", "text": prompt}]}]}
        if self.effort not in ("none", "", None):
            budget = THINKING_BUDGET.get(self.effort, 1024)
            body["thinking"] = {"type": "enabled", "budget_tokens": budget}
            body["max_tokens"] = budget + self.max_output_tokens  # thinking counts toward max_tokens
        return body

    def worst_case(self, prompt: str) -> float:
        extra = THINKING_BUDGET.get(self.effort, 1024) if self.effort not in ("none", "", None) else 0
        return self.cost(2 * self.image_tokens_estimate + len(prompt), self.max_output_tokens + extra)

    def parse(self, resp: dict):
        text = "\n".join(b.get("text", "") for b in resp.get("content", []) if b.get("type") == "text")
        u = resp.get("usage") or {}
        return text, u.get("input_tokens", 0), u.get("output_tokens", 0), resp.get("stop_reason")


# ---------------------------------------------------------------------------------------- Gemini


class GeminiModel(RemoteModel):
    """Gemini through generateContent, image as inline_data."""

    provider = "gemini"
    key_env = "GEMINI_API_KEY"
    base_url = "https://generativelanguage.googleapis.com/v1beta"
    image_tokens_estimate = 260

    def __init__(self, spec: str, config: dict):
        super().__init__(spec, config)
        if not self.api_key and "key_env" not in self.opts:
            import os

            self.api_key = config.get("api_key") or os.environ.get("GOOGLE_API_KEY")

    def url(self) -> str:
        return f"{self.base_url}/models/{self.model}:generateContent"

    def headers(self) -> dict:
        return {"x-goog-api-key": self.api_key or "", "Content-Type": "application/json"}

    def payload(self, prompt: str, image_b64: str) -> dict:
        gen = {"maxOutputTokens": self.max_output_tokens}
        if self.effort not in ("none", "", None):
            gen["thinkingConfig"] = {"thinkingBudget": THINKING_BUDGET.get(self.effort, 1024)}
        return {"contents": [{"role": "user", "parts": [
                    {"inline_data": {"mime_type": "image/png", "data": image_b64}},
                    {"text": prompt}]}],
                "generationConfig": gen}

    def parse(self, resp: dict):
        cand = (resp.get("candidates") or [{}])[0]
        parts = (cand.get("content") or {}).get("parts") or []
        text = "\n".join(p.get("text", "") for p in parts if not p.get("thought"))
        u = resp.get("usageMetadata") or {}
        out = u.get("candidatesTokenCount", 0) + u.get("thoughtsTokenCount", 0)
        return text, u.get("promptTokenCount", 0), out, cand.get("finishReason")


# --------------------------------------------------------------------------------------- LiteLLM


class LiteLLMModel(RemoteModel):
    """Any provider LiteLLM supports (optional dependency: pip install 'visual-task-factory[litellm]')."""

    provider = "litellm"
    key_env = None
    needs_key = False  # LiteLLM reads each provider's own environment variable

    def __init__(self, spec: str, config: dict):
        super().__init__(spec, config)
        try:
            import litellm  # noqa: F401
        except ImportError as e:
            raise ValueError("litellm:<model> needs LiteLLM: pip install litellm") from e

    def _post(self, body: dict) -> dict:
        import litellm

        kwargs = dict(body)
        if self.api_key:
            kwargs["api_key"] = self.api_key
        if self.base_url:
            kwargs["api_base"] = self.base_url
        r = litellm.completion(**kwargs)
        return r.model_dump() if hasattr(r, "model_dump") else dict(r)

    payload = ChatCompletionsModel.payload
    parse = ChatCompletionsModel.parse

    def url(self) -> str:
        return "litellm"


# ------------------------------------------------------------------------------- Python function


class CallableModel(Model):
    """Wrap any function fn(image_path: Path, prompt: str) -> str as a model (in-house or custom models)."""

    offline = True  # nothing to budget: the caller owns the cost

    def __init__(self, fn: Callable[[Path, str], str], name: str | None = None):
        self.fn = fn
        self.name = name or f"python:{getattr(fn, '__name__', 'model')}"

    def answer(self, task: Task, prompt: str, image_path: Path, variant: int) -> Reply:
        start = time.time()
        try:
            return Reply(str(self.fn(Path(image_path), prompt)), 0.0, False, time.time() - start)
        except Exception as e:  # a failing call is reported, not scored
            return Reply("", 0.0, False, time.time() - start, f"{type(e).__name__}: {e}")


PROVIDERS = {
    "compat": ChatCompletionsModel,
    "anthropic": AnthropicModel,
    "gemini": GeminiModel,
    "litellm": LiteLLMModel,
    **PRESETS,
}
