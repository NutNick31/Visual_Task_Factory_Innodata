"""OpenAI vision models via the Responses API.

Spec: openai:<model>[?effort=none|low|...&detail=low|high|auto&max_tokens=N]
  e.g. openai:gpt-6-luna   openai:gpt-6.1-terra?effort=low   openai:gpt-6-luna?detail=low
Key: OPENAI_API_KEY (or --api-key).
"""

from __future__ import annotations

from vtf.core.task import Task
from vtf.models.budget import BudgetExceeded
from vtf.models.remote import RemoteModel, data_uri, load_env, openai_image_tokens

API_URL = "https://api.openai.com/v1/responses"
image_tokens = openai_image_tokens  # kept for older imports


class OpenAIModel(RemoteModel):
    provider = "openai"
    key_env = "OPENAI_API_KEY"
    base_url = "https://api.openai.com/v1"

    def __init__(self, spec: str, config: dict):
        super().__init__(spec, config)
        if not self.price_known:
            raise ValueError(f"no price for {self.model}: add it to models.pricing in your config, "
                             "or pass ?price_in=..&price_out=.. (USD per 1M tokens)")
        self.image_tokens_estimate = openai_image_tokens(640, 480, self.detail)

    def url(self) -> str:
        return f"{self.base_url}/responses"

    def headers(self) -> dict:
        return {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}

    def payload(self, prompt: str, image_b64: str) -> dict:
        body = {
            "model": self.model,
            "input": [{"role": "user", "content": [
                {"type": "input_text", "text": prompt},
                {"type": "input_image", "image_url": data_uri(image_b64), "detail": self.detail},
            ]}],
            "max_output_tokens": self.max_output_tokens,
        }
        if self.effort:
            body["reasoning"] = {"effort": self.effort}
        return body

    def parse(self, resp: dict):
        parts = []
        for item in resp.get("output", []):
            if item.get("type") == "message":
                for c in item.get("content", []):
                    if c.get("type") in ("output_text", "text"):
                        parts.append(c.get("text", ""))
        u = resp.get("usage", {})
        return ("\n".join(parts) or resp.get("output_text", ""), u.get("input_tokens", 0),
                u.get("output_tokens", 0), resp.get("status"))

    def cache_key(self, prompt: str, task: Task) -> dict:
        # unchanged from the first version, so earlier cached answers stay valid
        return {"model": self.model, "effort": self.effort, "detail": self.detail,
                "max_out": self.max_output_tokens, "prompt": prompt, "image": task.image_sha256}

    def worst_case(self, prompt: str) -> float:
        return self.cost(openai_image_tokens(640, 480, self.detail) + len(prompt), self.max_output_tokens)


__all__ = ["OpenAIModel", "BudgetExceeded", "image_tokens", "load_env", "API_URL"]
