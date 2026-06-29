"""Anthropic synthesis adapter (keyed).

Thin wrapper over the Messages API (via httpx — no SDK). Used to turn fetched
sources into structured claims. The prompt forbids invention and requires every
``quote`` to be copied verbatim from a provided source; the guard then drops any
quote that is not actually a substring, so a hallucinated quote cannot survive.
"""

from __future__ import annotations

import json
import re

from .base import new_client

ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_VERSION = "2023-06-01"


class AnthropicSynthesizer:
    name = "anthropic"
    role = "synthesis"

    def __init__(self, api_key: str | None, model: str = "claude-opus-4-8",
                 timeout: float = 120.0, user_agent: str = "frontier-recon/0.1"):
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.user_agent = user_agent

    def available(self) -> bool:
        return bool(self.api_key)

    def complete_json(self, system: str, user: str, max_tokens: int = 4096,
                      temperature: float | None = None) -> tuple[dict, int]:
        """Return (parsed_json, tokens_used). Raises on hard failure; the caller
        falls back to the extractive synthesiser.

        ``temperature`` is omitted unless explicitly set — newer models (e.g.
        claude-opus-4-8) deprecate the parameter and 400 if it is sent."""
        if not self.api_key:
            raise RuntimeError("anthropic key absent")
        payload = {
            "model": self.model,
            "max_tokens": max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": user}],
        }
        if temperature is not None:
            payload["temperature"] = temperature
        with new_client(self.timeout, self.user_agent) as client:
            resp = client.post(
                ANTHROPIC_URL,
                headers={
                    "x-api-key": self.api_key,
                    "anthropic-version": ANTHROPIC_VERSION,
                    "content-type": "application/json",
                },
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()
        text = "".join(
            block.get("text", "") for block in data.get("content", [])
            if block.get("type") == "text"
        )
        usage = data.get("usage", {})
        tokens = int(usage.get("input_tokens", 0)) + int(usage.get("output_tokens", 0))
        return _extract_json(text), tokens


_JSON_FENCE = re.compile(r"```(?:json)?\s*(\{.*\})\s*```", re.S)


def _extract_json(text: str) -> dict:
    text = text.strip()
    m = _JSON_FENCE.search(text)
    if m:
        text = m.group(1)
    # Trim to the outermost JSON object if there's surrounding prose.
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        text = text[start : end + 1]
    return json.loads(text)
