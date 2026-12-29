"""OpenAI-compatible chat completions adapter (OpenAI, OpenRouter, DeepSeek, vLLM, llama.cpp)."""

from __future__ import annotations

import json
import os
import time
from typing import Any

import httpx

from panel_labeler.adapters.base import (
    AdapterError,
    AnnotatorResult,
    BaseAdapter,
    extract_choice_logprobs,
    parse_label_json,
)


class OpenAICompatAdapter(BaseAdapter):
    def check_ready(self) -> tuple[bool, str]:
        if self.cfg.api_key_env and not os.environ.get(self.cfg.api_key_env):
            return False, f"missing env var {self.cfg.api_key_env}"
        return True, f"base_url={self.cfg.base_url}"

    async def label(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: dict[str, Any],
        *,
        is_arbiter: bool = False,
    ) -> AnnotatorResult:
        base = (self.cfg.base_url or "https://api.openai.com/v1").rstrip("/")
        url = base if base.endswith("/chat/completions") else f"{base}/chat/completions"

        headers = {"Content-Type": "application/json", **self.cfg.headers}
        if self.cfg.api_key_env:
            token = os.environ.get(self.cfg.api_key_env)
            if not token:
                raise AdapterError(f"Missing env var {self.cfg.api_key_env}", retryable=False)
            headers["Authorization"] = f"Bearer {token}"

        body: dict[str, Any] = {
            "model": self.cfg.model,
            "max_tokens": self.cfg.max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if not self.cfg.omit_temperature and self.cfg.temperature is not None:
            body["temperature"] = self.cfg.temperature
        if self.cfg.response_format == "json_schema":
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": f"{self.task.name}_{'arbiter' if is_arbiter else 'label'}",
                    "strict": True,
                    "schema": schema,
                },
            }
        elif self.cfg.response_format == "json_object":
            body["response_format"] = {"type": "json_object"}
            body["messages"][0]["content"] = (
                f"{system_prompt}\n\n"
                f"Respond ONLY with a valid JSON object matching this schema:\n{json.dumps(schema)}"
            )

        if self.cfg.logprobs and not is_arbiter:
            body["logprobs"] = True
            body["top_logprobs"] = self.cfg.top_logprobs

        if self.cfg.extra_body:
            body.update(self.cfg.extra_body)

        t0 = time.monotonic()
        try:
            async with httpx.AsyncClient(timeout=self.cfg.timeout_s) as client:
                resp = await client.post(url, json=body, headers=headers)
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            raise AdapterError(f"HTTP transport error: {exc}", retryable=True) from exc
        latency_ms = (time.monotonic() - t0) * 1000.0

        if resp.status_code == 429 or resp.status_code >= 500:
            raise AdapterError(
                f"HTTP {resp.status_code}: {resp.text[:250]}",
                retryable=True,
                status_code=resp.status_code,
            )
        if resp.status_code >= 400:
            raise AdapterError(
                f"HTTP {resp.status_code}: {resp.text[:250]}",
                retryable=False,
                status_code=resp.status_code,
            )

        data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            raise AdapterError(f"No choices in response: {str(data)[:250]}", retryable=True)
        first = choices[0]
        content = str((first.get("message") or {}).get("content") or "")
        lp_content = (first.get("logprobs") or {}).get("content")
        probs = (
            extract_choice_logprobs(lp_content, self.task.choices)
            if (self.cfg.logprobs and not is_arbiter and lp_content)
            else None
        )
        raw_usage = data.get("usage") or {}
        usage = {
            k: int(raw_usage[k])
            for k in ("prompt_tokens", "completion_tokens", "total_tokens")
            if isinstance(raw_usage.get(k), (int, float))
        }
        comp_details = raw_usage.get("completion_tokens_details")
        if isinstance(comp_details, dict) and isinstance(comp_details.get("reasoning_tokens"), (int, float)):
            usage["reasoning_tokens"] = int(comp_details["reasoning_tokens"])
        prompt_details = raw_usage.get("prompt_tokens_details")
        if isinstance(prompt_details, dict) and isinstance(prompt_details.get("cached_tokens"), (int, float)):
            usage["cached_tokens"] = int(prompt_details["cached_tokens"])
        return parse_label_json(
            content,
            self.task.choices,
            self.task.secondary_choices,
            probs=probs,
            usage=usage,
            latency_ms=latency_ms,
            raw_response=data,
        )
