"""Google Gemini native /v1beta/models/{model}:generateContent adapter."""

from __future__ import annotations

import os
import time
from typing import Any

import httpx

from panel_labeler.adapters.base import AdapterError, AnnotatorResult, BaseAdapter, parse_label_json


def to_gemini_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Convert portable JSON Schema to Gemini responseSchema subset."""
    out: dict[str, Any] = {}
    t = schema.get("type")
    if isinstance(t, list):
        non_null = [x for x in t if x != "null"]
        out["type"] = (non_null[0] if non_null else "string").upper()
        if "null" in t:
            out["nullable"] = True
    elif isinstance(t, str):
        out["type"] = t.upper()

    if "description" in schema:
        out["description"] = schema["description"]

    if "enum" in schema:
        enum_vals = [v for v in schema["enum"] if v is not None]
        if len(enum_vals) != len(schema["enum"]):
            out["nullable"] = True
        if enum_vals:
            out["enum"] = enum_vals

    if "properties" in schema and isinstance(schema["properties"], dict):
        out["properties"] = {k: to_gemini_schema(v) for k, v in schema["properties"].items()}
        if "required" in schema:
            out["required"] = list(schema["required"])
        out["propertyOrdering"] = list(schema["properties"].keys())

    if "items" in schema and isinstance(schema["items"], dict):
        out["items"] = to_gemini_schema(schema["items"])

    return out


class GeminiNativeAdapter(BaseAdapter):
    def check_ready(self) -> tuple[bool, str]:
        if self.cfg.api_key_env and not os.environ.get(self.cfg.api_key_env):
            return False, f"missing env var {self.cfg.api_key_env}"
        return True, f"model={self.cfg.model}"

    async def label(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: dict[str, Any],
        *,
        is_arbiter: bool = False,
    ) -> AnnotatorResult:
        base = (self.cfg.base_url or "https://generativelanguage.googleapis.com").rstrip("/")
        model_path = self.cfg.model if self.cfg.model.startswith("models/") else f"models/{self.cfg.model}"
        url = f"{base}/v1beta/{model_path}:generateContent"

        headers = {"Content-Type": "application/json", **self.cfg.headers}
        if self.cfg.api_key_env:
            token = os.environ.get(self.cfg.api_key_env)
            if not token:
                raise AdapterError(f"Missing env var {self.cfg.api_key_env}", retryable=False)
            headers["x-goog-api-key"] = token

        gen_cfg: dict[str, Any] = {
            "temperature": self.cfg.temperature,
            "maxOutputTokens": self.cfg.max_tokens,
            "responseMimeType": "application/json",
            "responseSchema": to_gemini_schema(schema),
        }
        body: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": gen_cfg,
        }
        if self.cfg.extra_body:
            gen_cfg.update(self.cfg.extra_body)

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
        candidates = data.get("candidates") or []
        if not candidates:
            raise AdapterError(f"No candidates in Gemini response: {str(data)[:250]}", retryable=True)
        parts = ((candidates[0].get("content") or {}).get("parts")) or []
        text = "".join(str(p.get("text", "")) for p in parts if isinstance(p, dict))

        um = data.get("usageMetadata") or {}
        usage: dict[str, int] = {}
        if isinstance(um.get("promptTokenCount"), (int, float)):
            usage["prompt_tokens"] = int(um["promptTokenCount"])
        if isinstance(um.get("candidatesTokenCount"), (int, float)):
            usage["completion_tokens"] = int(um["candidatesTokenCount"])
        if isinstance(um.get("totalTokenCount"), (int, float)):
            usage["total_tokens"] = int(um["totalTokenCount"])
        if isinstance(um.get("thoughtsTokenCount"), (int, float)):
            usage["reasoning_tokens"] = int(um["thoughtsTokenCount"])
        if isinstance(um.get("cachedContentTokenCount"), (int, float)):
            usage["cached_tokens"] = int(um["cachedContentTokenCount"])

        return parse_label_json(
            text,
            self.task.choices,
            self.task.secondary_choices,
            probs=None,
            usage=usage,
            latency_ms=latency_ms,
            raw_response=data,
        )
