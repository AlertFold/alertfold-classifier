"""Calibrated choice-probability adapter (Perplexity Decider v1.3 / systemone style)."""

from __future__ import annotations

import os
import time
from typing import Any

import httpx

from panel_labeler.adapters.base import (
    AdapterError,
    AnnotatorResult,
    BaseAdapter,
    normalize_probs,
)


def _extract_probs(data: dict[str, Any], choice_key: str, choices: list[str]) -> dict[str, float]:
    """Extract calibrated probability map from systemone / Decider v1.3 response shapes."""
    raw_probs: Any = None
    answers = data.get("answers")
    if isinstance(answers, dict):
        slot = answers.get(choice_key) or next(iter(answers.values()), None)
        if isinstance(slot, dict):
            raw_probs = slot.get("probabilities") or slot.get("probs") or slot.get("scores")
    if raw_probs is None:
        raw_probs = data.get("probabilities") or data.get("probs") or data.get("scores")
    if not isinstance(raw_probs, dict):
        raise AdapterError(f"Decider response missing probabilities map: {str(data)[:250]}", retryable=True)

    norm = normalize_probs({str(k): float(v) for k, v in raw_probs.items()}, choices)
    if not norm:
        raise AdapterError(f"Decider probabilities did not match task choices: {list(raw_probs)[:10]}", retryable=True)
    return norm


class DeciderAdapter(BaseAdapter):
    def check_ready(self) -> tuple[bool, str]:
        if not self.cfg.base_url:
            return False, "decider adapter requires base_url"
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
        if not self.cfg.base_url:
            raise AdapterError("decider adapter requires base_url", retryable=False)
        base = self.cfg.base_url.rstrip("/")
        path = (self.cfg.endpoint_path or "/v1/systemone").lstrip("/")
        url = f"{base}/{path}"

        headers = {"Content-Type": "application/json", **self.cfg.headers}
        if self.cfg.api_key_env:
            token = os.environ.get(self.cfg.api_key_env)
            if not token:
                raise AdapterError(f"Missing env var {self.cfg.api_key_env}", retryable=False)
            headers["Authorization"] = f"Bearer {token}"

        criteria = {
            c: self.task.choice_descriptions.get(c, c)
            for c in self.task.choices
        }
        body: dict[str, Any] = {
            "model": self.cfg.model,
            "state": user_prompt,
            "questions": {
                self.cfg.choice_key: {
                    "type": "choice",
                    "criteria": criteria,
                    "instructions": system_prompt,
                }
            },
        }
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
        probs = _extract_probs(data, self.cfg.choice_key, self.task.choices)
        ranked = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
        top_label, top_p = ranked[0]
        conf = "high" if top_p >= 0.80 else "medium" if top_p >= 0.60 else "low"

        raw_usage = data.get("usage") or {}
        usage = {
            k: int(raw_usage[k])
            for k in ("prompt_tokens", "completion_tokens", "total_tokens")
            if isinstance(raw_usage.get(k), (int, float))
        }
        return AnnotatorResult(
            label=top_label,
            secondary=None,
            confidence=conf,
            probs=probs,
            rationale=f"decider probs (top={top_label}:{top_p:.3f})",
            usage=usage,
            latency_ms=round(latency_ms, 2),
            raw_response=data,
        )
