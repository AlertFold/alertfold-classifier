"""Unified adapter contract and shared parsing helpers."""

from __future__ import annotations

import json
import math
import re
from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel, Field

from panel_labeler.config import AnnotatorConfig, TaskConfig

_FENCE_START_RE = re.compile(r"^```(?:json)?\s*", re.IGNORECASE)
_FENCE = "```"


class AnnotatorResult(BaseModel):
    label: str
    secondary: str | None = None
    confidence: str | None = None
    probs: dict[str, float] | None = None
    rationale: str = ""
    usage: dict[str, int] = Field(default_factory=dict)
    latency_ms: float = 0.0
    raw_response: Any = None
    winning_annotator: str | None = None
    drop_item: bool = False


class AdapterError(RuntimeError):
    """Raised on adapter failure; `retryable` guides engine backoff."""

    def __init__(self, message: str, *, retryable: bool = False, status_code: int | None = None) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.status_code = status_code


def strip_fenced_json(text: str) -> str:
    """Strip optional markdown code fences and extract the outermost JSON object."""
    cleaned = text.strip()
    cleaned = _FENCE_START_RE.sub("", cleaned)
    if cleaned.endswith(_FENCE):
        cleaned = cleaned[: -len(_FENCE)].rstrip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        return cleaned[start : end + 1]
    return cleaned.strip()


def normalize_probs(probs: dict[str, float], choices: list[str]) -> dict[str, float]:
    filtered = {c: max(0.0, float(probs.get(c, 0.0))) for c in choices}
    total = sum(filtered.values())
    if total <= 0.0:
        return {}
    return {k: round(v / total, 6) for k, v in filtered.items()}


def extract_choice_logprobs(logprobs_content: Any, choices: list[str]) -> dict[str, float] | None:
    """Extract normalized choice probabilities anchored strictly after `"label": "`."""
    if not isinstance(logprobs_content, list) or not logprobs_content:
        return None
    choice_set = set(choices)
    seen = ""
    marker = re.compile(r'"label"\s*:\s*"$')
    target_entry: dict[str, Any] | None = None

    for entry in logprobs_content:
        tok = str(entry.get("token", ""))
        if marker.search(seen):
            target_entry = entry
            break
        seen += tok
        if marker.search(seen):
            # Some tokenizers split right after opening quote; next token holds the label.
            idx = logprobs_content.index(entry)
            if idx + 1 < len(logprobs_content):
                target_entry = logprobs_content[idx + 1]
            break

    if not target_entry:
        return None

    top_lps = target_entry.get("top_logprobs") or []
    raw_weights: dict[str, float] = {}
    for cand in top_lps:
        ctok = str(cand.get("token", "")).strip().strip('"')
        lp = cand.get("logprob")
        if not isinstance(lp, (int, float)) or not math.isfinite(lp):
            continue
        # Exact match or unambiguous prefix matching a single choice
        if ctok in choice_set:
            matched = ctok
        else:
            pref = [c for c in choices if ctok and c.startswith(ctok)]
            matched = pref[0] if len(pref) == 1 else ""
        if matched:
            w = math.exp(float(lp))
            raw_weights[matched] = max(raw_weights.get(matched, 0.0), w)

    if not raw_weights:
        return None
    return normalize_probs(raw_weights, choices)


def _parse_drop_item(value: Any) -> bool:
    """Accept booleans and their textual spelling; truthiness would read "false" as True."""
    if value is None:
        return False
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in ("true", "false"):
        return value.strip().lower() == "true"
    raise AdapterError(f"drop_item must be a boolean, got {value!r}", retryable=True)


def parse_label_json(
    raw_text: str,
    choices: list[str],
    secondary_choices: list[str] | None = None,
    *,
    probs: dict[str, float] | None = None,
    usage: dict[str, int] | None = None,
    latency_ms: float = 0.0,
    raw_response: Any = None,
) -> AnnotatorResult:
    json_str = strip_fenced_json(raw_text)
    try:
        data = json.loads(json_str)
    except json.JSONDecodeError as exc:
        raise AdapterError(f"Invalid JSON from model: {exc}: {raw_text[:200]}", retryable=True) from exc
    if not isinstance(data, dict):
        raise AdapterError(f"Expected JSON object, got {type(data).__name__}", retryable=True)

    label = str(data.get("label", "")).strip()
    if label not in choices:
        raise AdapterError(
            f"Label {label!r} not in allowed choices ({len(choices)} choices)", retryable=True
        )

    secondary = data.get("secondary")
    if secondary is not None:
        secondary = str(secondary).strip()
        if not secondary or (secondary_choices and secondary not in secondary_choices):
            secondary = None

    conf = data.get("confidence")
    if conf is not None:
        conf = str(conf).strip().lower()
        if conf not in ("low", "medium", "high"):
            conf = None

    return AnnotatorResult(
        label=label,
        secondary=secondary,
        confidence=conf,
        probs=probs,
        rationale=str(data.get("rationale", "")).strip(),
        usage=usage or {},
        latency_ms=round(latency_ms, 2),
        raw_response=raw_response,
        winning_annotator=str(data["winning_annotator"]).strip() if data.get("winning_annotator") else None,
        drop_item=_parse_drop_item(data.get("drop_item")),
    )


class BaseAdapter(ABC):
    def __init__(self, name: str, cfg: AnnotatorConfig, task: TaskConfig) -> None:
        self.name = name
        self.cfg = cfg
        self.task = task

    @abstractmethod
    async def label(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: dict[str, Any],
        *,
        is_arbiter: bool = False,
    ) -> AnnotatorResult:
        """Invoke the annotator once and return a normalized AnnotatorResult."""

    def check_ready(self) -> tuple[bool, str]:
        """Lightweight local pre-flight check (env vars / binary presence)."""
        return True, "ok"
