"""Append-only crash-safe JSONL cache keyed by (item_hash, annotator_name, prompt_tag)."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from panel_labeler.adapters.base import AnnotatorResult

_WS_RE = re.compile(r"\s+")


def compute_item_hash(text: str) -> str:
    norm = _WS_RE.sub(" ", text).strip()
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]


CacheKey = tuple[str, str, str]  # (item_hash, annotator_name, prompt_tag)


class JsonlCache:
    """Thread/async-safe append-only JSONL cache with partial tail-line recovery."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()
        self._entries: dict[CacheKey, dict[str, Any]] = {}
        self.skipped_corrupt = 0
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        with self.path.open(encoding="utf-8", errors="replace") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                    key: CacheKey = (
                        str(rec["item_hash"]),
                        str(rec["annotator_name"]),
                        str(rec["prompt_tag"]),
                    )
                except (json.JSONDecodeError, KeyError, TypeError):
                    self.skipped_corrupt += 1
                    continue
                self._entries[key] = rec
        if self.skipped_corrupt:
            print(
                f"WARN: skipped {self.skipped_corrupt} malformed/partial line(s) in {self.path}",
                file=sys.stderr,
            )

    def get(self, item_hash: str, annotator_name: str, prompt_tag: str) -> AnnotatorResult | None:
        rec = self._entries.get((item_hash, annotator_name, prompt_tag))
        if rec is None or "result" not in rec:
            return None
        return AnnotatorResult.model_validate(rec["result"])

    def has(self, item_hash: str, annotator_name: str, prompt_tag: str) -> bool:
        return (item_hash, annotator_name, prompt_tag) in self._entries

    def put(
        self,
        item_hash: str,
        annotator_name: str,
        prompt_tag: str,
        result: AnnotatorResult,
        *,
        is_arbiter: bool = False,
        extra: dict[str, Any] | None = None,
    ) -> None:
        rec: dict[str, Any] = {
            "item_hash": item_hash,
            "annotator_name": annotator_name,
            "prompt_tag": prompt_tag,
            "is_arbiter": is_arbiter,
            "result": result.model_dump(),
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        if extra:
            rec["extra"] = extra
        key: CacheKey = (item_hash, annotator_name, prompt_tag)
        line = json.dumps(rec, ensure_ascii=False) + "\n"
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(line)
                f.flush()
                os.fsync(f.fileno())
            self._entries[key] = rec

    def all_entries(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._entries.values())

    def __len__(self) -> int:
        return len(self._entries)
