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


def resolve_item_text(item: dict[str, Any]) -> str:
    return str(
        item.get("text")
        or item.get("masked_template")
        or item.get("raw_message")
        or f"{item.get('title') or ''}\n{item.get('summary') or ''}".strip()
    )


def resolve_item_hash(item: dict[str, Any]) -> str:
    return str(item.get("item_hash") or item.get("template_hash") or compute_item_hash(resolve_item_text(item)))


CacheKey = tuple[str, str, str]  # (item_hash, annotator_name, prompt_tag)


def is_human_annotator(name: str) -> bool:
    return name == "human" or name.startswith("human:")


def format_reviewer_name(reviewer: str | None) -> str:
    clean = (reviewer or "").strip()
    if not clean or clean == "human":
        return "human"
    return clean if clean.startswith("human:") else f"human:{clean}"


class JsonlCache:
    """Thread/async-safe append-only JSONL cache with partial tail-line recovery."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()
        self._entries: dict[CacheKey, dict[str, Any]] = {}
        # Human reviews by (item_hash, prompt_tag), then reviewer, oldest write first.
        self._human: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
        self.skipped_corrupt = 0
        self._load()

    def _store(self, key: CacheKey, rec: dict[str, Any]) -> None:
        self._entries[key] = rec
        item_hash, annotator, prompt_tag = key
        if is_human_annotator(annotator) and "result" in rec:
            reviews = self._human.setdefault((item_hash, prompt_tag), {})
            reviews.pop(annotator, None)
            reviews[annotator] = rec

    def _remove(self, key: CacheKey) -> None:
        self._entries.pop(key, None)
        item_hash, annotator, prompt_tag = key
        self._human.get((item_hash, prompt_tag), {}).pop(annotator, None)

    def _append(self, rec: dict[str, Any]) -> None:
        """Append one durable line; the caller holds the lock."""
        data = (json.dumps(rec, ensure_ascii=False) + "\n").encode("utf-8")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a+b") as f:
            # An interrupted write leaves a tail without a newline: end it, or it would swallow this record.
            if f.seek(0, os.SEEK_END) > 0:
                f.seek(-1, os.SEEK_END)
                if f.read(1) != b"\n":
                    data = b"\n" + data
            f.write(data)
            f.flush()
            os.fsync(f.fileno())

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
                if rec.get("tombstone"):
                    self._remove(key)
                else:
                    self._store(key, rec)
        if self.skipped_corrupt:
            print(
                f"WARN: skipped {self.skipped_corrupt} malformed/partial line(s) in {self.path}",
                file=sys.stderr,
            )

    def get_record(self, item_hash: str, annotator_name: str, prompt_tag: str) -> dict[str, Any] | None:
        """The stored record itself, with its `fingerprint` and `created_at`."""
        rec = self._entries.get((item_hash, annotator_name, prompt_tag))
        return rec if rec is not None and "result" in rec else None

    def get(self, item_hash: str, annotator_name: str, prompt_tag: str) -> AnnotatorResult | None:
        rec = self.get_record(item_hash, annotator_name, prompt_tag)
        if rec is None:
            return None
        return AnnotatorResult.model_validate(rec["result"])

    def get_human(self, item_hash: str, prompt_tag: str) -> tuple[str, AnnotatorResult] | None:
        """Return the latest human review `(annotator_name, AnnotatorResult)` for `(item_hash, prompt_tag)`."""
        match: tuple[str, dict[str, Any]] | None = None
        with self._lock:
            for ann, rec in self._human.get((item_hash, prompt_tag), {}).items():
                if match is None or str(rec.get("created_at", "")) >= str(match[1].get("created_at", "")):
                    match = (ann, rec)
        if match is None:
            return None
        return match[0], AnnotatorResult.model_validate(match[1]["result"])

    def delete(self, item_hash: str, annotator_name: str, prompt_tag: str) -> None:
        """Append a tombstone so undo remains strictly append-only and crash-safe."""
        key: CacheKey = (item_hash, annotator_name, prompt_tag)
        rec = {
            "item_hash": item_hash,
            "annotator_name": annotator_name,
            "prompt_tag": prompt_tag,
            "tombstone": True,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        with self._lock:
            self._append(rec)
            self._remove(key)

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
        fingerprint: str | None = None,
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
        if fingerprint:
            rec["fingerprint"] = fingerprint
        key: CacheKey = (item_hash, annotator_name, prompt_tag)
        with self._lock:
            self._append(rec)
            self._store(key, rec)

    def all_entries(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._entries.values())

    def __len__(self) -> int:
        return len(self._entries)


def import_run_labeling_cache(
    src_path: str | Path,
    dst_cache: JsonlCache,
    *,
    prompt_tag_override: str | None = None,
    name_map: dict[str, str] | None = None,
) -> int:
    """Import legacy run_labeling.py JSONL cache rows into a JsonlCache."""
    imported = 0
    src = Path(src_path)
    if not src.exists():
        return 0
    with src.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                parsed = row["parsed"]
                item_h = str(row["template_hash"])
                model_id = str(row["model_id"])
            except (json.JSONDecodeError, KeyError, TypeError):
                continue
            ann_name = (name_map or {}).get(model_id, model_id)
            tag = prompt_tag_override or str(row.get("prompt_tag") or row.get("prompt_version") or "imported")
            if dst_cache.has(item_h, ann_name, tag):
                continue
            label = str(parsed.get("kind") or parsed.get("label") or "").strip()
            if not label:
                continue
            res = AnnotatorResult(
                label=label,
                secondary=parsed.get("also") or parsed.get("secondary"),
                confidence=parsed.get("confidence"),
                probs=row.get("soft_probs") if isinstance(row.get("soft_probs"), dict) else None,
                rationale=str(parsed.get("rationale") or parsed.get("resolution_rationale") or ""),
                drop_item=bool(parsed.get("drop_sample", False)),
            )
            dst_cache.put(item_h, ann_name, tag, res, is_arbiter="resolution_rationale" in parsed)
            imported += 1
    return imported
