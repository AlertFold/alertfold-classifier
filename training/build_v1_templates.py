#!/usr/bin/env python3
"""Merge matched, consensus, auto-resolved, arbitrated/human, and backfill templates into v1_templates.jsonl.

Deduplicates strictly by `template_hash` with precedence:
  human (5) > arbitrated (4) > consensus (3) > auto_resolved (2) > matched (1) > backfill (0)
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import rough
from adapt_texts import adapt_row
from log_preprocessor import LogPreprocessor, template_hash
from train_multitask import KIND_TO_NATURE

SOURCE_PRIORITY: dict[str, int] = {
    "human": 5,
    "arbitrated": 4,
    "consensus": 3,
    "auto_resolved": 2,
    "matched": 1,
    "backfill": 0,
}


def _priority(label_source: str) -> int:
    ls = label_source.lower()
    if ls.startswith("human"):
        return SOURCE_PRIORITY["human"]
    if ls.startswith("arbiter") or ls.startswith("arbitrated"):
        return SOURCE_PRIORITY["arbitrated"]
    if "consensus" in ls:
        return SOURCE_PRIORITY["consensus"]
    if "auto" in ls:
        return SOURCE_PRIORITY["auto_resolved"]
    if "backfill" in ls:
        return SOURCE_PRIORITY["backfill"]
    return SOURCE_PRIORITY["matched"]


def _normalize_row(
    row: dict[str, Any],
    pp: LogPreprocessor,
    default_source: str,
) -> dict[str, Any] | None:
    kind = str(row.get("kind") or row.get("label") or "").strip()
    if kind not in KIND_TO_NATURE:
        return None
    raw_msg = str(row.get("raw_message") or row.get("text") or "").strip()
    if not raw_msg:
        return None
    safe_raw = pp.scrub_secrets(raw_msg)
    masked = str(row.get("masked_template") or pp.mask_message(safe_raw))
    th = str(row.get("template_hash") or row.get("item_hash") or template_hash(masked))
    label_src = str(row.get("label_source") or row.get("source") or default_source)
    also = row.get("also") or row.get("secondary")
    if also == "none" and KIND_TO_NATURE[kind] != "none":
        also = None
    out: dict[str, Any] = {
        "template_hash": th,
        "raw_message": safe_raw,
        "masked_template": masked,
        "kind": kind,
        "nature": str(row.get("nature") or KIND_TO_NATURE[kind]),
        "also": also,
        "source_system": str(row.get("source_system") or row.get("source") or "unknown"),
        "label_source": label_src,
    }
    if isinstance(row.get("soft_probs"), dict):
        out["soft_probs"] = row["soft_probs"]
    elif isinstance(row.get("soft_kind_probs"), dict):
        out["soft_probs"] = row["soft_kind_probs"]
    if row.get("incident_id"):
        out["incident_id"] = str(row["incident_id"])
    return out


def merge_templates(
    *,
    texts_jsonl: Path | None = None,
    consensus_paths: list[Path] | None = None,
    auto_resolved_paths: list[Path] | None = None,
    arbitrated_paths: list[Path] | None = None,
    backfill_paths: list[Path] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    pp = LogPreprocessor()
    merged: dict[str, tuple[int, dict[str, Any]]] = {}
    replaced = 0

    def _upsert(rec: dict[str, Any]) -> None:
        nonlocal replaced
        prio = _priority(rec["label_source"])
        th = rec["template_hash"]
        prev = merged.get(th)
        if prev is None:
            merged[th] = (prio, rec)
        elif prio > prev[0]:
            merged[th] = (prio, rec)
            replaced += 1

    # 1. Matched rows from raw texts.jsonl via rough.py
    if texts_jsonl and texts_jsonl.exists():
        with texts_jsonl.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                raw = json.loads(line)
                k, nat = rough.kind(raw)
                if k == "?" or k not in KIND_TO_NATURE:
                    continue
                adapted = adapt_row(raw, pp)
                if not adapted["masked_template"]:
                    continue
                rec = _normalize_row(
                    {**adapted, "kind": k, "nature": nat, "label_source": "matched"},
                    pp,
                    "matched",
                )
                if rec:
                    _upsert(rec)

    # 2. Labeled JSONL pools
    groups = (
        (backfill_paths or [], "backfill"),
        (auto_resolved_paths or [], "auto_resolved"),
        (consensus_paths or [], "consensus"),
        (arbitrated_paths or [], "arbitrated"),
    )
    for paths, default_src in groups:
        for p in paths:
            if not p.exists():
                continue
            with p.open(encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    rec = _normalize_row(row, pp, default_src)
                    if rec:
                        _upsert(rec)

    rows = [rec for _, rec in sorted(merged.values(), key=lambda kv: kv[1]["template_hash"])]
    by_source = Counter(r["label_source"].split(":", 1)[0] for r in rows)
    by_kind = Counter(r["kind"] for r in rows)
    stats = {
        "total_unique": len(rows),
        "replaced_by_higher_priority": replaced,
        "by_source": dict(by_source.most_common()),
        "by_kind": dict(by_kind.most_common()),
    }
    return rows, stats


def main() -> None:
    p = argparse.ArgumentParser(description="Merge AlertFold v1 labeled templates with priority deduplication.")
    p.add_argument("--texts", default=None, help="Optional raw texts.jsonl to pull rough.py matched rows.")
    p.add_argument("--consensus", action="append", default=[])
    p.add_argument("--auto-resolved", action="append", default=[])
    p.add_argument("--arbitrated", action="append", default=[])
    p.add_argument("--backfill", action="append", default=[])
    p.add_argument("--out", default="data/labels/v1_templates.jsonl")
    args = p.parse_args()

    rows, stats = merge_templates(
        texts_jsonl=Path(args.texts) if args.texts else None,
        consensus_paths=[Path(x) for x in args.consensus],
        auto_resolved_paths=[Path(x) for x in args.auto_resolved],
        arbitrated_paths=[Path(x) for x in args.arbitrated],
        backfill_paths=[Path(x) for x in args.backfill],
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(out)
    print(json.dumps({**stats, "out": str(out)}, indent=2))


if __name__ == "__main__":
    main()
