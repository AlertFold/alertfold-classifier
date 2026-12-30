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
from paths import safe_path
from taxonomy import KIND_TO_NATURE, NATURE_SET, canonical_nature, sync_row_nature

SOURCE_PRIORITY: dict[str, int] = {
    "human": 6,
    "arbiter": 5,
    "panel_consensus": 4,
    "consensus": 3,
    "extra_train": 2,
    "auto_resolved": 2,
    "matched": 1,
    "backfill": 0,
}


def _priority(label_source: str) -> int:
    ls = label_source.lower()
    if ls.startswith("human"):
        return SOURCE_PRIORITY["human"]
    if ls.startswith("arbiter") or ls.startswith("arbitrated"):
        return SOURCE_PRIORITY["arbiter"]
    if "panel_consensus" in ls or ls in ("unanimous", "majority_3_2"):
        return SOURCE_PRIORITY["panel_consensus"]
    if "consensus" in ls:
        return SOURCE_PRIORITY["consensus"]
    if "v0_qwen4" in ls or "extra_train" in ls:
        return SOURCE_PRIORITY["extra_train"]
    if "auto" in ls:
        return SOURCE_PRIORITY["auto_resolved"]
    if "backfill" in ls:
        return SOURCE_PRIORITY["backfill"]
    return SOURCE_PRIORITY["matched"]


def _normalize_row(
    row: dict[str, Any],
    pp: LogPreprocessor,
    default_source: str,
) -> tuple[dict[str, Any] | None, bool]:
    kind = str(row.get("kind") or row.get("label") or "").strip()
    if not kind:
        return None, False
    # Fail fast on unknown kind so corrupted labels never enter v1/v2 templates.
    exp_nature = canonical_nature(kind)
    raw_msg = str(row.get("raw_message") or row.get("text") or "").strip()
    if not raw_msg:
        return None, False
    safe_raw = pp.scrub_secrets(raw_msg)
    masked = str(row.get("masked_template") or pp.mask_message(safe_raw))
    th = str(row.get("template_hash") or row.get("item_hash") or template_hash(masked))
    label_src = str(row.get("label_source") or row.get("source") or row.get("reason") or default_source)
    if default_source == "panel_consensus" and label_src not in ("human", "unanimous", "majority_3_2") and not label_src.startswith(("human", "arbiter")):
        label_src = "panel_consensus"

    also = row.get("also")
    sec_kind = row.get("secondary_kind")
    is_panel = default_source == "panel_consensus"
    if "secondary" in row:
        sec_raw = row.get("secondary")
        if sec_raw is None or (isinstance(sec_raw, str) and not sec_raw.strip()):
            if is_panel:
                also = None
        elif isinstance(sec_raw, str):
            sr = sec_raw.strip()
            if sr in NATURE_SET:
                if is_panel or also is None or (isinstance(also, str) and not also.strip()):
                    also = sr
            elif sr in KIND_TO_NATURE:
                if sec_kind is None:
                    sec_kind = sr
                mapped = KIND_TO_NATURE[sr]
                if is_panel or also is None or (isinstance(also, str) and not also.strip()):
                    also = mapped if mapped != exp_nature else None
            else:
                raise ValueError(
                    f"Unknown secondary nature/kind: {sr!r} "
                    f"(expected a canonical nature in {sorted(NATURE_SET)} or a known kind)"
                )
        else:
            raise ValueError(f"Invalid secondary value (expected str or None): {sec_raw!r}")

    if isinstance(also, str):
        also = also.strip() or None
    if also is not None:
        if not isinstance(also, str) or also not in NATURE_SET:
            raise ValueError(
                f"Invalid nature in 'also': {also!r} (expected one of {sorted(NATURE_SET)})"
            )
        if also == exp_nature or (also == "none" and exp_nature != "none"):
            also = None

    prior_nature = row.get("nature")
    out: dict[str, Any] = {
        "template_hash": th,
        "raw_message": safe_raw,
        "masked_template": masked,
        "kind": kind,
        "nature": prior_nature if prior_nature is not None else exp_nature,
        "also": also,
        "source_system": str(row.get("source_system") or row.get("source") or "unknown"),
        "label_source": label_src,
    }
    if sec_kind:
        out["secondary_kind"] = sec_kind
    if row.get("secondary_nature") is not None:
        out["secondary_nature"] = row["secondary_nature"]
    resynced = sync_row_nature(out)
    if isinstance(row.get("soft_probs"), dict):
        out["soft_probs"] = row["soft_probs"]
    elif isinstance(row.get("soft_kind_probs"), dict):
        out["soft_probs"] = row["soft_kind_probs"]
    if row.get("incident_id"):
        out["incident_id"] = str(row["incident_id"])
    if row.get("split_pin") or default_source == "extra_train":
        out["split_pin"] = str(row.get("split_pin") or "train")
    return out, resynced


def _load_qwen_soft_cache(path: Path) -> dict[str, dict[str, float]]:
    """Load validated, normalized 22-kind qwen soft_probs keyed by template_hash."""
    valid_kinds = set(KIND_TO_NATURE)
    out: dict[str, dict[str, float]] = {}
    if not path.exists():
        return out
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if "qwen" not in str(r.get("model_id", "")).lower():
                continue
            th = r.get("template_hash")
            sp = r.get("soft_probs")
            if not th or not isinstance(sp, dict) or not sp:
                continue
            if not set(sp.keys()).issubset(valid_kinds):
                continue
            s_sum = sum(max(0.0, float(v)) for v in sp.values())
            if s_sum <= 0.0:
                continue
            out[str(th)] = {k: round(max(0.0, float(v)) / s_sum, 6) for k, v in sp.items() if float(v) > 0.0}
    return out


def _load_human_labels(path: Path) -> dict[str, dict[str, Any]]:
    """The newest human review of each template in a panel cache, without the ones taken back."""
    active: dict[tuple[str, str], dict[str, Any]] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            try:
                rec = json.loads(line)
                name, th = str(rec["annotator_name"]), str(rec["item_hash"])
            except (json.JSONDecodeError, KeyError, TypeError):
                continue
            if name != "human" and not name.startswith("human:"):
                continue
            if rec.get("tombstone"):
                active.pop((th, name), None)
            else:
                active[th, name] = rec
    newest: dict[str, dict[str, Any]] = {}
    for (th, _), rec in active.items():
        if th not in newest or str(rec.get("created_at", "")) >= str(newest[th].get("created_at", "")):
            newest[th] = rec
    return newest


def merge_templates(
    *,
    texts_jsonl: Path | None = None,
    existing_paths: list[Path] | None = None,
    consensus_paths: list[Path] | None = None,
    auto_resolved_paths: list[Path] | None = None,
    arbitrated_paths: list[Path] | None = None,
    panel_override_paths: list[Path] | None = None,
    extra_train_paths: list[Path] | None = None,
    backfill_paths: list[Path] | None = None,
    qwen_soft_cache_path: Path | None = None,
    human_cache_path: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    pp = LogPreprocessor()
    merged: dict[str, tuple[int, dict[str, Any]]] = {}
    replaced = 0
    nature_resynced = 0

    def _upsert(rec: dict[str, Any]) -> None:
        nonlocal replaced, nature_resynced
        prio = _priority(rec["label_source"])
        th = rec["template_hash"]
        prev = merged.get(th)
        if prev is None:
            merged[th] = (prio, rec)
        elif prio >= prev[0]:
            if rec.get("nature") != prev[1].get("nature"):
                nature_resynced += 1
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
                rec, rs = _normalize_row(
                    {**adapted, "kind": k, "nature": nat, "label_source": "matched"},
                    pp,
                    "matched",
                )
                if rs:
                    nature_resynced += 1
                if rec:
                    _upsert(rec)

    # 2. Labeled JSONL pools (increasing precedence; panel_overrides sit at the top)
    groups = (
        (backfill_paths or [], "backfill"),
        (existing_paths or [], "matched"),
        (extra_train_paths or [], "extra_train"),
        (auto_resolved_paths or [], "auto_resolved"),
        (consensus_paths or [], "consensus"),
        (arbitrated_paths or [], "arbiter"),
        (panel_override_paths or [], "panel_consensus"),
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
                    rec, rs = _normalize_row(row, pp, default_src)
                    if rs:
                        nature_resynced += 1
                    if rec:
                        _upsert(rec)

    # Human reviews go last. The miner leaves reviewed templates out, so a later panel run doesn't
    # write them to its consensus file again.
    human_labels = 0
    for th, review in (_load_human_labels(human_cache_path) if human_cache_path else {}).items():
        if th not in merged:
            continue
        answer = review["result"]
        old = {
            k: v
            for k, v in merged[th][1].items()
            if k not in ("nature", "also", "secondary_kind", "secondary_nature")
        }
        rec, _ = _normalize_row(
            {
                **old,
                "kind": answer["label"],
                "secondary": answer.get("secondary"),
                "soft_probs": {answer["label"]: 1.0},
                "label_source": review["annotator_name"],
            },
            pp,
            "panel_consensus",
        )
        if rec:
            _upsert(rec)
            human_labels += 1

    # 3. Optional local qwen4 soft_probs backfill (never overwrite existing soft_probs or human/arbiter overrides).
    soft_backfilled = 0
    soft_skipped_override = 0
    if qwen_soft_cache_path and qwen_soft_cache_path.exists():
        qsoft = _load_qwen_soft_cache(qwen_soft_cache_path)
        for th, (prio, rec) in merged.items():
            if th not in qsoft:
                continue
            if isinstance(rec.get("soft_probs"), dict) and rec["soft_probs"]:
                continue
            if prio >= SOURCE_PRIORITY["arbiter"]:
                soft_skipped_override += 1
                continue
            rec["soft_probs"] = qsoft[th]
            soft_backfilled += 1

    rows = [rec for _, rec in sorted(merged.values(), key=lambda kv: kv[1]["template_hash"])]
    by_source = Counter(r["label_source"].split(":", 1)[0] for r in rows)
    by_kind = Counter(r["kind"] for r in rows)
    stats = {
        "total_unique": len(rows),
        "replaced_by_higher_priority": replaced,
        "nature_resynced": nature_resynced,
        "human_labels": human_labels,
        "qwen_soft_backfilled": soft_backfilled,
        "qwen_soft_skipped_override": soft_skipped_override,
        "by_source": dict(by_source.most_common()),
        "by_kind": dict(by_kind.most_common()),
    }
    return rows, stats


def main() -> None:
    p = argparse.ArgumentParser(description="Merge AlertFold v1/v2 labeled templates with priority deduplication.")
    p.add_argument("--texts", default=None, help="Optional raw texts.jsonl to pull rough.py matched rows.")
    p.add_argument("--existing", action="append", default=[], help="Optional existing templates JSONL (e.g. v1_templates.jsonl).")
    p.add_argument("--consensus", action="append", default=[])
    p.add_argument("--auto-resolved", action="append", default=[])
    p.add_argument("--arbitrated", action="append", default=[])
    p.add_argument("--panel-overrides", action="append", default=[], help="Repeatable panel-labeler consensus/HITL JSONL.")
    p.add_argument("--extra-train-templates", action="append", default=[], help="Repeatable train-pinned template JSONLs (split_pin='train').")
    p.add_argument("--human-cache", default=None, help="Optional panel-labeler cache whose human reviews override all other labels.")
    p.add_argument("--qwen-soft-cache", default=None, help="Optional Stage 1 cache.jsonl to backfill qwen4 soft_probs (skips human/arbiter overrides).")
    p.add_argument("--backfill", action="append", default=[])
    p.add_argument("--out", default="data/labels/v1_templates.jsonl")
    args = p.parse_args()

    rows, stats = merge_templates(
        texts_jsonl=safe_path(args.texts) if args.texts else None,
        existing_paths=[safe_path(x) for x in args.existing],
        consensus_paths=[safe_path(x) for x in args.consensus],
        auto_resolved_paths=[safe_path(x) for x in args.auto_resolved],
        arbitrated_paths=[safe_path(x) for x in args.arbitrated],
        panel_override_paths=[safe_path(x) for x in args.panel_overrides],
        extra_train_paths=[safe_path(x) for x in args.extra_train_templates],
        backfill_paths=[safe_path(x) for x in args.backfill],
        qwen_soft_cache_path=safe_path(args.qwen_soft_cache) if args.qwen_soft_cache else None,
        human_cache_path=safe_path(args.human_cache) if args.human_cache else None,
    )
    out = safe_path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(out)
    print(json.dumps({**stats, "out": str(out)}, indent=2))


if __name__ == "__main__":
    main()
