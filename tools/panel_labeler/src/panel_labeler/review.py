"""Human-in-the-loop (HITL) review queue prioritization, CSV round-trip, and terminal UI."""

from __future__ import annotations

import csv
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from panel_labeler.adapters.base import AnnotatorResult
from panel_labeler.aggregator import AggregationOutcome, aggregate_votes
from panel_labeler.cache import JsonlCache, compute_item_hash, format_reviewer_name
from panel_labeler.config import LabelerConfig


@dataclass
class ReviewItem:
    item_hash: str
    text: str
    outcome: AggregationOutcome
    tier: int  # 0=unresolved split, 1=priority split, 2=low-confidence/entropy, 3=agreed audit
    entropy: float
    margin: float
    proposed_label: str


def soft_prob_entropy(probs: dict[str, float]) -> float:
    if not probs:
        return 0.0
    total = sum(v for v in probs.values() if v > 0.0)
    if total <= 0.0:
        return 0.0
    h = 0.0
    for v in probs.values():
        if v > 0.0:
            p = v / total
            h -= p * math.log(p)
    return h


def soft_prob_margin(probs: dict[str, float]) -> float:
    if not probs:
        return 1.0
    vals = sorted((v for v in probs.values() if v > 0.0), reverse=True)
    if len(vals) == 1:
        return vals[0]
    return vals[0] - vals[1]


def _extract_text(item: dict[str, Any]) -> str:
    return str(
        item.get("text")
        or item.get("masked_template")
        or item.get("raw_message")
        or f"{item.get('title', '')}\n{item.get('summary', '')}".strip()
    )


def build_review_queue(
    cfg: LabelerConfig,
    items: list[dict[str, Any]],
    cache: JsonlCache,
    *,
    filter_mode: str = "all",
    audit_pct: float = 0.0,
    seed: int = 42,
) -> list[ReviewItem]:
    """Build prioritized HITL queue, automatically skipping already human-reviewed items.

    Priority order:
      0: unresolved splits (tie / below_consensus_ratio)
      1: splits touching priority_choices
      2: low-confidence / high-entropy / low-margin agreed items
      3: optional random audit sample of agreed items (--audit-pct)
    """
    prompt_tag = cfg.task.prompt_tag
    weights = {n: cfg.annotators[n].weight for n in cfg.panel.annotators}
    rng = random.Random(seed)

    splits_unresolved: list[ReviewItem] = []
    splits_priority: list[ReviewItem] = []
    agreed: list[ReviewItem] = []

    for item in items:
        text = _extract_text(item)
        ih = str(item.get("item_hash") or item.get("template_hash") or compute_item_hash(text))
        if cache.get_human(ih, prompt_tag) is not None:
            continue

        proposals: dict[str, AnnotatorResult] = {}
        for name in cfg.panel.annotators:
            res = cache.get(ih, name, prompt_tag)
            if res is not None:
                proposals[name] = res
        if not proposals:
            continue

        outcome = aggregate_votes(proposals, weights, cfg.task.choices, cfg.panel)
        ent = soft_prob_entropy(outcome.soft_probs)
        mgn = soft_prob_margin(outcome.soft_probs)
        proposed = outcome.winning_label or ""

        if outcome.status == "split" and outcome.reason == "priority_choice_split":
            splits_priority.append(ReviewItem(ih, text, outcome, 1, ent, mgn, proposed))
        elif outcome.status == "split":
            splits_unresolved.append(ReviewItem(ih, text, outcome, 0, ent, mgn, proposed))
        else:
            tier = 2 if (ent > 0.15 or mgn < 0.70) else 3
            agreed.append(ReviewItem(ih, text, outcome, tier, ent, mgn, proposed))

    splits_unresolved.sort(key=lambda r: (-r.entropy, r.margin, r.item_hash))
    splits_priority.sort(key=lambda r: (-r.entropy, r.margin, r.item_hash))
    low_conf = sorted([r for r in agreed if r.tier == 2], key=lambda r: (-r.entropy, r.margin, r.item_hash))
    high_conf = [r for r in agreed if r.tier == 3]

    audit_rows: list[ReviewItem] = []
    if audit_pct > 0.0 and high_conf:
        k = max(1, int(round(len(high_conf) * (audit_pct / 100.0))))
        audit_rows = rng.sample(high_conf, min(k, len(high_conf)))

    if filter_mode == "splits":
        return splits_unresolved + splits_priority
    if filter_mode == "priority":
        return splits_priority
    if filter_mode == "low-confidence":
        return low_conf
    # "all": unresolved splits -> priority splits -> high-entropy/low-margin -> audit sample
    seen: set[str] = set()
    ordered: list[ReviewItem] = []
    for bucket in (splits_unresolved, splits_priority, low_conf, audit_rows):
        for ri in bucket:
            if ri.item_hash not in seen:
                seen.add(ri.item_hash)
                ordered.append(ri)
    return ordered


def _vote_summary(ri: ReviewItem) -> str:
    parts = []
    for name, res in sorted(ri.outcome.proposals.items()):
        rat = res.rationale.replace("\n", " ")[:100]
        parts.append(f"{name}={res.label} ({rat})" if rat else f"{name}={res.label}")
    return " | ".join(parts)


CSV_FIELDS = (
    "item_hash",
    "text",
    "vote_summary",
    "proposed_label",
    "human_label",
    "human_secondary",
    "notes",
)


def export_review_csv(
    queue: list[ReviewItem],
    out_path: Path,
    *,
    max_items: int | None = None,
) -> int:
    selected = queue[:max_items] if max_items is not None else queue
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(CSV_FIELDS))
        writer.writeheader()
        for ri in selected:
            writer.writerow(
                {
                    "item_hash": ri.item_hash,
                    "text": ri.text,
                    "vote_summary": _vote_summary(ri),
                    "proposed_label": ri.proposed_label,
                    "human_label": "",
                    "human_secondary": "",
                    "notes": "",
                }
            )
    tmp.replace(out_path)
    return len(selected)


def import_review_csv(
    cfg: LabelerConfig,
    csv_path: Path,
    cache: JsonlCache,
    *,
    reviewer: str | None = None,
) -> dict[str, int]:
    allowed = set(cfg.task.choices)
    allowed_sec = set(cfg.task.secondary_choices or [])
    ann_name = format_reviewer_name(reviewer)
    prompt_tag = cfg.task.prompt_tag
    stats = {"imported": 0, "empty": 0, "invalid": 0}

    with csv_path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            label = (row.get("human_label") or "").strip()
            if not label:
                stats["empty"] += 1
                continue
            item_h = (row.get("item_hash") or "").strip()
            if not item_h or label not in allowed:
                print(f"WARN: invalid label {label!r} for {item_h!r}; skipping", file=sys.stderr)
                stats["invalid"] += 1
                continue
            sec = (row.get("human_secondary") or "").strip() or None
            if sec is not None and allowed_sec and sec not in allowed_sec:
                print(f"WARN: invalid secondary {sec!r} for {item_h!r}; skipping", file=sys.stderr)
                stats["invalid"] += 1
                continue
            res = AnnotatorResult(
                label=label,
                secondary=sec,
                confidence="high",
                rationale=(row.get("notes") or "human review").strip(),
            )
            cache.put(item_h, ann_name, prompt_tag, res, is_arbiter=True)
            stats["imported"] += 1
    return stats


def run_interactive_review(
    cfg: LabelerConfig,
    queue: list[ReviewItem],
    cache: JsonlCache,
    *,
    reviewer: str | None = None,
) -> int:
    """Fast keyboard-driven terminal reviewer with immediate persistence and undo."""
    if not queue:
        print("No pending items match the review filter.")
        return 0

    ann_name = format_reviewer_name(reviewer)
    prompt_tag = cfg.task.prompt_tag
    choices = cfg.task.choices
    sec_choices = cfg.task.secondary_choices or []
    history: list[tuple[int, str]] = []  # (index, item_hash)
    saved = 0
    idx = 0

    print(f"Reviewing {len(queue):,} item(s) as '{ann_name}' (tag={prompt_tag}).")
    print("Keys: [1-9] proposed | [c] any choice | [a] secondary | [s] skip | [u] undo | [q] quit")

    while 0 <= idx < len(queue):
        ri = queue[idx]
        proposed_opts = list(dict.fromkeys([ri.proposed_label, *ri.outcome.vote_counts.keys()]))
        proposed_opts = [p for p in proposed_opts if p in choices][:9]

        print(f"\n[{idx + 1}/{len(queue)}] {ri.item_hash} | reason={ri.outcome.reason} | ent={ri.entropy:.3f} margin={ri.margin:.3f}")
        print(f"Text: {ri.text}")
        for name, res in sorted(ri.outcome.proposals.items()):
            print(f"  - {name}: {res.label} | {res.rationale[:120]}")
        print("Proposed: " + "  ".join(f"[{i + 1}] {lbl}" for i, lbl in enumerate(proposed_opts)))

        secondary: str | None = ri.outcome.secondary
        chosen: str | None = None
        while chosen is None:
            key = input("Action [1-9 / c / a / s / u / q]: ").strip().lower()
            if key == "q":
                print(f"Saved {saved:,} decision(s) to {cache.path}.")
                return saved
            if key == "s":
                idx += 1
                break
            if key == "u":
                if not history:
                    print("  Nothing to undo.")
                    continue
                prev_idx, prev_ih = history.pop()
                cache.delete(prev_ih, ann_name, prompt_tag)
                saved = max(0, saved - 1)
                idx = prev_idx
                print(f"  Undid {prev_ih}.")
                break
            if key == "a":
                if not sec_choices:
                    print("  No secondary_choices configured.")
                    continue
                print("Secondary: " + ", ".join(f"{i}:{c}" for i, c in enumerate(sec_choices)))
                sr = input("Pick secondary [index/name/none]: ").strip()
                if sr.lower() in ("", "none"):
                    secondary = None
                elif sr.isdigit() and 0 <= int(sr) < len(sec_choices):
                    secondary = sec_choices[int(sr)]
                elif sr in sec_choices:
                    secondary = sr
                else:
                    print(f"  Invalid secondary {sr!r}.")
                continue
            if key == "c":
                print("Choices: " + ", ".join(f"{i}:{c}" for i, c in enumerate(choices)))
                cr = input("Pick choice [index/name]: ").strip()
                if cr.isdigit() and 0 <= int(cr) < len(choices):
                    chosen = choices[int(cr)]
                elif cr in choices:
                    chosen = cr
                else:
                    print(f"  Invalid choice {cr!r}.")
                continue
            if key.isdigit() and 1 <= int(key) <= len(proposed_opts):
                chosen = proposed_opts[int(key) - 1]
                continue
            print("  Unrecognized action.")

        if chosen is not None:
            cache.put(
                ri.item_hash,
                ann_name,
                prompt_tag,
                AnnotatorResult(label=chosen, secondary=secondary, confidence="high", rationale="human review"),
                is_arbiter=True,
            )
            history.append((idx, ri.item_hash))
            saved += 1
            idx += 1

    print(f"Saved {saved:,} decision(s) to {cache.path}.")
    return saved
