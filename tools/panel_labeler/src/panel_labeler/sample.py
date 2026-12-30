"""Reusable sample runner: slice any JSONL dataset, run a subset of annotators, and report real token/cost stats."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from panel_labeler.cache import JsonlCache
from panel_labeler.config import LabelerConfig
from panel_labeler.estimator import lookup_price


def item_text(row: dict[str, Any]) -> str:
    return str(
        row.get("text")
        or row.get("masked_template")
        or row.get("raw_message")
        or f"{row.get('title', '')}\n{row.get('summary', '')}".strip()
    )


def sample_jsonl(
    src_path: Path,
    out_path: Path,
    *,
    size: int = 20,
    seed: int = 42,
    stratify_field: str | None = None,
) -> list[dict[str, Any]]:
    """Deterministically sample `size` rows (optionally stratified by a JSON field)."""
    rows = [json.loads(ln) for ln in src_path.open(encoding="utf-8") if ln.strip()]
    rng = random.Random(seed)
    if size >= len(rows):
        picked = list(rows)
    elif stratify_field:
        buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            buckets[str(r.get(stratify_field) or "unknown")].append(r)
        for b in buckets.values():
            rng.shuffle(b)
        keys = sorted(buckets)
        rng.shuffle(keys)
        picked = []
        idx = 0
        while len(picked) < size and any(buckets.values()):
            k = keys[idx % len(keys)]
            idx += 1
            if buckets[k]:
                picked.append(buckets[k].pop())
    else:
        shuffled = list(rows)
        rng.shuffle(shuffled)
        picked = shuffled[:size]

    # Ensure every sampled row has a `text` field so downstream templates always work cleanly.
    normalized = [
        {"text": item_text(r), **{k: v for k, v in r.items() if k != "text"}}
        for r in picked
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in normalized:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(out_path)
    return normalized


def summarize_actual_usage_and_cost(
    cfg: LabelerConfig,
    cache: JsonlCache,
    catalog: dict[str, Any],
    *,
    item_hashes: set[str] | None = None,
) -> tuple[list[dict[str, Any]], float]:
    """Compute per-annotator token, reasoning-token, cached-token, latency, and real USD cost.

    Counts only the configured panel under its current prompt tags, and only `item_hashes` when
    given: the cache may also hold entries of earlier samples.
    """
    active = {(name, cfg.task.prompt_tag) for name in cfg.panel.annotators}
    if cfg.panel.arbiter:
        active.add((cfg.panel.arbiter, cfg.arbiter_tag))
    agg: dict[str, dict[str, float]] = defaultdict(
        lambda: {"n": 0, "in": 0, "cached": 0, "out": 0, "reas": 0, "ms": 0.0}
    )
    for rec in cache.all_entries():
        ann = str(rec.get("annotator_name", "?"))
        if (ann, str(rec.get("prompt_tag"))) not in active:
            continue
        if item_hashes is not None and str(rec.get("item_hash")) not in item_hashes:
            continue
        res = rec.get("result") or {}
        u = res.get("usage") or {}
        d = u.get("completion_tokens_details") or {}
        s = agg[ann]
        s["n"] += 1
        s["in"] += int(u.get("prompt_tokens") or u.get("input_tokens") or 0)
        s["cached"] += int(u.get("cached_tokens") or 0)
        s["out"] += int(u.get("completion_tokens") or u.get("output_tokens") or 0)
        s["reas"] += int(u.get("reasoning_tokens") or d.get("reasoning_tokens") or 0)
        s["ms"] += float(res.get("latency_ms") or 0.0)

    rows: list[dict[str, Any]] = []
    grand = 0.0
    for ann, s in sorted(agg.items()):
        n = max(int(s["n"]), 1)
        acfg = cfg.annotators.get(ann)
        pid = (acfg.pricing_id or acfg.model) if acfg else ann
        price = lookup_price(catalog, pid)
        usd: float | None = None
        if price is not None:
            uncached = max(0.0, s["in"] - s["cached"])
            cached_price = price.input_per_m if price.cache_read_per_m is None else price.cache_read_per_m
            usd = (
                uncached * price.input_per_m
                + s["cached"] * cached_price
                + s["out"] * price.output_per_m
            ) / 1_000_000.0
            grand += usd
        rows.append(
            {
                "annotator": ann,
                "pricing_id": pid,
                "n": int(s["n"]),
                "avg_in": s["in"] / n,
                "avg_cached": s["cached"] / n,
                "avg_out": s["out"] / n,
                "avg_reas": s["reas"] / n,
                "avg_ms": s["ms"] / n,
                "usd": usd,
                "thinking_leak": (s["reas"] / n) > 0.0 or (s["out"] / n) > 400.0,
            }
        )
    return rows, grand
