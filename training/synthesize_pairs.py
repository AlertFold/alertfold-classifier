"""Resumable local qwen4-35b-a3b synthesis for dedup_pairs, issue_pairs, and rare-kind backfills.

Reuses AlertFold's exact preprocessor, secret/PII checks, KINDS.md taxonomy, and data/formats.toml
rotation while keeping append-only fsync'd JSONL caches keyed by (seed_id, prompt_tag, model_id).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import tomllib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from config import SHARED, endpoint
from log_preprocessor import LogPreprocessor, template_hash
from run_labeling import (
    KIND_LABELS,
    KIND_TO_NATURE,
    PROMPTS_DIR,
    PROMPT_TAG,
    IncidentSynthesis,
    _check_safe_raw_log,
    _post_json,
    call_with_retries,
    strip_markdown_fences,
    validate_synthesis,
)

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_FORMATS_PATH = ROOT / "data/formats.toml"

RARE_8_KINDS: tuple[str, ...] = (
    "success",
    "other",
    "available",
    "installed",
    "action-needed",
    "redundancy",
    "no-data",
    "deadline",
)

DEDUP_PROMPT_TAG = f"dedup-synth-v2:{PROMPT_TAG}"
ISSUE_PROMPT_TAG = f"issue-synth-v2:{PROMPT_TAG}"
BACKFILL_PROMPT_TAG = f"backfill-synth-v1:{PROMPT_TAG}"

_TOKEN_RE = re.compile(r"[a-z0-9]+")


# ---------------------------------------------------------------------------
# 1. Strict Pydantic Schemas & JSON Schemas
# ---------------------------------------------------------------------------
class DedupSynthesisV2(BaseModel):
    firing_text: str = Field(min_length=10, max_length=400)
    paraphrase_text: str = Field(min_length=10, max_length=400)
    cross_tool_paraphrase_text: str = Field(min_length=10, max_length=400)
    resolved_text: str = Field(min_length=10, max_length=400)
    distinct_negative_text: str = Field(min_length=10, max_length=400)


DEDUP_V2_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "firing_text",
        "paraphrase_text",
        "cross_tool_paraphrase_text",
        "resolved_text",
        "distinct_negative_text",
    ],
    "properties": {
        "firing_text": {"type": "string"},
        "paraphrase_text": {"type": "string"},
        "cross_tool_paraphrase_text": {"type": "string"},
        "resolved_text": {"type": "string"},
        "distinct_negative_text": {"type": "string"},
    },
}


class BackfillItem(BaseModel):
    raw_message: str = Field(min_length=10, max_length=400)
    source_hint: str = Field(min_length=1, max_length=80)


class BackfillBatch(BaseModel):
    items: list[BackfillItem]


BACKFILL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["items"],
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["raw_message", "source_hint"],
                "properties": {
                    "raw_message": {"type": "string"},
                    "source_hint": {"type": "string"},
                },
            },
        }
    },
}


def validate_dedup_v2(item: DedupSynthesisV2) -> None:
    fields = (
        item.firing_text,
        item.paraphrase_text,
        item.cross_tool_paraphrase_text,
        item.resolved_text,
        item.distinct_negative_text,
    )
    for line in fields:
        _check_safe_raw_log(line)
    # Require distinct texts so the model doesn't collapse paraphrase/resolved/negative into copies.
    norms = [re.sub(r"\s+", " ", f).strip().lower() for f in fields]
    if len(set(norms)) < 4:
        raise ValueError("DedupSynthesisV2 fields are too repetitive (expected distinct texts)")


# ---------------------------------------------------------------------------
# 2. Format Catalog Loader (all 151 formats in data/formats.toml)
# ---------------------------------------------------------------------------
def load_format_catalog(path: Path = DEFAULT_FORMATS_PATH) -> list[dict[str, str]]:
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    catalog: list[dict[str, str]] = []
    for tool in data.get("tool", []):
        name = str(tool["name"])
        for fpat, title, summary in tool.get("formats", []):
            catalog.append(
                {
                    "tool": name,
                    "file": str(fpat),
                    "title": str(title),
                    "summary": str(summary),
                    "format_id": f"{name}::{fpat}::{title[:40]}",
                }
            )
    sup = data.get("support", {})
    if sup:
        sname = str(sup.get("name", "endoflife-date/endoflife.date"))
        for bucket in ("before", "after"):
            for title, summary in sup.get(bucket, []):
                catalog.append(
                    {
                        "tool": sname,
                        "file": f"support-{bucket}",
                        "title": str(title),
                        "summary": str(summary),
                        "format_id": f"{sname}::support-{bucket}::{str(title)[:40]}",
                    }
                )
    return catalog


def _stable_id(prefix: str, seed_idx: int, payload: str) -> str:
    h = hashlib.sha256(f"{seed_idx}:{payload}".encode("utf-8")).hexdigest()[:12]
    return f"{prefix}_{seed_idx:05d}_{h}"


# ---------------------------------------------------------------------------
# 3. Append-Only Crash-Safe JSONL Cache
# ---------------------------------------------------------------------------
def load_synth_cache(path: Path) -> dict[tuple[str, str, str], dict[str, Any]]:
    cache: dict[tuple[str, str, str], dict[str, Any]] = {}
    if not path.exists():
        return cache
    skipped = 0
    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                key = (str(rec["seed_id"]), str(rec["prompt_tag"]), str(rec["model_id"]))
            except (json.JSONDecodeError, KeyError, TypeError):
                skipped += 1
                continue
            cache[key] = rec
    if skipped:
        print(f"WARN: skipped {skipped} malformed/partial line(s) in {path}", file=sys.stderr)
    return cache


def append_synth_cache(path: Path, rec: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _write_jsonl_atomic(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)


# ---------------------------------------------------------------------------
# 4. Near-Duplicate Filtering & Token Helpers
# ---------------------------------------------------------------------------
def _token_set(text: str) -> frozenset[str]:
    return frozenset(_TOKEN_RE.findall(text.lower()))


def _is_near_duplicate(toks: frozenset[str], seen_buckets: list[frozenset[str]], threshold: float = 0.90) -> bool:
    if not toks:
        return True
    for prev in seen_buckets:
        if prev == toks:
            return True
        union = len(toks | prev)
        if union > 0 and (len(toks & prev) / union) >= threshold:
            return True
    return False


# ---------------------------------------------------------------------------
# 5. OpenAI-Compatible Strict JSON Caller (with validation retries)
# ---------------------------------------------------------------------------
def build_qwen4_sampling_body(
    base_extra: dict[str, Any] | None = None,
    *,
    thinking: str = "off",
    temperature: float = 0.7,
    max_tokens: int = 512,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return (top_level_fields, extra_body) matching Qwen4-35B-A3B vLLM non-thinking / low-thinking recipes."""
    top_level: dict[str, Any] = {
        "temperature": temperature,
        "top_p": 0.80,
        "presence_penalty": 1.5,
        "max_tokens": max_tokens,
    }
    extra: dict[str, Any] = dict(base_extra or {})
    extra.setdefault("top_k", 20)
    extra.setdefault("min_p", 0.0)
    extra.setdefault("repetition_penalty", 1.0)
    ctk = dict(extra.get("chat_template_kwargs") or {})
    if thinking == "low":
        ctk["enable_thinking"] = True
        top_level["reasoning_effort"] = "low"
    else:
        ctk["enable_thinking"] = False
    extra["chat_template_kwargs"] = ctk
    return top_level, extra


def _call_structured_chat(
    url: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    schema: dict[str, Any],
    schema_name: str,
    validator_cls: type[BaseModel],
    post_validator: Any,
    headers: dict[str, str],
    extra_body: dict[str, Any] | None,
    *,
    temperature: float = 0.7,
    max_tokens: int = 512,
    thinking: str = "off",
    retries: int = 3,
) -> tuple[BaseModel, dict[str, Any]]:
    top_fields, merged_extra = build_qwen4_sampling_body(
        extra_body, thinking=thinking, temperature=temperature, max_tokens=max_tokens
    )
    body: dict[str, Any] = {
        "model": model,
        **top_fields,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": schema_name, "strict": True, "schema": schema},
        },
    }
    body.update(merged_extra)

    def _once() -> tuple[BaseModel, dict[str, Any]]:
        raw = _post_json(url.rstrip("/") + "/v1/chat/completions", body, headers, timeout=90)
        content = str(raw["choices"][0]["message"]["content"])
        parsed = validator_cls.model_validate_json(strip_markdown_fences(content))
        if post_validator is not None:
            post_validator(parsed)
        return parsed, raw

    return call_with_retries(_once, max_retries=retries, base_delay=1.0)


# ---------------------------------------------------------------------------
# 6. Pair Assemblers (with template_hash, incident_id, diversity & degree cap)
# ---------------------------------------------------------------------------
def assemble_dedup_records(
    cached_records: list[dict[str, Any]],
    pp: LogPreprocessor,
    *,
    max_pairs_per_template: int = 8,
    near_dup_threshold: float = 0.92,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    pairs: list[dict[str, Any]] = []
    seen_pair_keys: set[tuple[str, str, float]] = set()
    degree: Counter[str] = Counter()
    seen_toks_by_score: dict[float, list[frozenset[str]]] = {1.0: [], 0.9: [], 0.0: []}
    format_cov: Counter[str] = Counter()
    dropped_dup = 0
    dropped_cap = 0

    for rec in cached_records:
        item = DedupSynthesisV2.model_validate(rec["parsed"])
        inc_id = str(rec["seed_id"])
        src_sys = str(rec.get("source_system", "synth:dedup"))
        seed_fmts = list(rec.get("seed_formats") or [])
        for fid in seed_fmts:
            format_cov[fid] += 1

        candidates = [
            (item.firing_text, item.paraphrase_text, 1.0, "paraphrase"),
            (item.firing_text, item.cross_tool_paraphrase_text, 1.0, "cross_tool_paraphrase"),
            (item.firing_text, item.resolved_text, 0.9, "firing_resolved"),
            (item.firing_text, item.distinct_negative_text, 0.0, "hard_negative_distinct"),
        ]
        for raw_a, raw_b, score, ptype in candidates:
            safe_a = pp.scrub_secrets(raw_a)
            safe_b = pp.scrub_secrets(raw_b)
            ma = pp.mask_message(safe_a)
            mb = pp.mask_message(safe_b)
            ha = template_hash(ma)
            hb = template_hash(mb)
            if ha == hb and score < 0.9:
                dropped_dup += 1
                continue
            pkey = (min(ha, hb), max(ha, hb), float(score))
            if pkey in seen_pair_keys:
                dropped_dup += 1
                continue
            combo_toks = _token_set(f"{ma} || {mb}")
            if _is_near_duplicate(combo_toks, seen_toks_by_score[score], near_dup_threshold):
                dropped_dup += 1
                continue
            if degree[ha] >= max_pairs_per_template or degree[hb] >= max_pairs_per_template:
                dropped_cap += 1
                continue

            seen_pair_keys.add(pkey)
            seen_toks_by_score[score].append(combo_toks)
            degree[ha] += 1
            degree[hb] += 1
            pairs.append(
                {
                    "a": safe_a,
                    "b": safe_b,
                    "score": float(score),
                    "pair_type": ptype,
                    "incident_id": inc_id,
                    "template_hash_a": ha,
                    "template_hash_b": hb,
                    "source_system": src_sys,
                    "seed_formats": seed_fmts,
                }
            )

    by_score = Counter(str(p["score"]) for p in pairs)
    by_type = Counter(p["pair_type"] for p in pairs)
    stats = {
        "scenarios": len(cached_records),
        "pairs_total": len(pairs),
        "by_score": dict(sorted(by_score.items())),
        "by_type": dict(sorted(by_type.items())),
        "unique_formats_covered": len(format_cov),
        "dropped_dup": dropped_dup,
        "dropped_cap": dropped_cap,
    }
    return pairs, stats


def assemble_issue_records(
    cached_records: list[dict[str, Any]],
    pp: LogPreprocessor,
    *,
    seed: int = 42,
    max_pairs_per_template: int = 8,
    near_dup_threshold: float = 0.90,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rng = random.Random(seed)
    pairs: list[dict[str, Any]] = []
    seen_pair_keys: set[tuple[str, str, float]] = set()
    degree: Counter[str] = Counter()
    seen_event_toks: list[frozenset[str]] = []
    format_cov: Counter[str] = Counter()
    all_events: list[tuple[str, str, str, str]] = []  # (incident_id, safe_text, masked_hash, source_sys)
    dropped_dup = 0
    dropped_cap = 0

    def _try_add(
        raw_a: str,
        raw_b: str,
        score: float,
        ptype: str,
        inc_id: str,
        src_sys: str,
        seed_fmts: list[str],
    ) -> bool:
        nonlocal dropped_dup, dropped_cap
        safe_a = pp.scrub_secrets(raw_a)
        safe_b = pp.scrub_secrets(raw_b)
        ma = pp.mask_message(safe_a)
        mb = pp.mask_message(safe_b)
        ha = template_hash(ma)
        hb = template_hash(mb)
        if ha == hb:
            dropped_dup += 1
            return False
        pkey = (min(ha, hb), max(ha, hb), float(score))
        if pkey in seen_pair_keys:
            dropped_dup += 1
            return False
        if degree[ha] >= max_pairs_per_template or degree[hb] >= max_pairs_per_template:
            dropped_cap += 1
            return False
        seen_pair_keys.add(pkey)
        degree[ha] += 1
        degree[hb] += 1
        pairs.append(
            {
                "a": safe_a,
                "b": safe_b,
                "score": float(score),
                "pair_type": ptype,
                "incident_id": inc_id,
                "template_hash_a": ha,
                "template_hash_b": hb,
                "source_system": src_sys,
                "seed_formats": seed_fmts,
            }
        )
        return True

    for rec in cached_records:
        sc = IncidentSynthesis.model_validate(rec["parsed"])
        inc_id = str(rec["seed_id"])
        src_sys = str(rec.get("source_system", "synth:issue"))
        seed_fmts = list(rec.get("seed_formats") or [])
        for fid in seed_fmts:
            format_cov[fid] += 1

        # Deduplicate near-identical positive event lines across scenarios.
        real_pos = []
        for e in sc.positive_events:
            if KIND_TO_NATURE[e.kind] == "none":
                continue
            toks = _token_set(pp.mask_message(e.raw_log))
            if not _is_near_duplicate(toks, seen_event_toks, near_dup_threshold):
                seen_event_toks.append(toks)
                real_pos.append(e)

        for i in range(len(real_pos)):
            for j in range(i + 1, len(real_pos)):
                _try_add(real_pos[i].raw_log, real_pos[j].raw_log, 0.75, "same_incident", inc_id, src_sys, seed_fmts)

        for neg in sc.hard_negatives:
            matches = [e for e in sc.positive_events if e.layer == neg.layer and e.format == neg.format]
            if matches:
                _try_add(
                    matches[0].raw_log,
                    neg.raw_log,
                    0.15,
                    "hard_negative_same_service",
                    inc_id,
                    src_sys,
                    seed_fmts,
                )

        for e in sc.positive_events:
            safe = pp.scrub_secrets(e.raw_log)
            mh = template_hash(pp.mask_message(safe))
            all_events.append((inc_id, safe, mh, src_sys))

    # Balanced cross-incident unrelated negatives (0.0), keeping shared incident_id absent
    # so split_dataset.py can verify cross-incident placement cleanly.
    unique_incs = {x[0] for x in all_events}
    target_zero = max(len(pairs) // 4, 1)
    if len(unique_incs) >= 2:
        added = 0
        attempts = 0
        while added < target_zero and attempts < target_zero * 15:
            attempts += 1
            ia, ta, _, sa = rng.choice(all_events)
            ib, tb, _, sb = rng.choice(all_events)
            if ia != ib and _try_add(ta, tb, 0.0, "cross_incident_negative", f"xneg_{ia}__{ib}", f"{sa}|{sb}", []):
                added += 1

    by_score = Counter(str(p["score"]) for p in pairs)
    by_type = Counter(p["pair_type"] for p in pairs)
    stats = {
        "scenarios": len(cached_records),
        "pairs_total": len(pairs),
        "by_score": dict(sorted(by_score.items())),
        "by_type": dict(sorted(by_type.items())),
        "unique_formats_covered": len(format_cov),
        "dropped_dup": dropped_dup,
        "dropped_cap": dropped_cap,
    }
    return pairs, stats


# ---------------------------------------------------------------------------
# 7. Conditional Rare-Kind Backfill Gap Calculator
# ---------------------------------------------------------------------------
def compute_rare_backfill_gaps(
    labeled_jsonl: list[Path],
    matched_counts_json: Path | None = None,
    *,
    floor: int = 500,
) -> dict[str, int]:
    """Count current totals and return exact remaining deficits under `floor` for the 8 rare kinds."""
    counts: Counter[str] = Counter()
    if matched_counts_json and matched_counts_json.exists():
        data = json.loads(matched_counts_json.read_text(encoding="utf-8"))
        for k, v in (data.get("matched_by_kind") or {}).items():
            counts[str(k)] += int(v)

    for path in labeled_jsonl:
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                k = r.get("kind") or r.get("label")
                if k:
                    counts[str(k)] += int(r.get("row_count", 1))

    return {k: max(0, floor - counts[k]) for k in RARE_8_KINDS}


# ---------------------------------------------------------------------------
# 8. Live Runners (resumable, rotating data/formats.toml slices)
# ---------------------------------------------------------------------------
def _build_dedup_seeds(catalog: list[dict[str, str]], count: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    by_tool: dict[str, list[dict[str, str]]] = {}
    for fmt in catalog:
        by_tool.setdefault(fmt["tool"], []).append(fmt)
    tools = sorted(by_tool)
    if len(tools) < 2:
        raise ValueError("Need at least 2 distinct tools in formats.toml for cross-tool paraphrases")

    neg_directives = (
        "Keep the SAME service/host and tool format, but change the failure condition completely.",
        "Keep the SAME failure condition and tool format, but target a clearly different service, container, or mount point.",
        "Keep similar keywords and metrics, but make it a routine informational/maintenance or unrelated check on the same host.",
    )
    seeds: list[dict[str, Any]] = []
    for idx in range(count):
        slot = idx % 20
        neg_dir = neg_directives[0] if slot < 10 else neg_directives[1] if slot < 17 else neg_directives[2]
        t_a = tools[idx % len(tools)]
        t_b = tools[(idx + 1 + (idx // len(tools))) % len(tools)]
        if t_b == t_a:
            t_b = tools[(idx + 1) % len(tools)]
        fmt_a = by_tool[t_a][(idx // len(tools)) % len(by_tool[t_a])]
        fmt_b = rng.choice(by_tool[t_b])
        sid = _stable_id("dedup", idx, f"{fmt_a['format_id']}|{fmt_b['format_id']}")
        seeds.append(
            {
                "seed_id": sid,
                "source_system": f"{t_a}|{t_b}",
                "seed_formats": [fmt_a["format_id"], fmt_b["format_id"]],
                "prompt": (
                    f"Generate 1 deduplication bundle seeded from these two REAL tool formats.\n"
                    f"Format A ({fmt_a['tool']}): title={fmt_a['title']!r} summary={fmt_a['summary']!r}\n"
                    f"Format B ({fmt_b['tool']}): title={fmt_b['title']!r} summary={fmt_b['summary']!r}\n\n"
                    f"Hard-negative directive: {neg_dir}\n\n"
                    f"Return strict JSON with:\n"
                    f"- firing_text: realistic unmasked firing alert in Format A's style (RFC1918/RFC5737 IPs only, no placeholders like <IP> or {{host}})\n"
                    f"- paraphrase_text: tight paraphrase/value variation of the exact same alert\n"
                    f"- cross_tool_paraphrase_text: same underlying event reported in Format B's distinct style\n"
                    f"- resolved_text: corresponding resolved/recovered notification for the exact same alert & entity\n"
                    f"- distinct_negative_text: alert following the hard-negative directive above that must NOT deduplicate."
                ),
            }
        )
    return seeds


def _build_issue_seeds(
    catalog: list[dict[str, str]],
    count: int,
    seed: int,
    real_templates: list[str] | None = None,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    pool = list(catalog)
    rng.shuffle(pool)
    seeds: list[dict[str, Any]] = []
    for idx in range(count):
        slice_fmts = [pool[(idx * 4 + j) % len(pool)] for j in range(4)]
        extra_seed = f"\nReal stack alert seed: {real_templates[idx % len(real_templates)]}" if real_templates else ""
        fmt_lines = "\n".join(
            f"- {f['tool']}: title={f['title']!r} summary={f['summary']!r}" for f in slice_fmts
        )
        sid = _stable_id("issue", idx, "|".join(f["format_id"] for f in slice_fmts))
        seeds.append(
            {
                "seed_id": sid,
                "source_system": "synth:issue",
                "seed_formats": [f["format_id"] for f in slice_fmts],
                "prompt": (
                    f"Generate 1 realistic cross-service cascading incident scenario inspired by these rotating tool formats:\n"
                    f"{fmt_lines}{extra_seed}\n\n"
                    f"Rules:\n"
                    f"- 4 to 6 positive_events across at least 4 distinct layers sharing ONE root cause (no pre-masked <IP>/<NUM>, use RFC1918/RFC5737 IPs only).\n"
                    f"- Exactly 6 hard_negatives sharing (layer, format) with positive_events but caused by UNRELATED faults (e.g. disk full vs auth brute-force).\n"
                    f"- Keep root_kind and event kinds strictly in: {', '.join(KIND_LABELS)}."
                ),
            }
        )
    return seeds


def _run_pool(
    seeds: list[dict[str, Any]],
    *,
    prompt_tag: str,
    model_cfg: dict[str, Any],
    url: str,
    headers: dict[str, str],
    system_prompt: str,
    schema: dict[str, Any],
    schema_name: str,
    validator_cls: type[BaseModel],
    post_validator: Any,
    cache_path: Path,
    parallel: int,
    temperature: float,
    max_tokens: int = 512,
    thinking: str = "off",
    retries: int,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    cache = load_synth_cache(cache_path)
    model_id = str(model_cfg["model"])
    extra_body = model_cfg.get("body")
    stats = {"total": len(seeds), "cache_hits": 0, "generated": 0, "dropped_malformed": 0}
    completed: list[dict[str, Any]] = []
    todo: list[dict[str, Any]] = []

    for s in seeds:
        key = (s["seed_id"], prompt_tag, model_id)
        if key in cache:
            stats["cache_hits"] += 1
            completed.append(cache[key])
        else:
            todo.append(s)

    if todo:
        def _one(s: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
            try:
                parsed, raw = _call_structured_chat(
                    url,
                    model_id,
                    system_prompt,
                    s["prompt"],
                    schema,
                    schema_name,
                    validator_cls,
                    post_validator,
                    headers,
                    extra_body,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    thinking=thinking,
                    retries=retries,
                )
                return {
                    "seed_id": s["seed_id"],
                    "prompt_tag": prompt_tag,
                    "model_id": model_id,
                    "source_system": s["source_system"],
                    "seed_formats": s["seed_formats"],
                    "parsed": parsed.model_dump(),
                    "created_at": datetime.now(timezone.utc).isoformat(),
                }, None
            except Exception as exc:
                return None, f"{s['seed_id']}: {type(exc).__name__}: {str(exc)[:180]}"

        with ThreadPoolExecutor(max_workers=parallel) as pool:
            futs = [pool.submit(_one, s) for s in todo]
            for idx, fut in enumerate(as_completed(futs), start=1):
                rec, err = fut.result()
                if rec is not None:
                    append_synth_cache(cache_path, rec)
                    completed.append(rec)
                    stats["generated"] += 1
                else:
                    stats["dropped_malformed"] += 1
                    if stats["dropped_malformed"] <= 20:
                        print(f"WARN: dropped ({stats['dropped_malformed']}): {err}", file=sys.stderr)
                if idx % 25 == 0 or idx == len(todo):
                    print(f"  progress {idx}/{len(todo)} (ok={stats['generated']}, drop={stats['dropped_malformed']})", flush=True)

    return completed, stats


def main() -> None:
    p = argparse.ArgumentParser(description="Resumable qwen4-35b-a3b synthesis for dedup/issue pairs and rare-kind backfills.")
    p.add_argument("--mode", choices=["dedup", "issue", "backfill"], required=True)
    p.add_argument("--labeler", default="qwen4-35b", help="Labeler name from pipeline.toml / local.toml.")
    p.add_argument("--formats", default=str(DEFAULT_FORMATS_PATH))
    p.add_argument("--count", type=int, default=300, help="Number of dedup bundles or incident scenarios to synthesize.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--parallel", type=int, default=8)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--thinking", choices=["off", "low"], default="off", help="Qwen4 thinking mode (off=fast non-thinking recipe).")
    p.add_argument("--max-tokens", type=int, default=None, help="Override max_tokens (defaults: 512 dedup/backfill, 1024 issue).")
    p.add_argument("--retries", type=int, default=3)
    p.add_argument("--max-pairs-per-template", type=int, default=int(SHARED.get("encoder", {}).get("max_pairs_per_template", 8)))
    p.add_argument("--seed-templates", default=None, help="Optional JSONL of real templates to rotate into issue scenarios.")
    p.add_argument("--cache", default=None)
    p.add_argument("--out", default=None)
    # Backfill-specific options
    p.add_argument("--labeled", action="append", default=[], help="Labeled JSONL(s) to count before backfilling.")
    p.add_argument("--matched-counts", default=None, help="matched_counts.json from rough.py extraction.")
    p.add_argument("--floor", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=10)
    p.add_argument("--check-gaps-only", action="store_true")
    args = p.parse_args()

    pp = LogPreprocessor()
    if args.mode == "backfill":
        gaps = compute_rare_backfill_gaps(
            [Path(x) for x in args.labeled],
            Path(args.matched_counts) if args.matched_counts else None,
            floor=args.floor,
        )
        total_gap = sum(gaps.values())
        print(json.dumps({"floor": args.floor, "gaps": gaps, "total_gap": total_gap}, indent=2))
        if args.check_gaps_only or total_gap == 0:
            return
        cache_path = Path(args.cache or "data/labels/synth_backfill_cache.jsonl")
        out_path = Path(args.out or "data/labels/v1_rare_backfill.jsonl")
        seeds: list[dict[str, Any]] = []
        for kind, deficit in sorted(gaps.items()):
            if deficit <= 0:
                continue
            n_batches = (deficit + args.batch_size - 1) // args.batch_size
            for b in range(n_batches):
                need = min(args.batch_size, deficit - b * args.batch_size)
                seeds.append(
                    {
                        "seed_id": _stable_id(f"bf_{kind}", b, str(need)),
                        "source_system": f"backfill:{kind}",
                        "seed_formats": [],
                        "kind": kind,
                        "prompt": (
                            f"Generate exactly {need} diverse, realistic, unmasked operational alerts/logs "
                            f"strictly belonging to AlertFold kind `{kind}` (nature `{KIND_TO_NATURE[kind]}`). "
                            f"Use varied tool styles (Kubernetes, Prometheus, Nginx, PostgreSQL, Zabbix, backups, CI/CD, Linux). "
                            f"Do NOT include placeholders like <IP> or <NUM>; use RFC1918/RFC5737 IPs only."
                        ),
                    }
                )
        sys_p = "You are a senior SRE generating realistic synthetic operational alerts. Return ONLY valid JSON."
        model_cfg = SHARED["labelers"][args.labeler]
        with endpoint(args.labeler) as (url, headers):
            recs, st = _run_pool(
                seeds,
                prompt_tag=BACKFILL_PROMPT_TAG,
                model_cfg=model_cfg,
                url=url,
                headers=headers,
                system_prompt=sys_p,
                schema=BACKFILL_SCHEMA,
                schema_name="rare_backfill_v1",
                validator_cls=BackfillBatch,
                post_validator=lambda b: [_check_safe_raw_log(it.raw_message) for it in b.items],
                cache_path=cache_path,
                parallel=args.parallel,
                temperature=args.temperature,
                max_tokens=args.max_tokens or 512,
                thinking=args.thinking,
                retries=args.retries,
            )
        rows = []
        for rec in recs:
            kind = str(rec["source_system"]).split(":", 1)[1]
            for it in rec["parsed"]["items"]:
                safe = pp.scrub_secrets(it["raw_message"])
                masked = pp.mask_message(safe)
                rows.append(
                    {
                        "template_hash": template_hash(masked),
                        "raw_message": safe,
                        "masked_template": masked,
                        "kind": kind,
                        "nature": KIND_TO_NATURE[kind],
                        "also": None,
                        "source_system": f"backfill:{it['source_hint']}",
                        "synthetic_source": "qwen4_backfill",
                    }
                )
        _write_jsonl_atomic(out_path, rows)
        print(json.dumps({"run": st, "wrote_rows": len(rows), "out": str(out_path)}, indent=2))
        return

    catalog = load_format_catalog(Path(args.formats))
    model_cfg = SHARED["labelers"][args.labeler]
    if args.mode == "dedup":
        cache_path = Path(args.cache or "data/labels/synth_dedup_cache.jsonl")
        out_path = Path(args.out or "data/labels/v1_dedup_pairs.jsonl")
        seeds = _build_dedup_seeds(catalog, args.count, args.seed)
        sys_p = "You are a senior SRE creating realistic alert deduplication training pairs. Return ONLY valid JSON."
        with endpoint(args.labeler) as (url, headers):
            recs, st = _run_pool(
                seeds,
                prompt_tag=DEDUP_PROMPT_TAG,
                model_cfg=model_cfg,
                url=url,
                headers=headers,
                system_prompt=sys_p,
                schema=DEDUP_V2_SCHEMA,
                schema_name="dedup_synthesis_v2",
                validator_cls=DedupSynthesisV2,
                post_validator=validate_dedup_v2,
                cache_path=cache_path,
                parallel=args.parallel,
                temperature=args.temperature,
                max_tokens=args.max_tokens or 512,
                thinking=args.thinking,
                retries=args.retries,
            )
        pairs, pstats = assemble_dedup_records(recs, pp, max_pairs_per_template=args.max_pairs_per_template)
        _write_jsonl_atomic(out_path, pairs)
        print(json.dumps({"run": st, "assembled": pstats, "out": str(out_path)}, indent=2))
        return

    # mode == "issue"
    cache_path = Path(args.cache or "data/labels/synth_issue_cache.jsonl")
    out_path = Path(args.out or "data/labels/v1_issue_pairs.jsonl")
    real_tpls = None
    if args.seed_templates and Path(args.seed_templates).exists():
        real_tpls = [
            str(json.loads(ln).get("raw_message") or "")
            for ln in Path(args.seed_templates).open(encoding="utf-8")
            if ln.strip()
        ]
        real_tpls = [t for t in real_tpls if t]
    seeds = _build_issue_seeds(catalog, args.count, args.seed, real_tpls)
    inc_schema = json.loads((PROMPTS_DIR / "incident_synthesis_v1.json").read_text(encoding="utf-8"))
    sys_p = "You are a Principal Distributed Systems Engineer generating cross-service cascading incident logs. Return ONLY valid JSON."
    with endpoint(args.labeler) as (url, headers):
        recs, st = _run_pool(
            seeds,
            prompt_tag=ISSUE_PROMPT_TAG,
            model_cfg=model_cfg,
            url=url,
            headers=headers,
            system_prompt=sys_p,
            schema=inc_schema,
            schema_name="incident_synthesis_v1",
            validator_cls=IncidentSynthesis,
            post_validator=validate_synthesis,
            cache_path=cache_path,
            parallel=args.parallel,
            temperature=args.temperature,
            max_tokens=args.max_tokens or 1024,
            thinking=args.thinking,
            retries=args.retries,
        )
    pairs, pstats = assemble_issue_records(recs, pp, seed=args.seed, max_pairs_per_template=args.max_pairs_per_template)
    _write_jsonl_atomic(out_path, pairs)
    print(json.dumps({"run": st, "assembled": pstats, "out": str(out_path)}, indent=2))


if __name__ == "__main__":
    main()
