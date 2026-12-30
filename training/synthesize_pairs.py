"""Resumable local qwen4-35b-a3b synthesis for dedup_pairs, issue_pairs, and rare-kind backfills.

Reuses AlertFold's exact preprocessor, secret/PII checks, KINDS.md taxonomy, and data/formats.toml
rotation while keeping append-only fsync'd JSONL caches keyed by (seed_id, prompt_tag, model_id).
"""

from __future__ import annotations

import argparse
import hashlib
import json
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
from paths import append_jsonl, safe_path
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


ISSUE_LAYERS = ("hardware", "storage", "network", "database", "runtime", "application", "edge", "security")
ISSUE_ARCHETYPES: tuple[str, ...] = (
    "disk_or_wal_exhaustion",
    "connection_pool_saturation",
    "tls_or_mtls_expiry",
    "dns_or_service_discovery_failure",
    "bad_deploy_crashloop",
    "queue_or_broker_backpressure",
    "network_partition_or_bgp_flap",
    "credential_or_secret_rotation_mismatch",
    "hardware_storage_degradation",
    "rate_limit_or_ddos_saturation",
    "clock_skew_or_ntp_drift",
    "external_dependency_brownout",
)
HARD_NEG_ANGLES: tuple[str, ...] = (
    "security/auth_noise",
    "cert_or_eol_deadline",
    "backup_or_cron_unrelated",
    "package_or_update_available",
    "unrelated_resource_or_mount",
    "telemetry_no_data_or_scrape_config",
)
STACK_HINTS: tuple[str, ...] = (
    "payments / kubernetes",
    "media-pipeline / bare-metal",
    "auth-gateway / docker-swarm",
    "home-lab / proxmox",
    "analytics / postgres-redis",
)

ISSUE_CLUSTER_SYSTEM_PROMPT = (
    "You are a senior SRE generating realistic multi-tool observability incidents to train an incident-correlation encoder.\n"
    "Given a failure archetype, an optional seed alert, and 4 monitoring tool formats from formats.toml, return strictly valid JSON matching the schema.\n\n"
    "Rules for incident_alerts (target correlation score = 0.75):\n"
    "1. Generate 3-4 alerts from ONE real cascading incident matching the requested failure archetype.\n"
    "2. Spread alerts across DIFFERENT layers and DIFFERENT formats from the 4 provided formats (e.g., storage/DB root cause -> application errors -> ingress/uptime probe).\n"
    "3. Use realistic causal propagation: alerts should describe connected symptoms of the same outage, NOT duplicate copies of the same metric.\n"
    "4. NEVER use kind=\"success\" or kind=\"other\" inside incident_alerts (every incident alert must be an active fault, degradation, threshold breach, or outage).\n\n"
    "Rules for same_service_hard_negatives (target correlation score = 0.15):\n"
    "1. Generate 2-3 alerts that share the EXACT same primary_service, host/node, cluster/namespace, and monitoring tool formats as incident_alerts, so lexical overlap is high.\n"
    "2. Each hard negative MUST stem from a completely unrelated root cause (e.g., TLS cert expiring in 14 days, SSH/auth brute-force attempts, scheduled backup failure, package/image update available, deprecated API/EOL notice, unrelated cron job failure, or an unrelated mount/queue).\n"
    "3. Never reference the main incident's root cause or symptoms inside a hard negative.\n\n"
    "Formatting & Data Hygiene Rules:\n"
    "- Write authentic, RAW, UNMASKED alert payloads faithful to each format's brackets, key=value syntax, severity prefixes, and punctuation.\n"
    "- DO NOT emit pre-masked placeholders like <IP>, <HOST>, <ID>, <NUM>, or <UUID>.\n"
    "- Use ONLY synthetic safe addresses: RFC1918 (10.x.x.x, 172.16-31.x.x, 192.168.x.x) or RFC5737 (192.0.2.x, 198.51.100.x, 203.0.113.x), fictional domains (*.internal, *.example.com), and realistic synthetic service/host names.\n"
    "- Keep each alert concise (1-3 lines) and vary phrasing, metrics, and naming across alerts. Output JSON only."
)


class SharedAnchors(BaseModel):
    environment: str = Field(min_length=1, max_length=80)
    primary_service: str = Field(min_length=1, max_length=80)
    host_or_node: str = Field(min_length=1, max_length=80)


class IssueClusterAlert(BaseModel):
    format_name: str = Field(min_length=1, max_length=120)
    layer: str = Field(min_length=1, max_length=40)
    service: str = Field(min_length=1, max_length=80)
    kind: str = Field(min_length=1, max_length=40)
    text: str = Field(min_length=10, max_length=500)


class IssueClusterHardNegative(BaseModel):
    format_name: str = Field(min_length=1, max_length=120)
    layer: str = Field(min_length=1, max_length=40)
    service: str = Field(min_length=1, max_length=80)
    kind: str = Field(min_length=1, max_length=40)
    unrelated_cause: str = Field(min_length=5, max_length=200)
    text: str = Field(min_length=10, max_length=500)


class IssueClusterBundle(BaseModel):
    root_cause_chain: str = Field(min_length=10, max_length=600)
    shared_anchors: SharedAnchors
    incident_alerts: list[IssueClusterAlert]
    same_service_hard_negatives: list[IssueClusterHardNegative]


# Portable strict JSON Schema (no minItems/maxItems; cardinality enforced in validate_issue_cluster).
ISSUE_CLUSTER_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "root_cause_chain",
        "shared_anchors",
        "incident_alerts",
        "same_service_hard_negatives",
    ],
    "properties": {
        "root_cause_chain": {"type": "string"},
        "shared_anchors": {
            "type": "object",
            "additionalProperties": False,
            "required": ["environment", "primary_service", "host_or_node"],
            "properties": {
                "environment": {"type": "string"},
                "primary_service": {"type": "string"},
                "host_or_node": {"type": "string"},
            },
        },
        "incident_alerts": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["format_name", "layer", "service", "kind", "text"],
                "properties": {
                    "format_name": {"type": "string"},
                    "layer": {"type": "string", "enum": list(ISSUE_LAYERS)},
                    "service": {"type": "string"},
                    "kind": {"type": "string", "enum": [k for k in KIND_LABELS if k not in ("success", "other")]},
                    "text": {"type": "string"},
                },
            },
        },
        "same_service_hard_negatives": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["format_name", "layer", "service", "kind", "unrelated_cause", "text"],
                "properties": {
                    "format_name": {"type": "string"},
                    "layer": {"type": "string", "enum": list(ISSUE_LAYERS)},
                    "service": {"type": "string"},
                    "kind": {"type": "string", "enum": list(KIND_LABELS)},
                    "unrelated_cause": {"type": "string"},
                    "text": {"type": "string"},
                },
            },
        },
    },
}


def validate_issue_cluster(bundle: IssueClusterBundle) -> None:
    if not (3 <= len(bundle.incident_alerts) <= 4):
        raise ValueError(f"incident_alerts must have 3..4 items, got {len(bundle.incident_alerts)}")
    if not (2 <= len(bundle.same_service_hard_negatives) <= 3):
        raise ValueError(
            f"same_service_hard_negatives must have 2..3 items, got {len(bundle.same_service_hard_negatives)}"
        )
    for a in bundle.incident_alerts:
        if a.kind in ("success", "other") or a.kind not in KIND_TO_NATURE:
            raise ValueError(f"incident_alerts kind must be active fault (not success/other), got {a.kind!r}")
        if a.layer not in ISSUE_LAYERS:
            raise ValueError(f"Unknown layer: {a.layer!r}")
        _check_safe_raw_log(a.text)
    for n in bundle.same_service_hard_negatives:
        if n.kind not in KIND_TO_NATURE:
            raise ValueError(f"Unknown hard_negative kind: {n.kind!r}")
        if n.layer not in ISSUE_LAYERS:
            raise ValueError(f"Unknown hard_negative layer: {n.layer!r}")
        _check_safe_raw_log(n.text)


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
    append_jsonl(path, rec)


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
            (item.paraphrase_text, item.distinct_negative_text, 0.0, "hard_negative_paraphrase"),
            (item.cross_tool_paraphrase_text, item.distinct_negative_text, 0.0, "hard_negative_cross_tool"),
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
            ia, ta, _, sa = rng.choice(all_events)  # NOSONAR: repeatable sampling, not a secret
            ib, tb, _, sb = rng.choice(all_events)  # NOSONAR: repeatable sampling, not a secret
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
def compute_rare_backfill_stats(
    labeled_jsonl: list[Path],
    matched_counts_json: Path | None = None,
    *,
    floor: int = 500,
) -> tuple[dict[str, int], dict[str, Any]]:
    """Compute rare-8 backfill deficits gated on unique templates, logging row_count skew alongside.

    Uses `matched_unique_by_kind` when present in `matched_counts_json`; otherwise falls back to
    `matched_by_kind` and emits a clear unit warning so row_count vs. unique-template mismatches
    are never silent.
    """
    unique_counts: Counter[str] = Counter()
    row_counts: Counter[str] = Counter()
    matched_unit = "none"
    warn_matched_unit: str | None = None

    if matched_counts_json and matched_counts_json.exists():
        data = json.loads(matched_counts_json.read_text(encoding="utf-8"))
        if isinstance(data.get("matched_unique_by_kind"), dict):
            matched_unit = "matched_unique_by_kind"
            for k, v in data["matched_unique_by_kind"].items():
                unique_counts[str(k)] += int(v)
            for k, v in (data.get("matched_by_kind") or data["matched_unique_by_kind"]).items():
                row_counts[str(k)] += int(v)
        elif isinstance(data.get("matched_by_kind"), dict):
            matched_unit = "matched_by_kind_rows_fallback"
            warn_matched_unit = (
                "matched_counts.json lacks 'matched_unique_by_kind'; using 'matched_by_kind' "
                "(row-level counts) as baseline while deduplicating --labeled by template_hash."
            )
            for k, v in data["matched_by_kind"].items():
                unique_counts[str(k)] += int(v)
                row_counts[str(k)] += int(v)

    # Deduplicate overlapping hashes across all --labeled files (later file wins on conflict).
    hash_to_kind: dict[str, str] = {}
    hash_to_rc: dict[str, int] = {}
    unhashed_unique: Counter[str] = Counter()
    unhashed_rows: Counter[str] = Counter()
    overlaps = 0

    for path in labeled_jsonl:
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                k = r.get("kind") or r.get("label")
                if not k:
                    continue
                ks = str(k)
                rc = int(r.get("row_count", 1))
                th = r.get("template_hash") or r.get("item_hash") or r.get("hash")
                if th:
                    ths = str(th)
                    if ths in hash_to_kind:
                        overlaps += 1
                    hash_to_kind[ths] = ks
                    hash_to_rc[ths] = rc
                else:
                    unhashed_unique[ks] += 1
                    unhashed_rows[ks] += rc

    for ths, ks in hash_to_kind.items():
        unique_counts[ks] += 1
        row_counts[ks] += hash_to_rc[ths]
    for ks, n in unhashed_unique.items():
        unique_counts[ks] += n
    for ks, n in unhashed_rows.items():
        row_counts[ks] += n

    gaps = {k: max(0, floor - unique_counts[k]) for k in RARE_8_KINDS}
    per_kind = {
        k: {
            "unique_templates": unique_counts[k],
            "row_count": row_counts[k],
            "deficit": gaps[k],
        }
        for k in RARE_8_KINDS
    }
    stats: dict[str, Any] = {
        "matched_unit": matched_unit,
        "overlap_hashes_deduped": overlaps,
        "per_kind": per_kind,
    }
    if warn_matched_unit:
        stats["warning"] = warn_matched_unit
    return gaps, stats


def compute_rare_backfill_gaps(
    labeled_jsonl: list[Path],
    matched_counts_json: Path | None = None,
    *,
    floor: int = 500,
) -> dict[str, int]:
    """Count unique templates per rare kind and return remaining deficits under `floor`."""
    gaps, _ = compute_rare_backfill_stats(labeled_jsonl, matched_counts_json, floor=floor)
    return gaps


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
        fmt_b = rng.choice(by_tool[t_b])  # NOSONAR: repeatable sampling, not a secret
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


def assemble_issue_cluster_records(
    cached_records: list[dict[str, Any]],
    pp: LogPreprocessor,
    *,
    seed: int = 42,
    max_pairs_per_template: int = 8,
    near_dup_threshold: float = 0.80,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Unpack IssueClusterBundle records into 0.75 / 0.15 / 0.0 pairs with Jaccard <= 0.80 & anchor checks."""
    rng = random.Random(seed)
    pairs: list[dict[str, Any]] = []
    seen_pair_keys: set[tuple[str, str, float]] = set()
    degree: Counter[str] = Counter()
    format_cov: Counter[str] = Counter()
    all_inc_events: list[tuple[str, str, str]] = []  # (incident_id, safe_text, src_sys)
    dropped_dup = 0
    dropped_cap = 0
    dropped_guard = 0

    def _jaccard(a: str, b: str) -> float:
        ta, tb = _token_set(a), _token_set(b)
        if not ta or not tb:
            return 1.0
        return len(ta & tb) / len(ta | tb)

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
        if ha == hb or _jaccard(ma, mb) > near_dup_threshold:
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
        bundle = IssueClusterBundle.model_validate(rec["parsed"])
        inc_id = str(rec["seed_id"])
        src_sys = str(rec.get("source_system", "synth:issue"))
        seed_fmts = list(rec.get("seed_formats") or [])
        for fid in seed_fmts:
            format_cov[fid] += 1

        pos = [a for a in bundle.incident_alerts if a.kind not in ("success", "other")]
        distinct_fmts = len({a.format_name for a in pos})

        # 0.75: all unordered positive pairs within incident_alerts
        for i in range(len(pos)):
            for j in range(i + 1, len(pos)):
                if distinct_fmts >= 3 and pos[i].format_name == pos[j].format_name:
                    dropped_guard += 1
                    continue
                _try_add(pos[i].text, pos[j].text, 0.75, "same_incident", inc_id, src_sys, seed_fmts)

        # 0.15: require shared primary_service or host_or_node token overlap
        anchor_toks = _token_set(f"{bundle.shared_anchors.primary_service} {bundle.shared_anchors.host_or_node}")
        neg_candidates = []
        for a in pos:
            for n in bundle.same_service_hard_negatives:
                if anchor_toks and not (_token_set(n.text) & anchor_toks) and not (
                    _token_set(f"{n.service} {a.service}") & anchor_toks
                ):
                    dropped_guard += 1
                    continue
                neg_candidates.append((a, n))
        rng.shuffle(neg_candidates)  # NOSONAR: repeatable sampling, not a secret
        added_neg = 0
        for a, n in neg_candidates:
            if added_neg >= 6:
                break
            if _try_add(a.text, n.text, 0.15, "hard_negative_same_service", inc_id, src_sys, seed_fmts):
                added_neg += 1

        for a in pos:
            all_inc_events.append((inc_id, pp.scrub_secrets(a.text), src_sys))

    # 0.0: deterministic cross-incident negatives (~3-4 per scenario, capped by total)
    unique_incs = {x[0] for x in all_inc_events}
    target_zero = max(len(cached_records) * 3, 1)
    if len(unique_incs) >= 2:
        added_z = 0
        attempts = 0
        while added_z < target_zero and attempts < target_zero * 15:
            attempts += 1
            ia, ta, sa = rng.choice(all_inc_events)  # NOSONAR: repeatable sampling, not a secret
            ib, tb, sb = rng.choice(all_inc_events)  # NOSONAR: repeatable sampling, not a secret
            if ia != ib and _try_add(ta, tb, 0.0, "cross_incident_negative", f"xneg_{ia}__{ib}", f"{sa}|{sb}", []):
                added_z += 1

    by_score = Counter(str(p["score"]) for p in pairs)
    by_type = Counter(p["pair_type"] for p in pairs)
    return pairs, {
        "scenarios": len(cached_records),
        "pairs_total": len(pairs),
        "by_score": dict(sorted(by_score.items())),
        "by_type": dict(sorted(by_type.items())),
        "unique_formats_covered": len(format_cov),
        "dropped_dup": dropped_dup,
        "dropped_cap": dropped_cap,
        "dropped_guard": dropped_guard,
    }


def _build_issue_seeds(
    catalog: list[dict[str, str]],
    count: int,
    seed: int,
    real_templates: list[str] | None = None,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    pool = list(catalog)
    rng.shuffle(pool)  # NOSONAR: repeatable sampling, not a secret
    seeds: list[dict[str, Any]] = []
    for idx in range(count):
        archetype = ISSUE_ARCHETYPES[idx % len(ISSUE_ARCHETYPES)]
        hard_neg_angle = HARD_NEG_ANGLES[idx % len(HARD_NEG_ANGLES)]
        stack_hint = STACK_HINTS[(idx // len(ISSUE_ARCHETYPES) + idx) % len(STACK_HINTS)]
        slice_fmts = [pool[(idx * 4 + j) % len(pool)] for j in range(4)]
        seed_txt = real_templates[idx % len(real_templates)] if real_templates else "None"
        fmt_lines = "\n".join(
            f"{j + 1}. [{f['format_id']}] {f['title']} — {f['summary']}".strip()
            for j, f in enumerate(slice_fmts)
        )
        sid = _stable_id("inc", idx, f"{archetype}|{'|'.join(f['format_id'] for f in slice_fmts)}")
        seeds.append(
            {
                "seed_id": sid,
                "source_system": f"synth:issue:{archetype}",
                "seed_formats": [f["format_id"] for f in slice_fmts],
                "prompt": (
                    f"Scenario seed:\n"
                    f"- archetype: {archetype}\n"
                    f"- stack_hint: {stack_hint}\n"
                    f"- optional_seed_alert (anchor style/service if provided, do not copy verbatim):\n"
                    f'"""\n{seed_txt}\n"""\n\n'
                    f"4-format slice from data/formats.toml (use distinct formats across incident_alerts):\n"
                    f"{fmt_lines}\n\n"
                    f"Hard-negative angle to include: {hard_neg_angle}"
                ),
            }
        )
    return seeds


def _has_all_items(parsed: dict[str, Any], seed: dict[str, Any]) -> bool:
    return len(parsed.get("items") or []) >= seed.get("expected_items", 0)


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
    completed: dict[str, dict[str, Any]] = {}
    todo: list[dict[str, Any]] = []

    for s in seeds:
        key = (s["seed_id"], prompt_tag, model_id)
        if key in cache and _has_all_items(cache[key]["parsed"], s):
            stats["cache_hits"] += 1
            completed[s["seed_id"]] = cache[key]
        else:
            todo.append(s)

    if todo:
        def _one(s: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
            def _validate(parsed: BaseModel) -> None:
                post_validator(parsed)
                if not _has_all_items(parsed.model_dump(), s):
                    raise ValueError(f"fewer than the {s['expected_items']} items asked for")

            try:
                parsed, raw = _call_structured_chat(
                    url,
                    model_id,
                    system_prompt,
                    s["prompt"],
                    schema,
                    schema_name,
                    validator_cls,
                    _validate,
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
                    completed[rec["seed_id"]] = rec
                    stats["generated"] += 1
                else:
                    stats["dropped_malformed"] += 1
                    if stats["dropped_malformed"] <= 20:
                        print(f"WARN: dropped ({stats['dropped_malformed']}): {err}", file=sys.stderr)
                if idx % 25 == 0 or idx == len(todo):
                    print(f"  progress {idx}/{len(todo)} (ok={stats['generated']}, drop={stats['dropped_malformed']})", flush=True)

    # In the order of the seeds: which duplicates are dropped later depends on it.
    return [completed[s["seed_id"]] for s in seeds if s["seed_id"] in completed], stats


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
        gaps, gap_stats = compute_rare_backfill_stats(
            [safe_path(x) for x in args.labeled],
            safe_path(args.matched_counts) if args.matched_counts else None,
            floor=args.floor,
        )
        total_gap = sum(gaps.values())
        print(
            json.dumps(
                {
                    "floor": args.floor,
                    "gate_metric": "unique_templates",
                    "matched_unit": gap_stats["matched_unit"],
                    "overlap_hashes_deduped": gap_stats["overlap_hashes_deduped"],
                    "gaps": gaps,
                    "total_gap": total_gap,
                    "per_kind": gap_stats["per_kind"],
                    **({"warning": gap_stats["warning"]} if "warning" in gap_stats else {}),
                },
                indent=2,
            )
        )
        if args.check_gaps_only or total_gap == 0:
            return
        cache_path = safe_path(args.cache or "data/labels/synth_backfill_cache.jsonl")
        out_path = safe_path(args.out or "data/labels/v1_rare_backfill.jsonl")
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
                        "expected_items": need,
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
                max_tokens=args.max_tokens or 2048,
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

    catalog = load_format_catalog(safe_path(args.formats))
    model_cfg = SHARED["labelers"][args.labeler]
    if args.mode == "dedup":
        cache_path = safe_path(args.cache or "data/labels/synth_dedup_cache.jsonl")
        out_path = safe_path(args.out or "data/labels/v1_dedup_pairs.jsonl")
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
                max_tokens=args.max_tokens or 2048,
                thinking=args.thinking,
                retries=args.retries,
            )
        pairs, pstats = assemble_dedup_records(recs, pp, max_pairs_per_template=args.max_pairs_per_template)
        _write_jsonl_atomic(out_path, pairs)
        print(json.dumps({"run": st, "assembled": pstats, "out": str(out_path)}, indent=2))
        return

    # mode == "issue"
    cache_path = safe_path(args.cache or "data/labels/synth_issue_cache.jsonl")
    out_path = safe_path(args.out or "data/labels/v1_issue_pairs.jsonl")
    real_tpls = None
    seed_templates = safe_path(args.seed_templates) if args.seed_templates else None
    if seed_templates and seed_templates.exists():
        real_tpls = [
            str(json.loads(ln).get("raw_message") or "")
            for ln in seed_templates.open(encoding="utf-8")
            if ln.strip()
        ]
        real_tpls = [t for t in real_tpls if t]
    seeds = _build_issue_seeds(catalog, args.count, args.seed, real_tpls)
    issue_max_tok = args.max_tokens or (2560 if args.thinking == "low" else 2048)
    with endpoint(args.labeler) as (url, headers):
        recs, st = _run_pool(
            seeds,
            prompt_tag=ISSUE_PROMPT_TAG,
            model_cfg=model_cfg,
            url=url,
            headers=headers,
            system_prompt=ISSUE_CLUSTER_SYSTEM_PROMPT,
            schema=ISSUE_CLUSTER_JSON_SCHEMA,
            schema_name="issue_cluster_bundle",
            validator_cls=IssueClusterBundle,
            post_validator=validate_issue_cluster,
            cache_path=cache_path,
            parallel=args.parallel,
            temperature=args.temperature,
            max_tokens=issue_max_tok,
            thinking=args.thinking,
            retries=args.retries,
        )
    pairs, pstats = assemble_issue_cluster_records(recs, pp, seed=args.seed, max_pairs_per_template=args.max_pairs_per_template)
    _write_jsonl_atomic(out_path, pairs)
    print(json.dumps({"run": st, "assembled": pstats, "out": str(out_path)}, indent=2))


if __name__ == "__main__":
    main()
