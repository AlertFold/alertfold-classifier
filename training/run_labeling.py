"""Resumable, Pydantic-validated 22-kind consensus labeling, arbiter, and pair assembly pipeline."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import http.server
import json
import math
import os
import random
import re
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from ipaddress import ip_address, ip_network
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from config import SHARED, endpoint
from log_preprocessor import LogPreprocessor, template_hash
from paths import append_jsonl, safe_path
from taxonomy import KIND_LABELS, KIND_TO_NATURE

KIND_VALUES = Literal[
    "down", "unreachable", "no-data",
    "capacity", "slow", "errors", "redundancy", "hardware",
    "attack", "intrusion", "sensitive-change",
    "software-flaw", "misconfiguration",
    "available", "installed", "end-of-support",
    "job-failed", "deploy-failed", "deadline", "action-needed",
    "success", "other",
]
NATURE_VALUES = Literal[
    "outage", "degradation", "security", "vulnerability", "update", "task", "none",
]
CONFIDENCE_VALUES = Literal["high", "medium", "low"]
FORMAT_VALUES = Literal[
    "nginx", "envoy", "k8s_event", "json_log",
    "stack_trace", "db_log", "prometheus_alert", "syslog",
]

ROOT = Path(__file__).resolve().parent.parent
KINDS_GUIDE_PATH = ROOT / "data/KINDS.md"
PROMPTS_DIR = ROOT / "training/prompts"

PROMPT_TAG = str(SHARED.get("encoder", {}).get("prompt_tag", "kinds-v3"))
PROMPT_TIGHTENINGS = (
    "Use other ONLY as a last resort when the text is clearly not an operational problem, update, "
    "vulnerability, security event, or actionable task. If any specific kind fits, always choose "
    "the specific kind over other.\n"
    "misconfiguration, end-of-support, hardware, and errors are never other.\n"
    "The word 'deployment' alone does not make an alert deploy-failed: 0/N replicas ready is down, "
    "fewer than wanted (e.g. 2/3) is redundancy, and deploy-failed is only for a failed build, "
    "rollout, upgrade, or config load.\n"
    "Scrape/collector failures and stopped data feeds are no-data, not down or other; failed "
    "backup/snapshot/cron executions are job-failed, not errors."
)

_PREMASKED_RE = re.compile(r"<(?:IP|UUID|TS|PORT|PATH|HEX|NUM|URL)>")
_IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_SECRET_LEAK_RE = re.compile(r"\b(?:AKIA[0-9A-Z]{16}|sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,})\b")
_DOC_NETS = (
    ip_network("192.0.2.0/24"),
    ip_network("198.51.100.0/24"),
    ip_network("203.0.113.0/24"),
)


# ---------------------------------------------------------------------------
# 1. Pydantic Post-Validators (enforce length/cardinality omitted in strict JSON Schema)
# ---------------------------------------------------------------------------
class DecisionLabel(BaseModel):
    rationale: str = Field(min_length=1, max_length=800)
    kind: KIND_VALUES
    also: NATURE_VALUES | None = None
    confidence: CONFIDENCE_VALUES


class ArbiterResolution(BaseModel):
    resolution_rationale: str = Field(min_length=1, max_length=1000)
    winning_model: Literal["model_a", "model_b", "neither"]
    kind: KIND_VALUES
    also: NATURE_VALUES | None = None
    drop_sample: bool


class SyntheticPositiveEvent(BaseModel):
    layer: str = Field(min_length=1, max_length=80)
    format: FORMAT_VALUES
    kind: KIND_VALUES
    raw_log: str = Field(min_length=10, max_length=400)


class SyntheticHardNegative(BaseModel):
    unrelated_root_cause: str = Field(min_length=3, max_length=200)
    layer: str = Field(min_length=1, max_length=80)
    format: FORMAT_VALUES
    kind: KIND_VALUES
    raw_log: str = Field(min_length=10, max_length=400)


class IncidentSynthesis(BaseModel):
    incident_summary: str = Field(min_length=1, max_length=300)
    root_kind: KIND_VALUES
    positive_events: list[SyntheticPositiveEvent]
    hard_negatives: list[SyntheticHardNegative]


class DedupSynthesis(BaseModel):
    firing_text: str = Field(min_length=10, max_length=400)
    paraphrase_text: str = Field(min_length=10, max_length=400)
    resolved_text: str = Field(min_length=10, max_length=400)
    distinct_negative_text: str = Field(min_length=10, max_length=400)


def _is_safe_ip(addr: str) -> bool:
    try:
        ip = ip_address(addr)
        return ip.is_private or ip.is_loopback or any(ip in net for net in _DOC_NETS)
    except ValueError:
        return True


def _check_safe_raw_log(line: str) -> None:
    if _PREMASKED_RE.search(line):
        raise ValueError(f"raw_log contains pre-masked placeholder: {line!r}")
    if _SECRET_LEAK_RE.search(line):
        raise ValueError("raw_log contains secret-like prefix")
    for m in _IPV4_RE.findall(line):
        if not _is_safe_ip(m):
            raise ValueError(f"raw_log uses non-RFC1918/RFC5737 IP: {m}")


def validate_synthesis(data: IncidentSynthesis) -> None:
    if not (4 <= len(data.positive_events) <= 6):
        raise ValueError(f"positive_events must have 4..6 items, got {len(data.positive_events)}")
    if len(data.hard_negatives) != 6:
        raise ValueError(f"hard_negatives must have 6 items, got {len(data.hard_negatives)}")
    pos_keys = {(e.layer, e.format) for e in data.positive_events}
    if len({e.layer for e in data.positive_events}) < 4:
        raise ValueError("positive_events must cover at least 4 distinct layers")
    for neg in data.hard_negatives:
        if (neg.layer, neg.format) not in pos_keys:
            raise ValueError(f"hard_negative key {(neg.layer, neg.format)} not in positive_events")
    for line in [e.raw_log for e in data.positive_events] + [n.raw_log for n in data.hard_negatives]:
        _check_safe_raw_log(line)


def validate_dedup_synthesis(data: DedupSynthesis) -> None:
    for line in (data.firing_text, data.paraphrase_text, data.resolved_text, data.distinct_negative_text):
        _check_safe_raw_log(line)


# ---------------------------------------------------------------------------
# 2. Pair Builders (dedup_pairs.jsonl & issue_pairs.jsonl)
# ---------------------------------------------------------------------------
def assemble_dedup_pairs(items: list[DedupSynthesis]) -> list[dict[str, Any]]:
    pairs: list[dict[str, Any]] = []
    for item in items:
        pairs.append({"a": item.firing_text, "b": item.paraphrase_text, "score": 1.0})
        pairs.append({"a": item.firing_text, "b": item.resolved_text, "score": 0.9})
        pairs.append({"a": item.firing_text, "b": item.distinct_negative_text, "score": 0.0})
    return pairs


def assemble_issue_pairs(
    scenarios: list[IncidentSynthesis],
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Build graded issue pairs (1.0 / 0.75 / 0.15 / 0.0), excluding success/other from 0.75."""
    rng = random.Random(seed)
    pairs: list[dict[str, Any]] = []
    all_events: list[tuple[int, str]] = []

    for idx, sc in enumerate(scenarios):
        # Cross-service positive pairs (exclude none-nature kinds `success`/`other`).
        real_pos = [e for e in sc.positive_events if KIND_TO_NATURE[e.kind] != "none"]
        for i in range(len(real_pos)):
            for j in range(i + 1, len(real_pos)):
                pairs.append({"a": real_pos[i].raw_log, "b": real_pos[j].raw_log, "score": 0.75})
        # Hard negatives sharing layer/format with positives.
        for neg in sc.hard_negatives:
            matches = [e for e in sc.positive_events if e.layer == neg.layer and e.format == neg.format]
            if matches:
                pairs.append({"a": matches[0].raw_log, "b": neg.raw_log, "score": 0.15})
        all_events.extend((idx, e.raw_log) for e in sc.positive_events)

    # Random cross-incident negatives (balanced to ~20% of total pairs).
    target_rand = max(len(pairs) // 4, 1)
    if len({i for i, _ in all_events}) >= 2:
        added = 0
        attempts = 0
        while added < target_rand and attempts < target_rand * 10:
            attempts += 1
            ia, ta = rng.choice(all_events)
            ib, tb = rng.choice(all_events)
            if ia != ib:
                pairs.append({"a": ta, "b": tb, "score": 0.0})
                added += 1
    return pairs


# ---------------------------------------------------------------------------
# 3. Criteria Parsing, Prompt Hash & Append-Only Cache
# ---------------------------------------------------------------------------
def parse_kinds_guide() -> tuple[str, dict[str, str], str]:
    guide = KINDS_GUIDE_PATH.read_text(encoding="utf-8")
    criteria = dict(re.findall(r"^\| `?\w+`? \| `([\w-]+)` \| ([^|\n]+) \| [^|\n]+ \|$", guide, re.M))
    assert set(criteria) == set(KIND_LABELS), f"KINDS.md mismatch: {set(criteria) ^ set(KIND_LABELS)}"
    doubts = re.sub(r"\s+", " ", guide.split("## Doubts")[1]).strip()
    return guide, criteria, doubts


def prompt_sha256(system_prompt: str, schema: dict[str, Any], model_id: str) -> str:
    payload = json.dumps([PROMPT_TAG, system_prompt, schema, model_id], sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def strip_markdown_fences(text: str) -> str:
    """Strip optional ```json ... ``` fences and extract the outer JSON object."""
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = cleaned.removesuffix("```").rstrip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        return cleaned[start : end + 1]
    return cleaned.strip()


def call_cli_label(
    cli: str,
    system_prompt: str,
    user_prompt: str,
    schema: dict[str, Any],
    validator_cls: type[BaseModel],
    timeout: int = 120,
    unset_env: list[str] | None = None,
) -> tuple[BaseModel, dict[str, Any]]:
    """Single-shot non-interactive CLI arbiter adapter (no tools, fence-stripped, Pydantic-checked)."""
    prompt = (
        f"{system_prompt}\n\n"
        f"Respond with ONLY a single JSON object matching this schema (no markdown, no prose):\n"
        f"{json.dumps(schema)}\n\n"
        f"{user_prompt}"
    )
    env = dict(os.environ)
    for var in unset_env or []:
        env.pop(var, None)

    def _once() -> tuple[BaseModel, dict[str, Any]]:
        if cli == "claude":
            cmd = ["claude", "-p", "--tools", "", "--output-format", "text"]
            proc = subprocess.run(
                cmd, input=prompt, capture_output=True, text=True, timeout=timeout, env=env, check=False
            )
            raw_text = proc.stdout
        elif cli == "codex":
            with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as sf:
                json.dump(schema, sf)
                schema_file = Path(sf.name)
            with tempfile.NamedTemporaryFile("r", suffix=".txt", delete=False, encoding="utf-8") as of:
                out_file = Path(of.name)
            try:
                cmd = [
                    "codex", "exec", "--skip-git-repo-check", "--ephemeral",
                    "--sandbox", "read-only", "--output-schema", str(schema_file),
                    "-o", str(out_file), "-",
                ]
                proc = subprocess.run(
                    cmd, input=prompt, capture_output=True, text=True, timeout=timeout, env=env, check=False
                )
                raw_text = out_file.read_text(encoding="utf-8") if out_file.exists() else proc.stdout
            finally:
                schema_file.unlink(missing_ok=True)
                out_file.unlink(missing_ok=True)
        else:
            raise ValueError(f"Unsupported CLI arbiter: {cli!r} (expected 'claude' or 'codex')")

        if proc.returncode != 0:
            raise ValueError(f"{cli} exited {proc.returncode}: {(proc.stderr or raw_text)[:300]}")
        json_text = strip_markdown_fences(raw_text)
        parsed = validator_cls.model_validate(json.loads(json_text))
        if isinstance(parsed, (DecisionLabel, ArbiterResolution)):
            _normalize_also(parsed)
        return parsed, {"cli": cli, "stdout": raw_text}

    return call_with_retries(_once, max_retries=3, base_delay=1.0)


def load_cache(path: Path) -> dict[tuple[str, str, str], dict[str, Any]]:
    cache: dict[tuple[str, str, str], dict[str, Any]] = {}
    if not path.exists():
        return cache
    skipped = 0
    for line in path.open(encoding="utf-8", errors="replace"):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            key = (str(row["template_hash"]), str(row["prompt_version"]), str(row["model_id"]))
        except (json.JSONDecodeError, KeyError, TypeError):
            skipped += 1
            continue
        cache[key] = row
    if skipped:
        print(f"WARN: skipped {skipped} malformed/partial line(s) in {path}")
    return cache


def append_cache(path: Path, record: dict[str, Any]) -> None:
    append_jsonl(path, record)


def arbitration_id(user_prompt: str, first: dict[str, Any], second: dict[str, Any], models: list[str]) -> str:
    """What the arbiter was asked about: the alert, both proposals and who made them."""
    payload = json.dumps([user_prompt, first, second, models], sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def answers_arbitration(rec: dict[str, Any] | None, request_id: str) -> bool:
    """Whether a cached arbitration is about these proposals.

    Records from before `request_id` don't tell which proposals they judged, so they don't count.
    """
    return bool(rec) and rec.get("request_id") == request_id


# ---------------------------------------------------------------------------
# 4. HTTP Clients (with retries, backoff & soft probability extraction)
# ---------------------------------------------------------------------------
def _post_json(url: str, body: dict[str, Any], headers: dict[str, str], timeout: int = 60) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def call_with_retries(fn, max_retries: int = 3, base_delay: float = 0.5) -> Any:
    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            return fn()
        except (
            urllib.error.HTTPError,
            urllib.error.URLError,
            TimeoutError,
            OSError,
            subprocess.TimeoutExpired,
            ValidationError,
            ValueError,
            json.JSONDecodeError,
        ) as err:
            last_err = err
            if isinstance(err, urllib.error.HTTPError) and err.code not in (429, 500, 502, 503, 504):
                raise
            if attempt + 1 < max_retries:
                time.sleep(base_delay * (2**attempt) + random.uniform(0.0, 0.1))
    assert last_err is not None
    raise last_err


def _extract_soft_kind_probs(raw: dict[str, Any]) -> dict[str, float] | None:
    choice = raw.get("choices", [{}])[0]
    content_lp = (choice.get("logprobs") or {}).get("content") or []
    if not content_lp:
        return None
    # Locate the first token of the `"kind": "<enum>"` value (never match words in `rationale`).
    prefix = ""
    target_idx: int | None = None
    for idx, token_info in enumerate(content_lp):
        prefix += str(token_info.get("token", ""))
        if re.search(r'"kind"\s*:\s*"$', prefix):
            target_idx = idx + 1
            break
    if target_idx is None or target_idx >= len(content_lp):
        return None

    probs = dict.fromkeys(KIND_LABELS, 0.0)
    for opt in content_lp[target_idx].get("top_logprobs") or []:
        tok = str(opt.get("token", "")).strip().strip('"')
        if not tok:
            continue
        fits = [k for k in KIND_LABELS if k == tok or k.startswith(tok)]
        if len(fits) == 1:
            probs[fits[0]] += math.exp(float(opt["logprob"]))
    total = sum(probs.values())
    if total <= 0:
        return None
    return {k: round(v / total, 5) for k, v in probs.items()}


def _normalize_also(parsed: DecisionLabel | ArbiterResolution) -> None:
    primary = KIND_TO_NATURE[parsed.kind]
    if parsed.also == primary or (parsed.also == "none" and primary != "none"):
        parsed.also = None


def call_chat_label(
    url: str,
    model_id: str,
    system_prompt: str,
    user_prompt: str,
    schema: dict[str, Any],
    schema_name: str,
    validator_cls: type[BaseModel],
    headers: dict[str, str],
    extra_body: dict[str, Any] | None = None,
    request_logprobs: bool = True,
) -> tuple[BaseModel, dict[str, Any], dict[str, float] | None]:
    body: dict[str, Any] = {
        "model": model_id,
        "temperature": 0.0,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": schema_name, "strict": True, "schema": schema},
        },
    }
    if request_logprobs:
        body["logprobs"] = True
        body["top_logprobs"] = 20
    if extra_body:
        body.update(extra_body)

    def _once() -> tuple[BaseModel, dict[str, Any], dict[str, float] | None]:
        raw = _post_json(url.rstrip("/") + "/v1/chat/completions", body, headers)
        content = raw["choices"][0]["message"]["content"]
        parsed = validator_cls.model_validate(json.loads(content))
        if isinstance(parsed, (DecisionLabel, ArbiterResolution)):
            _normalize_also(parsed)
        soft_probs = _extract_soft_kind_probs(raw) if request_logprobs else None
        return parsed, raw, soft_probs

    return call_with_retries(_once)


def call_systemone_label(
    url: str,
    model_id: str,
    masked_template: str,
    examples: list[str],
    criteria: dict[str, str],
    doubts: str,
    headers: dict[str, str],
    extra_body: dict[str, Any] | None = None,
) -> tuple[DecisionLabel, dict[str, Any], dict[str, float]]:
    body: dict[str, Any] = {
        "model": model_id,
        "state": {"alert": masked_template, "examples": examples[:2]},
        "questions": {
            "kind": {
                "type": "choice",
                "criteria": {k: criteria[k] for k in KIND_LABELS},
                "instructions": (
                    f"Choose the single best kind from what the text says happened. "
                    f"{PROMPT_TIGHTENINGS} {doubts}"
                ),
            }
        },
    }
    if extra_body:
        body.update(extra_body)

    def _once() -> tuple[DecisionLabel, dict[str, Any], dict[str, float]]:
        raw = _post_json(url.rstrip("/") + "/v1/systemone", body, headers)
        probs = {k: float(raw["answers"]["kind"]["probabilities"][k]) for k in KIND_LABELS}
        ranked = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
        top_k, top_p = ranked[0]
        second_k, second_p = ranked[1] if len(ranked) > 1 else (top_k, 0.0)
        also = (
            KIND_TO_NATURE[second_k]
            if second_p >= 0.25 and KIND_TO_NATURE[second_k] != KIND_TO_NATURE[top_k]
            else None
        )
        conf = "high" if top_p >= 0.80 else "medium" if top_p >= 0.60 else "low"
        parsed = DecisionLabel(
            rationale=f"systemone kind probs (top={top_k}:{top_p:.3f})",
            kind=top_k,  # type: ignore[arg-type]
            also=also,  # type: ignore[arg-type]
            confidence=conf,  # type: ignore[arg-type]
        )
        return parsed, raw, {k: round(v, 5) for k, v in probs.items()}

    return call_with_retries(_once)


# ---------------------------------------------------------------------------
# 5. Consensus + Arbiter Runner (preserves soft probs & scrubs secrets)
# ---------------------------------------------------------------------------
def build_system_prompt(guide: str) -> str:
    return (
        "You are a senior SRE labeling normalized alerts and logs for AlertFold.\n"
        "Label strictly from what the text says happened; source, severity, and query are not used.\n\n"
        f"{guide.strip()}\n\n"
        "### Extra Tie-Breaking Rules (v3)\n"
        f"{PROMPT_TIGHTENINGS}\n\n"
        "Output ONLY valid JSON matching the provided schema. Keep rationale concise."
    )


def render_decision_user(masked_template: str, safe_examples: list[str]) -> str:
    ex1 = safe_examples[0] if safe_examples else masked_template
    ex2 = safe_examples[1] if len(safe_examples) > 1 else ex1
    return f"Template:\n{masked_template}\n\nExamples:\n1. {ex1}\n2. {ex2}"


def _prepare(item: dict[str, Any], pp: LogPreprocessor) -> tuple[str, str, str, list[str]]:
    """The raw message, the masked template, its hash and the scrubbed examples."""
    raw_msg = str(item.get("raw_message") or item["masked_template"])
    masked = str(item.get("masked_template") or pp.mask_message(raw_msg))
    t_hash = str(item.get("template_hash") or template_hash(masked))
    return raw_msg, masked, t_hash, [pp.scrub_secrets(e) for e in (item.get("raw_examples") or [raw_msg])[:2]]


def run_consensus_pipeline(
    templates: list[dict[str, Any]],
    model_a: dict[str, Any],
    model_b: dict[str, Any],
    arbiter: dict[str, Any],
    cache_path: Path,
    rng_seed: int = 42,
    skip_errors: bool = False,
) -> dict[str, int]:
    if model_a["model"] == model_b["model"]:
        raise SystemExit(f"Both labelers are {model_a['model']}: they would share one cached answer and always agree")
    pp = LogPreprocessor()
    guide, criteria, doubts = parse_kinds_guide()
    sys_prompt = build_system_prompt(guide)
    decision_schema = json.loads((PROMPTS_DIR / "decision_label_v1.json").read_text(encoding="utf-8"))
    arbiter_schema = json.loads((PROMPTS_DIR / "arbiter_resolution_v1.json").read_text(encoding="utf-8"))

    cache = load_cache(cache_path)
    rng = random.Random(rng_seed)
    stats = {"api_calls": 0, "cache_hits": 0, "agreed": 0, "arbitrated": 0, "dropped": 0, "errors": 0}

    def _get_decision(cfg: dict[str, Any], t_hash: str, masked: str, safe_ex: list[str]) -> DecisionLabel:
        pv = prompt_sha256(sys_prompt, decision_schema, cfg["model"])
        key = (t_hash, pv, cfg["model"])
        if key in cache:
            stats["cache_hits"] += 1
            return DecisionLabel.model_validate(cache[key]["parsed"])
        stats["api_calls"] += 1
        if cfg["api"] == "systemone":
            parsed, raw, soft_probs = call_systemone_label(
                cfg["url"], cfg["model"], masked, safe_ex, criteria, doubts,
                cfg.get("headers", {}), cfg.get("body"),
            )
        else:
            parsed, raw, soft_probs = call_chat_label(
                cfg["url"], cfg["model"], sys_prompt, render_decision_user(masked, safe_ex),
                decision_schema, "decision_label_v1", DecisionLabel,
                cfg.get("headers", {}), cfg.get("body"), request_logprobs=True,
            )
        rec = {
            "template_hash": t_hash,
            "prompt_version": pv,
            "model_id": cfg["model"],
            "soft_probs": soft_probs,
            "raw_json": raw,
            "parsed": parsed.model_dump(),
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        cache[key] = rec
        append_cache(cache_path, rec)
        return parsed

    for item in templates:
        _, masked, t_hash, safe_examples = _prepare(item, pp)

        try:
            la = _get_decision(model_a, t_hash, masked, safe_examples)
            lb = _get_decision(model_b, t_hash, masked, safe_ex=safe_examples)
        except Exception as exc:
            if not skip_errors:
                raise
            stats["errors"] += 1
            if stats["errors"] <= 20:
                print(f"WARN: decision error on {t_hash}: {type(exc).__name__}: {str(exc)[:180]}")
            continue

        both_low = la.confidence == "low" and lb.confidence == "low"
        if la.kind == lb.kind and not both_low:
            stats["agreed"] += 1
            continue

        pv_arb = prompt_sha256(sys_prompt, arbiter_schema, arbiter["model"])
        arb_key = (t_hash, pv_arb, arbiter["model"])
        models = [model_a["model"], model_b["model"]]
        request_id = arbitration_id(
            render_decision_user(masked, safe_examples), la.model_dump(), lb.model_dump(), models
        )
        if answers_arbitration(cache.get(arb_key), request_id):
            stats["cache_hits"] += 1
            res = ArbiterResolution.model_validate(cache[arb_key]["parsed"])
        else:
            swapped = rng.random() < 0.5
            first, second = (lb, la) if swapped else (la, lb)
            user_arb = (
                f"{render_decision_user(masked, safe_examples)}\n\n"
                f"Model A Output:\n{first.model_dump_json()}\n\n"
                f"Model B Output:\n{second.model_dump_json()}"
            )
            stats["api_calls"] += 1
            try:
                if arbiter["api"] == "cli":
                    res, raw_arb = call_cli_label(
                        arbiter["cli"], sys_prompt, user_arb,
                        arbiter_schema, ArbiterResolution,
                        timeout=int(arbiter.get("timeout", 120)),
                        unset_env=list(arbiter.get("unset_env", [])),
                    )
                else:
                    res, raw_arb, _ = call_chat_label(
                        arbiter["url"], arbiter["model"], sys_prompt, user_arb,
                        arbiter_schema, "arbiter_resolution_v1", ArbiterResolution,
                        arbiter.get("headers", {}), arbiter.get("body"), request_logprobs=False,
                    )
            except Exception as exc:
                if not skip_errors:
                    raise
                stats["errors"] += 1
                if stats["errors"] <= 20:
                    print(f"WARN: arbiter error on {t_hash}: {type(exc).__name__}: {str(exc)[:180]}")
                continue
            real_winner = (
                "neither" if res.winning_model == "neither"
                else (model_b["model"] if (res.winning_model == "model_a") == swapped else model_a["model"])
            )
            rec = {
                "template_hash": t_hash,
                "prompt_version": pv_arb,
                "model_id": arbiter["model"],
                "request_id": request_id,
                "swapped_ab": swapped,
                "winner_model_id": real_winner,
                "raw_json": raw_arb,
                "parsed": res.model_dump(),
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
            cache[arb_key] = rec
            append_cache(cache_path, rec)
        stats["arbitrated"] += 1
        if res.drop_sample:
            stats["dropped"] += 1

    return stats


# ---------------------------------------------------------------------------
# 6. Built-in Dry Run + Live pipeline.toml Wiring
# ---------------------------------------------------------------------------
def _dry_run_check() -> None:
    import tempfile

    call_counter = {"sysone": 0}

    class _MockHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length))
            if self.path.endswith("/v1/systemone"):
                call_counter["sysone"] += 1
                top = "down" if call_counter["sysone"] % 2 == 1 else "errors"
                probs = {k: 0.005 for k in KIND_LABELS}
                probs[top] = 0.895
                resp = {"answers": {"kind": {"probabilities": probs}}}
            else:
                name = body.get("response_format", {}).get("json_schema", {}).get("name")
                if name == "arbiter_resolution_v1":
                    content = {
                        "resolution_rationale": "KINDS rule 9 distinguishes partial errors from down.",
                        "winning_model": "model_a",
                        "kind": "down",
                        "also": None,
                        "drop_sample": False,
                    }
                else:
                    content = {
                        "rationale": "Service is unreachable/down.",
                        "kind": "down",
                        "also": None,
                        "confidence": "high",
                    }
                resp = {
                    "choices": [{
                        "message": {"content": json.dumps(content)},
                        "logprobs": {
                            "content": [
                                {"token": '{"rationale":"ok","kind":"', "top_logprobs": []},
                                {
                                    "token": "down",
                                    "top_logprobs": [
                                        {"token": "down", "logprob": -0.1},
                                        {"token": "errors", "logprob": -2.3},
                                    ],
                                },
                            ]
                        },
                    }]
                }
            payload = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    server = http.server.HTTPServer(("127.0.0.1", 0), _MockHandler)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{port}"
        samples = [
            {"raw_message": "postgres primary down user=ops@example.com"},
            {"raw_message": "nginx upstream gateway timeout reading headers"},
            {"raw_message": "kubelet evicted pod due to storage pressure"},
            {"raw_message": "tls certificate expires in 5 days"},
            {"raw_message": "redis connection pool exhausted awaiting client"},
            {"raw_message": "sudo authentication failure for service account"},
            {"raw_message": "nvme smart uncorrectable media error detected"},
            {"raw_message": "waf blocked sql injection signature on checkout"},
            {"raw_message": "backup job finished successfully"},
            {"raw_message": "new grafana release available"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            cache_file = Path(tmp) / "cache.jsonl"
            s1 = run_consensus_pipeline(
                samples,
                {"api": "systemone", "url": base, "model": "mock-a"},
                {"api": "chat", "url": base, "model": "mock-b"},
                {"api": "chat", "url": base, "model": "mock-arbiter"},
                cache_file,
            )
            s2 = run_consensus_pipeline(
                samples,
                {"api": "systemone", "url": base, "model": "mock-a"},
                {"api": "chat", "url": base, "model": "mock-b"},
                {"api": "chat", "url": base, "model": "mock-arbiter"},
                cache_file,
            )
            assert s1["api_calls"] == 25 and s1["agreed"] == 5 and s1["arbitrated"] == 5, s1
            assert s2["api_calls"] == 0 and s2["cache_hits"] == 25, s2
            cached_rows = [json.loads(line) for line in cache_file.open(encoding="utf-8")]
            assert any(r.get("soft_probs") for r in cached_rows if r["model_id"] == "mock-b")

        dedup_sample = DedupSynthesis(
            firing_text="Primary database db-1.example is down",
            paraphrase_text="db-1.example postgres primary unreachable",
            resolved_text="Primary database db-1.example is back online",
            distinct_negative_text="Disk usage on db-1.example reached 92%",
        )
        validate_dedup_synthesis(dedup_sample)
        dp = assemble_dedup_pairs([dedup_sample])
        assert len(dp) == 3

        inc_sample = IncidentSynthesis(
            incident_summary="Redis OOM caused session errors and API 503s",
            root_kind="capacity",
            positive_events=[
                SyntheticPositiveEvent(layer="redis", format="db_log", kind="capacity", raw_log="OOM command not allowed when used memory > maxmemory on 10.0.0.10:6379"),
                SyntheticPositiveEvent(layer="session", format="json_log", kind="errors", raw_log="{\"err\":\"redis write failed\",\"host\":\"session.example\"}"),
                SyntheticPositiveEvent(layer="api", format="stack_trace", kind="errors", raw_log="RuntimeError: session store unavailable at checkout/auth.py:42"),
                SyntheticPositiveEvent(layer="ingress", format="nginx", kind="down", raw_log="upstream returned HTTP/1.1 503 from 10.0.0.12:8080"),
            ],
            hard_negatives=[
                SyntheticHardNegative(unrelated_root_cause="redis auth fail", layer="redis", format="db_log", kind="errors", raw_log="ERR invalid password from client 10.0.0.9:51234"),
                SyntheticHardNegative(unrelated_root_cause="redis syntax err", layer="redis", format="db_log", kind="errors", raw_log="ERR unknown command 'FOOBAR' from 10.0.0.9:51235"),
                SyntheticHardNegative(unrelated_root_cause="tls cert expired", layer="ingress", format="nginx", kind="deadline", raw_log="SSL_do_handshake() failed: certificate expired for edge.example"),
                SyntheticHardNegative(unrelated_root_cause="bad upstream dns", layer="ingress", format="nginx", kind="unreachable", raw_log="host not found in upstream payments.example:443"),
                SyntheticHardNegative(unrelated_root_cause="json decode fail", layer="session", format="json_log", kind="errors", raw_log="{\"err\":\"invalid json payload\",\"host\":\"session.example\"}"),
                SyntheticHardNegative(unrelated_root_cause="rate limit hit", layer="session", format="json_log", kind="capacity", raw_log="{\"err\":\"quota exceeded\",\"host\":\"session.example\"}"),
            ],
        )
        validate_synthesis(inc_sample)
        ip = assemble_issue_pairs([inc_sample])
        assert any(math.isclose(p["score"], 0.75, abs_tol=1e-9) for p in ip) and any(
            math.isclose(p["score"], 0.15, abs_tol=1e-9) for p in ip
        )
        print(f"Dry run pass 1: {s1}")
        print(f"Dry run pass 2 (cache resume): {s2}")
        print(f"Pair builders OK: dedup={len(dp)}, issue={len(ip)}")
    finally:
        server.shutdown()


def _open_labeler(name: str) -> contextlib.AbstractContextManager[tuple[str, dict[str, str]]]:
    cfg = SHARED["labelers"][name]
    if cfg.get("api") == "cli":
        return contextlib.nullcontext(("", {}))
    return endpoint(name)


def run_live(
    templates_path: Path,
    cache_path: Path,
    arbiter_name: str,
    limit: int | None,
    export_consensus: Path | None = None,
    export_disagreements: Path | None = None,
) -> None:
    labeler_names = SHARED["data"]["labelers"]
    if len(labeler_names) != 2:
        raise SystemExit(f"Expected 2 labelers in pipeline.toml [data].labelers, got {labeler_names}")
    rows = [json.loads(line) for line in templates_path.open(encoding="utf-8") if line.strip()][:limit]
    with (
        _open_labeler(labeler_names[0]) as (url_a, hdr_a),
        _open_labeler(labeler_names[1]) as (url_b, hdr_b),
        _open_labeler(arbiter_name) as (url_arb, hdr_arb),
    ):
        cfg_a = dict(SHARED["labelers"][labeler_names[0]], url=url_a, headers=hdr_a)
        cfg_b = dict(SHARED["labelers"][labeler_names[1]], url=url_b, headers=hdr_b)
        cfg_arb = dict(SHARED["labelers"][arbiter_name], url=url_arb, headers=hdr_arb)
        stats = run_consensus_pipeline(rows, cfg_a, cfg_b, cfg_arb, cache_path, skip_errors=True)
    print(f"Live labeling done (arbiter={arbiter_name}, prompt_tag={PROMPT_TAG}): {stats}")
    if export_consensus or export_disagreements:
        cache = load_cache(cache_path)
        guide, _, _ = parse_kinds_guide()
        sys_prompt = build_system_prompt(guide)
        decision_schema = json.loads((PROMPTS_DIR / "decision_label_v1.json").read_text(encoding="utf-8"))
        arb_schema = json.loads((PROMPTS_DIR / "arbiter_resolution_v1.json").read_text(encoding="utf-8"))
        pv_a = prompt_sha256(sys_prompt, decision_schema, SHARED["labelers"][labeler_names[0]]["model"])
        pv_b = prompt_sha256(sys_prompt, decision_schema, SHARED["labelers"][labeler_names[1]]["model"])
        pv_arb = prompt_sha256(sys_prompt, arb_schema, SHARED["labelers"][arbiter_name]["model"])
        models = [SHARED["labelers"][name]["model"] for name in labeler_names]
        cons_rows, dis_rows = [], []
        pp = LogPreprocessor()
        for item in rows:
            raw_msg, masked, th, safe_examples = _prepare(item, pp)
            ra = cache.get((th, pv_a, SHARED["labelers"][labeler_names[0]]["model"]))
            rb = cache.get((th, pv_b, SHARED["labelers"][labeler_names[1]]["model"]))
            if not ra or not rb:
                continue
            la, lb = ra["parsed"], rb["parsed"]
            agree = la["kind"] == lb["kind"] and not (la["confidence"] == "low" and lb["confidence"] == "low")
            if agree:
                cons_rows.append({"template_hash": th, "raw_message": raw_msg, "kind": la["kind"], "also": la.get("also"), "source": "consensus"})
            else:
                rarb = cache.get((th, pv_arb, SHARED["labelers"][arbiter_name]["model"]))
                request_id = arbitration_id(render_decision_user(masked, safe_examples), la, lb, models)
                if not answers_arbitration(rarb, request_id):
                    rarb = None
                if rarb and not rarb["parsed"].get("drop_sample"):
                    cons_rows.append({"template_hash": th, "raw_message": raw_msg, "kind": rarb["parsed"]["kind"], "also": rarb["parsed"].get("also"), "source": f"arbiter:{arbiter_name}"})
                dis_rows.append({"template_hash": th, "raw_message": raw_msg, "masked_template": masked, "model_a": la, "model_b": lb, "arbiter": rarb["parsed"] if rarb else None})
        if export_consensus:
            export_consensus.parent.mkdir(parents=True, exist_ok=True)
            export_consensus.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in cons_rows), encoding="utf-8")
            print(f"Exported {len(cons_rows)} labeled rows -> {export_consensus}")
        if export_disagreements:
            export_disagreements.parent.mkdir(parents=True, exist_ok=True)
            export_disagreements.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in dis_rows), encoding="utf-8")
            print(f"Exported {len(dis_rows)} disagreement rows -> {export_disagreements}")


def main() -> None:
    enc_cfg = SHARED.get("encoder", {})
    p = argparse.ArgumentParser()
    p.add_argument("--dry-run-check", action="store_true")
    p.add_argument("--live", action="store_true", help="Run using pipeline.toml / local.toml configuration.")
    p.add_argument("--arbiter", default=enc_cfg.get("arbiter", "claude-cli"), choices=sorted(SHARED["labelers"]))
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--templates", default="data/templates_unlabeled.jsonl")
    p.add_argument("--cache", default="data/labels/kind_encoder_cache.jsonl")
    p.add_argument("--export-consensus", default=None)
    p.add_argument("--export-disagreements", default=None)
    args = p.parse_args()
    if args.dry_run_check:
        _dry_run_check()
        return
    if args.live:
        run_live(
            safe_path(args.templates),
            safe_path(args.cache),
            args.arbiter,
            args.limit,
            safe_path(args.export_consensus) if args.export_consensus else None,
            safe_path(args.export_disagreements) if args.export_disagreements else None,
        )
        return
    raise SystemExit("Pass --dry-run-check or --live [--arbiter <name>].")


if __name__ == "__main__":
    main()
