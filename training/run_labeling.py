"""Resumable, Pydantic-validated consensus labeling & Frontier arbiter pipeline."""

from __future__ import annotations

import argparse
import hashlib
import http.server
import json
import random
import re
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from ipaddress import ip_address, ip_network
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from log_preprocessor import LogPreprocessor, template_hash

DOMAIN_VALUES = Literal[
    "auth", "network", "database", "storage",
    "k8s_infra", "runtime_app", "hardware", "security",
]
SEVERITY_VALUES = Literal["info", "warn", "error", "critical"]
CONFIDENCE_VALUES = Literal["high", "medium", "low"]
FORMAT_VALUES = Literal[
    "nginx", "envoy", "k8s_event", "json_log",
    "stack_trace", "db_log", "prometheus_alert", "syslog",
]

ROOT = Path(__file__).resolve().parent.parent
TAXONOMY_PATH = ROOT / "data/LOG_TAXONOMY.md"
PROMPTS_DIR = ROOT / "training/prompts"

_PREMASKED_RE = re.compile(r"<(?:IP|UUID|TS|PORT|PATH|HEX|NUM|URL)>")
_IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_SECRET_LEAK_RE = re.compile(r"\b(?:AKIA[0-9A-Z]{16}|sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,})\b")


# ---------------------------------------------------------------------------
# 1. Pydantic Post-Validators (enforce length/cardinality omitted in strict JSON Schema)
# ---------------------------------------------------------------------------
class DecisionLabel(BaseModel):
    rationale: str = Field(min_length=1, max_length=300)
    domain: DOMAIN_VALUES
    severity_inferred: SEVERITY_VALUES
    is_noise: bool
    confidence: CONFIDENCE_VALUES


class ArbiterResolution(BaseModel):
    resolution_rationale: str = Field(min_length=1, max_length=450)
    winning_model: Literal["model_a", "model_b", "neither"]
    domain: DOMAIN_VALUES
    severity_inferred: SEVERITY_VALUES
    is_noise: bool
    drop_sample: bool


class SyntheticPositiveEvent(BaseModel):
    source: str = Field(min_length=1, max_length=80)
    service: str = Field(min_length=1, max_length=80)
    format: FORMAT_VALUES
    raw_log: str = Field(min_length=10, max_length=400)


class SyntheticHardNegative(BaseModel):
    unrelated_root_cause: str = Field(min_length=3, max_length=200)
    source: str = Field(min_length=1, max_length=80)
    service: str = Field(min_length=1, max_length=80)
    format: FORMAT_VALUES
    raw_log: str = Field(min_length=10, max_length=400)


class IncidentSynthesis(BaseModel):
    incident_summary: str = Field(min_length=1, max_length=300)
    domain: DOMAIN_VALUES
    positive_events: list[SyntheticPositiveEvent]
    hard_negatives: list[SyntheticHardNegative]


def _is_safe_ip(addr: str) -> bool:
    try:
        ip = ip_address(addr)
        return ip.is_private or ip.is_loopback or any(
            ip in net for net in _DOC_NETS
        )
    except ValueError:
        return True


_DOC_NETS = (
    ip_network("192.0.2.0/24"),
    ip_network("198.51.100.0/24"),
    ip_network("203.0.113.0/24"),
)


def validate_synthesis(data: IncidentSynthesis) -> None:
    if not (4 <= len(data.positive_events) <= 6):
        raise ValueError(f"positive_events must have 4..6 items, got {len(data.positive_events)}")
    if len(data.hard_negatives) != 6:
        raise ValueError(f"hard_negatives must have 6 items, got {len(data.hard_negatives)}")
    pos_keys = {(e.source, e.service, e.format) for e in data.positive_events}
    if len({(e.source, e.service) for e in data.positive_events}) < 4:
        raise ValueError("positive_events must cover at least 4 distinct (source, service) pairs")
    for neg in data.hard_negatives:
        if (neg.source, neg.service, neg.format) not in pos_keys:
            raise ValueError(f"hard_negative key {(neg.source, neg.service, neg.format)} not in positive_events")
    for line in [e.raw_log for e in data.positive_events] + [n.raw_log for n in data.hard_negatives]:
        if _PREMASKED_RE.search(line):
            raise ValueError(f"raw_log contains pre-masked placeholder: {line!r}")
        if _SECRET_LEAK_RE.search(line):
            raise ValueError("raw_log contains secret-like prefix")
        for m in _IPV4_RE.findall(line):
            if not _is_safe_ip(m):
                raise ValueError(f"raw_log uses non-RFC1918/RFC5737 IP: {m}")


# ---------------------------------------------------------------------------
# 2. Prompt Hash & Append-Only JSONL Cache
# ---------------------------------------------------------------------------
def prompt_sha256(system_prompt: str, schema: dict[str, Any], model_id: str) -> str:
    payload = json.dumps([system_prompt, schema, model_id], sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def load_cache(path: Path) -> dict[tuple[str, str, str], dict[str, Any]]:
    cache: dict[tuple[str, str, str], dict[str, Any]] = {}
    if not path.exists():
        return cache
    for line in path.open(encoding="utf-8"):
        if not line.strip():
            continue
        row = json.loads(line)
        key = (str(row["template_hash"]), str(row["prompt_version"]), str(row["model_id"]))
        cache[key] = row
    return cache


def append_cache(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()


# ---------------------------------------------------------------------------
# 3. HTTP Client With Retries, Backoff & Strict Schema Validation
# ---------------------------------------------------------------------------
def _post_json(url: str, body: dict[str, Any], headers: dict[str, str], timeout: int = 60) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def call_with_retries(
    fn,
    max_retries: int = 3,
    base_delay: float = 0.5,
) -> Any:
    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            return fn()
        except (urllib.error.HTTPError, urllib.error.URLError, ValidationError, ValueError, json.JSONDecodeError) as err:
            last_err = err
            if isinstance(err, urllib.error.HTTPError) and err.code not in (429, 500, 502, 503, 504):
                raise
            if attempt + 1 < max_retries:
                time.sleep(base_delay * (2**attempt) + random.uniform(0.0, 0.1))
    assert last_err is not None
    raise last_err


def call_chat_label(
    url: str,
    model_id: str,
    system_prompt: str,
    user_prompt: str,
    schema: dict[str, Any],
    schema_name: str,
    validator_cls: type[BaseModel],
    headers: dict[str, str],
) -> tuple[BaseModel, dict[str, Any]]:
    body = {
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

    def _once() -> tuple[BaseModel, dict[str, Any]]:
        raw = _post_json(url.rstrip("/") + "/v1/chat/completions", body, headers)
        content = raw["choices"][0]["message"]["content"]
        parsed_json = json.loads(content)
        return validator_cls.model_validate(parsed_json), raw

    return call_with_retries(_once)


def call_systemone_label(
    url: str,
    model_id: str,
    masked_template: str,
    examples: list[str],
    headers: dict[str, str],
) -> tuple[DecisionLabel, dict[str, Any]]:
    body = {
        "model": model_id,
        "state": {"template": masked_template, "examples": examples[:2]},
        "questions": {
            "domain": {
                "type": "choice",
                "criteria": {
                    "auth": "Login, logout, SSO, OAuth, JWT, RBAC, permissions, sudo, SSH keys, credential validation.",
                    "network": "DNS, TCP/UDP sockets, HTTP/TLS handshakes, load balancers, ingress, firewalls, timeouts, 502/503/504 upstream errors.",
                    "database": "SQL/NoSQL queries, connection pools, deadlocks, replication lag, transactions, schema migrations, Redis/cache engines.",
                    "storage": "Disk I/O, filesystems, S3/blob buckets, volumes, mount errors, inode/disk-full alerts, backup snapshots.",
                    "k8s_infra": "Kubernetes pods, nodes, scheduling, OOMKills, CrashLoopBackOff, container runtime, cloud VM/autoscaling lifecycle.",
                    "runtime_app": "Application exceptions, stack traces, null pointers, serialization/parsing errors, business-logic failures, GC pauses.",
                    "hardware": "CPU/GPU thermal throttling, ECC memory errors, NIC/RAID/SMART disk hardware faults, kernel panics, power/chassis alerts.",
                    "security": "Intrusion detection, brute-force/port-scan alerts, WAF blocks, malware/CVE triggers, certificate expiry/tampering, policy violations.",
                },
                "instructions": "Choose primary root-cause domain from the message body; underlying DB/network beats runtime_app.",
            },
            "severity_inferred": {
                "type": "choice",
                "criteria": {
                    "info": "Routine operation, startup/shutdown, normal state transition.",
                    "warn": "Degraded state, retryable transient error, single auth failure.",
                    "error": "Failed operation, unhandled exception, dropped/user-facing failure.",
                    "critical": "Service outage, data loss risk, OOMKill/crash loop, disk full, breach, hardware fault.",
                },
                "instructions": "Judge by operational impact, not printed severity.",
            },
            "is_noise": {
                "type": "choice",
                "criteria": {
                    "true": "Healthchecks, keepalive pings, routine heartbeats, zero-signal chatter.",
                    "false": "Useful for auditing, debugging, alerting, or root-cause analysis.",
                },
                "instructions": "Is this template diagnostic noise?",
            },
        },
    }

    def _once() -> tuple[DecisionLabel, dict[str, Any]]:
        raw = _post_json(url.rstrip("/") + "/v1/systemone", body, headers)
        ans = raw["answers"]
        dom_p = ans["domain"]["probabilities"]
        sev_p = ans["severity_inferred"]["probabilities"]
        noi_p = ans["is_noise"]["probabilities"]
        dom = max(dom_p, key=dom_p.get)
        sev = max(sev_p, key=sev_p.get)
        noi_key = max(noi_p, key=noi_p.get)
        p_min = min(float(dom_p[dom]), float(sev_p[sev]), float(noi_p[noi_key]))
        conf = "high" if p_min >= 0.80 else "medium" if p_min >= 0.60 else "low"
        parsed = DecisionLabel(
            rationale=f"systemone probabilities (min_p={p_min:.3f})",
            domain=dom,
            severity_inferred=sev,
            is_noise=(str(noi_key).lower() == "true"),
            confidence=conf,
        )
        return parsed, raw

    return call_with_retries(_once)


# ---------------------------------------------------------------------------
# 4. Consensus + Arbiter Runner (Scrubs Secrets Before Sending Anything)
# ---------------------------------------------------------------------------
def build_system_prompt(taxonomy_text: str) -> str:
    return (
        "You are a senior SRE labeling normalized log templates.\n"
        "Rely primarily on the message body; do not blindly trust [SRC]/[SEV]/[SVC].\n\n"
        f"{taxonomy_text.strip()}\n\n"
        "Output ONLY valid JSON matching the provided schema. Keep rationale concise."
    )


def render_decision_user(masked_template: str, safe_examples: list[str]) -> str:
    ex1 = safe_examples[0] if len(safe_examples) > 0 else masked_template
    ex2 = safe_examples[1] if len(safe_examples) > 1 else ex1
    return f"Template:\n{masked_template}\n\nRaw Examples:\n1. {ex1}\n2. {ex2}"


def run_consensus_pipeline(
    templates: list[dict[str, Any]],
    model_a: dict[str, Any],
    model_b: dict[str, Any],
    arbiter: dict[str, Any],
    cache_path: Path,
    rng_seed: int = 42,
) -> dict[str, int]:
    pp = LogPreprocessor()
    taxonomy = TAXONOMY_PATH.read_text(encoding="utf-8")
    sys_prompt = build_system_prompt(taxonomy)
    decision_schema = json.loads((PROMPTS_DIR / "decision_label_v1.json").read_text(encoding="utf-8"))
    arbiter_schema = json.loads((PROMPTS_DIR / "arbiter_resolution_v1.json").read_text(encoding="utf-8"))

    cache = load_cache(cache_path)
    rng = random.Random(rng_seed)
    stats = {"api_calls": 0, "cache_hits": 0, "agreed": 0, "arbitrated": 0, "dropped": 0}

    def _get_decision(cfg: dict[str, Any], t_hash: str, masked: str, safe_ex: list[str]) -> DecisionLabel:
        pv = prompt_sha256(sys_prompt, decision_schema, cfg["model"])
        key = (t_hash, pv, cfg["model"])
        if key in cache:
            stats["cache_hits"] += 1
            return DecisionLabel.model_validate(cache[key]["parsed"])
        stats["api_calls"] += 1
        if cfg["api"] == "systemone":
            parsed, raw = call_systemone_label(cfg["url"], cfg["model"], masked, safe_ex, cfg.get("headers", {}))
        else:
            user_prompt = render_decision_user(masked, safe_ex)
            parsed, raw = call_chat_label(
                cfg["url"], cfg["model"], sys_prompt, user_prompt,
                decision_schema, "decision_label_v1", DecisionLabel, cfg.get("headers", {}),
            )
        rec = {
            "template_hash": t_hash,
            "prompt_version": pv,
            "model_id": cfg["model"],
            "raw_json": raw,
            "parsed": parsed.model_dump(),
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        cache[key] = rec
        append_cache(cache_path, rec)
        return parsed

    for item in templates:
        raw_msg = str(item.get("raw_message") or item["masked_template"])
        masked = pp.mask_message(raw_msg)
        t_hash = str(item.get("template_hash") or template_hash(masked))
        safe_examples = [pp.scrub_secrets(e) for e in (item.get("raw_examples") or [raw_msg])[:2]]

        la = _get_decision(model_a, t_hash, masked, safe_examples)
        lb = _get_decision(model_b, t_hash, masked, safe_examples)

        same = (
            la.domain == lb.domain
            and la.severity_inferred == lb.severity_inferred
            and la.is_noise == lb.is_noise
        )
        both_low = la.confidence == "low" and lb.confidence == "low"
        if same and not both_low:
            stats["agreed"] += 1
            continue

        pv_arb = prompt_sha256(sys_prompt, arbiter_schema, arbiter["model"])
        arb_key = (t_hash, pv_arb, arbiter["model"])
        if arb_key in cache:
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
            res, raw_arb = call_chat_label(
                arbiter["url"], arbiter["model"], sys_prompt, user_arb,
                arbiter_schema, "arbiter_resolution_v1", ArbiterResolution, arbiter.get("headers", {}),
            )
            real_winner = (
                "neither" if res.winning_model == "neither"
                else (model_b["model"] if (res.winning_model == "model_a") == swapped else model_a["model"])
            )
            rec = {
                "template_hash": t_hash,
                "prompt_version": pv_arb,
                "model_id": arbiter["model"],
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
# 5. Built-in 10-Template Dry Run (Local Mock Server + Cache Resume Check)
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
                dom = "network" if call_counter["sysone"] % 2 == 0 else "database"
                resp = {
                    "answers": {
                        "domain": {"probabilities": {dom: 0.85, "runtime_app": 0.15}},
                        "severity_inferred": {"probabilities": {"error": 0.9, "warn": 0.1}},
                        "is_noise": {"probabilities": {"false": 0.95, "true": 0.05}},
                    }
                }
            else:
                name = body.get("response_format", {}).get("json_schema", {}).get("name")
                if name == "arbiter_resolution_v1":
                    content = {
                        "resolution_rationale": "Underlying subsystem drives the failure.",
                        "winning_model": "model_a",
                        "domain": "database",
                        "severity_inferred": "error",
                        "is_noise": False,
                        "drop_sample": False,
                    }
                else:
                    content = {
                        "rationale": "Database timeout impacts user requests.",
                        "domain": "database",
                        "severity_inferred": "error",
                        "is_noise": False,
                        "confidence": "high",
                    }
                resp = {"choices": [{"message": {"content": json.dumps(content)}}]}
            payload = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    server = http.server.HTTPServer(("127.0.0.1", 0), _MockHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        samples = [
            {"raw_message": "postgres deadlock on primary user=ops@example.com"},
            {"raw_message": "nginx upstream gateway timeout reading headers"},
            {"raw_message": "kubelet evicted pod due to ephemeral storage pressure"},
            {"raw_message": "tls certificate verification failed for peer"},
            {"raw_message": "redis connection pool exhausted awaiting client"},
            {"raw_message": "sudo authentication failure for service account"},
            {"raw_message": "nvme smart uncorrectable media error detected"},
            {"raw_message": "waf blocked sql injection signature on checkout"},
            {"raw_message": "null pointer exception in billing serializer"},
            {"raw_message": "healthz probe ok returning nominal status"},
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
            assert s1["api_calls"] >= 20 and s1["arbitrated"] > 0, s1
            assert s2["api_calls"] == 0 and s2["cache_hits"] >= 20, s2
            print(f"Dry run pass 1: {s1}")
            print(f"Dry run pass 2 (cache resume): {s2}")
    finally:
        server.shutdown()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dry-run-check", action="store_true")
    p.add_argument("--templates", default="data/templates.jsonl")
    p.add_argument("--cache", default="data/labels/log_encoder_cache.jsonl")
    args = p.parse_args()
    if args.dry_run_check:
        _dry_run_check()
        return
    raise SystemExit("Pass --dry-run-check for local validation, or wire live endpoints from local.toml.")


if __name__ == "__main__":
    main()
