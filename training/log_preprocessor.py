"""Deterministic log preprocessor shared across Drain3, labeling, training, and inference."""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_WHITESPACE_RE = re.compile(r"\s+")
_TAG_CLEAN_RE = re.compile(r"[^a-zA-Z0-9._\-]")
_SENTINEL_RE = re.compile(r"\x00P(\d+)\x00")

# Run before URL masking and before any LLM call (including on stored raw_examples).
_SECRET_PII_RULES: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "bearer_jwt",
        re.compile(
            r"\bBearer\s+[A-Za-z0-9._\-+/=]+"
            r"|\beyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\b",
            re.IGNORECASE,
        ),
        "<TOKEN>",
    ),
    (
        "api_secret",
        re.compile(
            r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"
            r"|\bsk-[A-Za-z0-9_\-]{20,}\b"
            r"|\bghp_[A-Za-z0-9]{20,}\b"
            r"|\bglpat-[A-Za-z0-9_\-]{20,}\b"
            r"|\bxox[baprs]-[A-Za-z0-9\-]{10,}\b"
            r"|\b((?:password|passwd|secret|api[_-]?key|access[_-]?token)\s*[=:]\s*)[^\s\"'&;,]+",
            re.IGNORECASE,
        ),
        "<SECRET>",
    ),
    (
        "email",
        re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"),
        "<EMAIL>",
    ),
)

# Protect high-signal failure codes from being erased by <NUM>.
_PROTECT_RULES: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bCVE-\d{4}-\d{4,7}\b", re.IGNORECASE),
    re.compile(r"\bHTTP/\d\.\d\s+[1-5]\d{2}\b", re.IGNORECASE),
    re.compile(r"\b(?:status|code|http_status)\s*[=:]\s*[1-5]\d{2}\b", re.IGNORECASE),
    re.compile(r"\b(?:exit[_ ]code|rc|errno)\s*[=:]?\s*\d{1,3}\b", re.IGNORECASE),
    re.compile(r"\bSIG[A-Z0-9]{2,8}\b"),
    re.compile(r"\(\d{1,3}:\s+[A-Za-z][^)]{2,40}\)"),
)

# Order is critical: compound tokens (URL, UUID, TS, IPv6:port, IPv4:port)
# must run before simpler tokens (path, hex, num).
_MASK_RULES: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "url",
        re.compile(
            r"\b(?:https?|tcp|udp|postgres(?:ql)?|redis|rediss|amqp|amqps|kafka|grpc|ws|wss)://"
            r"[^\s\"']+(?<![.,;:)\]}])",
            re.IGNORECASE,
        ),
        "<URL>",
    ),
    (
        "uuid",
        re.compile(
            r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
            r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
        ),
        "<UUID>",
    ),
    (
        "iso_ts",
        re.compile(
            r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d{1,9})?"
            r"(?:Z|[+-]\d{2}:?\d{2})?\b"
        ),
        "<TS>",
    ),
    (
        "syslog_ts",
        re.compile(
            r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d{1,2}\s+\d{2}:\d{2}:\d{2}\b"
            r"|\b\d{2}/(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)/\d{4}:\d{2}:\d{2}:\d{2}"
            r"(?:\s+[+-]\d{4})?\b"
        ),
        "<TS>",
    ),
    (
        "ipv6_bracket_port",
        re.compile(r"\[(?:[0-9a-fA-F]{0,4}:){2,7}[0-9a-fA-F]{0,4}\]:\d{1,5}"),
        "<IP>:<PORT>",
    ),
    (
        "ipv6",
        re.compile(
            r"\[(?:[0-9a-fA-F]{0,4}:){2,7}[0-9a-fA-F]{0,4}\]"
            r"|(?<![\w:<])(?:(?:[0-9a-fA-F]{1,4}:){7}[0-9a-fA-F]{1,4}"
            r"|(?:[0-9a-fA-F]{1,4}:){1,7}:"
            r"|:(?::[0-9a-fA-F]{1,4}){1,7}"
            r"|(?:[0-9a-fA-F]{1,4}:){1,6}:[0-9a-fA-F]{1,4}"
            r"|(?:[0-9a-fA-F]{1,4}:){1,5}(?::[0-9a-fA-F]{1,4}){1,2}"
            r"|(?:[0-9a-fA-F]{1,4}:){1,4}(?::[0-9a-fA-F]{1,4}){1,3}"
            r"|(?:[0-9a-fA-F]{1,4}:){1,3}(?::[0-9a-fA-F]{1,4}){1,4}"
            r"|(?:[0-9a-fA-F]{1,4}:){1,2}(?::[0-9a-fA-F]{1,4}){1,5}"
            r"|[0-9a-fA-F]{1,4}:(?::[0-9a-fA-F]{1,4}){1,6})(?![\w:>])"
        ),
        "<IP>",
    ),
    (
        "ipv4_port",
        re.compile(
            r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}"
            r"(?:25[0-5]|2[0-4]\d|1?\d?\d):\d{1,5}\b"
        ),
        "<IP>:<PORT>",
    ),
    (
        "ipv4",
        re.compile(
            r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}"
            r"(?:25[0-5]|2[0-4]\d|1?\d?\d)\b"
        ),
        "<IP>",
    ),
    (
        "port_kv",
        re.compile(r"\b(port\s*[=:]?\s*)\d{1,5}\b", re.IGNORECASE),
        r"\1<PORT>",
    ),
    (
        "unix_path",
        re.compile(r"(?<![\w<>:])/(?:[\w.\-]+/)+[\w.\-]+"),
        "<PATH>",
    ),
    (
        "hex",
        re.compile(
            r"\b0[xX][0-9a-fA-F]+\b"
            r"|\b(?=[0-9a-fA-F]{12,64}\b)(?=.*[a-fA-F])[0-9a-fA-F]{12,64}\b"
        ),
        "<HEX>",
    ),
    (
        "num",
        re.compile(
            r"(?<![\w<\x00])-?\d+(?:\.\d+)?"
            r"(?:(?=(?:ms|us|ns|s|%|KB|MB|GB|TB|KiB|MiB|GiB|TiB)(?![\w>\x00]))|(?![\w.>\x00]))"
        ),
        "<NUM>",
    ),
)


def template_hash(masked_template: str) -> str:
    """Deterministic cross-run identifier for a normalized template."""
    return hashlib.sha256(masked_template.encode("utf-8")).hexdigest()[:16]


def preprocessor_sha256() -> str:
    """SHA-256 of this module for train/serve drift detection in manifest.json."""
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


@dataclass(frozen=True)
class LogRecord:
    raw_message: str
    source: str = "unk"
    severity: str = "unk"
    service: str = "unk"


class LogPreprocessor:
    """Deterministic log preprocessor shared across Drain3, training, and inference."""

    def __init__(
        self,
        max_length: int = 256,
        head_tokens: int = 180,
        tail_tokens: int = 74,
    ) -> None:
        if head_tokens + tail_tokens > max_length:
            raise ValueError(
                f"head_tokens ({head_tokens}) + tail_tokens ({tail_tokens}) "
                f"must be <= max_length ({max_length})"
            )
        self.max_length = max_length
        self.head_tokens = head_tokens
        self.tail_tokens = tail_tokens

    @staticmethod
    def scrub_secrets(text: str) -> str:
        """Scrub ANSI escapes, credentials, tokens, and emails before any LLM call."""
        cleaned = _ANSI_RE.sub("", text).replace("\x00", "")
        for name, pattern, replacement in _SECRET_PII_RULES:
            if name == "api_secret":
                cleaned = pattern.sub(
                    lambda m: f"{m.group(1) or ''}<SECRET>", cleaned
                )
            else:
                cleaned = pattern.sub(replacement, cleaned)
        return cleaned

    @staticmethod
    def mask_message(text: str) -> str:
        """Scrub secrets/PII, protect high-signal codes, mask variables, collapse spaces."""
        cleaned = LogPreprocessor.scrub_secrets(text)
        masked = _WHITESPACE_RE.sub(" ", cleaned).strip()

        saved: list[str] = []

        def _stash(match: re.Match[str]) -> str:
            idx = len(saved)
            saved.append(match.group(0))
            return f"\x00P{idx}\x00"

        for pattern in _PROTECT_RULES:
            masked = pattern.sub(_stash, masked)

        for _, pattern, replacement in _MASK_RULES:
            masked = pattern.sub(replacement, masked)

        masked = _SENTINEL_RE.sub(lambda m: saved[int(m.group(1))], masked)
        return _WHITESPACE_RE.sub(" ", masked).strip()

    @staticmethod
    def _clean_tag(value: Optional[str]) -> str:
        if not value:
            return "unk"
        return _TAG_CLEAN_RE.sub("", value.strip().lower()) or "unk"

    def format_with_metadata(
        self,
        masked_message: str,
        source: str = "unk",
        severity: str = "unk",
        service: str = "unk",
        metadata_dropout: float = 0.0,
        drop_all_prob: float = 0.0,
        rng: Optional[random.Random] = None,
    ) -> str:
        """Prepend canonical metadata header with optional training-time dropout."""
        r = rng or random
        if drop_all_prob > 0 and r.random() < drop_all_prob:
            return f"[SRC: unk] [SEV: unk] [SVC: unk] {masked_message}"

        src = "unk" if (metadata_dropout > 0 and r.random() < metadata_dropout) else self._clean_tag(source)
        sev = "unk" if (metadata_dropout > 0 and r.random() < metadata_dropout) else self._clean_tag(severity)
        svc = "unk" if (metadata_dropout > 0 and r.random() < metadata_dropout) else self._clean_tag(service)
        return f"[SRC: {src}] [SEV: {sev}] [SVC: {svc}] {masked_message}"

    def preprocess_text(
        self,
        record: LogRecord,
        metadata_dropout: float = 0.0,
        drop_all_prob: float = 0.0,
        rng: Optional[random.Random] = None,
    ) -> str:
        """Mask raw message and attach canonical metadata prefix."""
        masked = self.mask_message(record.raw_message)
        return self.format_with_metadata(
            masked_message=masked,
            source=record.source,
            severity=record.severity,
            service=record.service,
            metadata_dropout=metadata_dropout,
            drop_all_prob=drop_all_prob,
            rng=rng,
        )

    def smart_tokenize(self, text: str, tokenizer: Any) -> dict[str, list[int]]:
        """Tokenize text to <= max_length keeping head_tokens + tail_tokens on overflow.

        Supports both transformers.PreTrainedTokenizerBase and tokenizers.Tokenizer.
        """
        if hasattr(tokenizer, "num_special_tokens_to_add"):
            num_special = int(tokenizer.num_special_tokens_to_add(pair=False))
            budget = max(self.max_length - num_special, 1)
            raw_ids: list[int] = list(tokenizer.encode(text, add_special_tokens=False))
            raw_ids = self._head_tail(raw_ids, budget)
            input_ids = list(tokenizer.build_inputs_with_special_tokens(raw_ids))
        else:
            tokenizer.no_truncation()
            full_ids = list(tokenizer.encode(text, add_special_tokens=True).ids)
            if len(full_ids) <= self.max_length:
                input_ids = full_ids
            else:
                raw_ids = list(tokenizer.encode(text, add_special_tokens=False).ids)
                probe_full = list(tokenizer.encode("a", add_special_tokens=True).ids)
                probe_raw = list(tokenizer.encode("a", add_special_tokens=False).ids)
                num_special = max(len(probe_full) - len(probe_raw), 0)
                budget = max(self.max_length - num_special, 1)
                prefix_len = (
                    probe_full.index(probe_raw[0])
                    if probe_raw and probe_raw[0] in probe_full
                    else 0
                )
                prefix = probe_full[:prefix_len]
                suffix = probe_full[prefix_len + len(probe_raw) :]
                input_ids = prefix + self._head_tail(raw_ids, budget) + suffix

        return {"input_ids": input_ids, "attention_mask": [1] * len(input_ids)}

    def _head_tail(self, ids: list[int], budget: int) -> list[int]:
        if len(ids) <= budget:
            return ids
        head = min(self.head_tokens, budget)
        tail = budget - head
        return (ids[:head] + ids[-tail:]) if tail > 0 else ids[:head]


@dataclass
class ExtractedTemplate:
    template_hash: str
    cluster_id: int
    masked_template: str
    count: int = 0
    raw_examples: list[str] = field(default_factory=list)
    sources: dict[str, int] = field(default_factory=dict)
    services: dict[str, int] = field(default_factory=dict)
    severities: dict[str, int] = field(default_factory=dict)


class DrainTemplateExtractor:
    """Mine Drain3 templates on masked message bodies only (excluding metadata headers).

    Stores secret-scrubbed raw_examples alongside observed source/service/severity counts.
    """

    def __init__(
        self,
        preprocessor: Optional[LogPreprocessor] = None,
        sim_th: float = 0.5,
        depth: int = 4,
        max_examples: int = 3,
        miner: Any = None,
    ) -> None:
        self.preprocessor = preprocessor or LogPreprocessor()
        self.max_examples = max_examples

        if miner is None:
            from drain3 import TemplateMiner
            from drain3.template_miner_config import TemplateMinerConfig

            config = TemplateMinerConfig()
            config.drain_sim_th = sim_th
            config.drain_depth = depth
            config.drain_max_children = 100
            config.profiling_enabled = False
            config.masking_instructions = []
            miner = TemplateMiner(config=config)

        self.miner = miner
        self._by_cluster: dict[int, ExtractedTemplate] = {}
        self._sources: dict[int, Counter[str]] = {}
        self._services: dict[int, Counter[str]] = {}
        self._severities: dict[int, Counter[str]] = {}

    def ingest(self, records: Iterable[LogRecord]) -> list[ExtractedTemplate]:
        for rec in records:
            masked_body = self.preprocessor.mask_message(rec.raw_message)
            safe_example = self.preprocessor.scrub_secrets(rec.raw_message)
            result = self.miner.add_log_message(masked_body)
            cluster_id: int = result["cluster_id"]
            template_str: str = result["template_mined"]
            t_hash = template_hash(template_str)

            src = self.preprocessor._clean_tag(rec.source)
            svc = self.preprocessor._clean_tag(rec.service)
            sev = self.preprocessor._clean_tag(rec.severity)

            if cluster_id not in self._by_cluster:
                self._by_cluster[cluster_id] = ExtractedTemplate(
                    template_hash=t_hash,
                    cluster_id=cluster_id,
                    masked_template=template_str,
                    count=1,
                    raw_examples=[safe_example],
                )
                self._sources[cluster_id] = Counter({src: 1})
                self._services[cluster_id] = Counter({svc: 1})
                self._severities[cluster_id] = Counter({sev: 1})
            else:
                entry = self._by_cluster[cluster_id]
                entry.count += 1
                entry.masked_template = template_str
                entry.template_hash = t_hash
                self._sources[cluster_id][src] += 1
                self._services[cluster_id][svc] += 1
                self._severities[cluster_id][sev] += 1
                if (
                    len(entry.raw_examples) < self.max_examples
                    and safe_example not in entry.raw_examples
                ):
                    entry.raw_examples.append(safe_example)

        out: list[ExtractedTemplate] = []
        for cid, entry in self._by_cluster.items():
            entry.sources = dict(self._sources[cid])
            entry.services = dict(self._services[cid])
            entry.severities = dict(self._severities[cid])
            out.append(entry)
        return out

    def export_jsonl(self, output_path: str | Path) -> int:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        templates = sorted(self._by_cluster.values(), key=lambda t: t.template_hash)
        with path.open("w", encoding="utf-8") as f:
            for tmpl in templates:
                f.write(json.dumps(asdict(tmpl), ensure_ascii=False) + "\n")
        return len(templates)
