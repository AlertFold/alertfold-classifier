"""Mine deterministic, zero-hallucination dedup pairs and hard near-misses from real datasets and formats.toml.

Produces clean pairs ready for `split_dataset.py` with full provenance (`source_system`, `license`,
`label_basis`, `template_hash_a`, `template_hash_b`) and `only_to_test` exclusion:

  From real timelines (`ITBench-Lite`, `RCAEval`, `AIT-ADS`):
    - real_repeat                (1.0): two distinct raw events sharing the exact same masked template_hash
    - real_same_service_distinct (0.0): different template_hash from the same source + service (high overlap first)
    - real_high_overlap_distinct (0.0): different template_hash from the same source with token Jaccard 0.35-0.85

  From `data/formats.toml` (all marked `split_pin = "train"`):
    - format_value_variant       (1.0): same format string filled with two distinct value draws
    - format_firing_resolved     (0.9): polarity-verified Firing <-> Resolved pairs from FIRING_RESOLVED_SPECS
                                        (rejects identical texts or same-polarity bugs like completed <-> completed)
"""

from __future__ import annotations

import argparse
import json
import random
import re
import tomllib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from build_format_pairs import (
    FIRING_RESOLVED_SPECS,
    _find_format,
    _load_formats,
    _placeholders,
    _render_template,
    _sample_bindings,
)
from log_preprocessor import LogPreprocessor, template_hash
from mine_diverse_logs import structural_skeleton
from only_to_test import heldout_hashes, is_test_only_pair
from paths import safe_path

ROOT = Path(__file__).resolve().parent.parent
_WORD_RE = re.compile(r"[a-z0-9_]+")
_ALPHA_WORD_RE = re.compile(r"\b[a-z]{3,}\b")
_PLACEHOLDER_TAG_RE = re.compile(r"<[A-Z_]+>")
_FQDN_HOST_RE = re.compile(r"\b(?:[a-z0-9-]+\.)+(?:com|org|net|biz|info|local|internal|svc|cluster)\b(?::(?:<NUM>|\d+))?", re.I)
_SYSLOG_HOST_RE = re.compile(r"(<TS>\s+)[a-zA-Z0-9._-]+(\s+[a-zA-Z0-9._-]+(?:\[<NUM>\])?:)")
_SUDO_RE = re.compile(r"(sudo:\s+)[A-Za-z0-9._-]+(\s*:\s*TTY=)[^\s;]+(\s*;\s*PWD=)[^\s;]+")
_SU_SWITCH_RE = re.compile(r"(su\[<NUM>\]:\s+\+\s+(?:<PATH>|/dev/pts/(?:<NUM>|\d+))\s+)[A-Za-z0-9._-]+:[A-Za-z0-9._-]+")
_THREAD_RE = re.compile(r"\[(?:[a-z-]+-)?(?:<NUM>|\d+)-exec-(?:<NUM>|\d+)\]", re.I)
_CONTEXT_WORDS_RE = re.compile(r"(context_words=)\[[^\]]*\]", re.I)
_KEY_ANGLE_VAL_RE = re.compile(r"\b(user|session|rip|lip|logname|ruser|rhost|tty|pwd)=<[^>]+>|\b(user|session|rip|lip|logname|ruser|rhost)=[^\s,;)]+", re.I)
_MONTH_DAY_TIME_RE = re.compile(r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+<NUM>\s+(?:<TIME>|<TS>)\b")
_ID_LIST_RE = re.compile(r"\[(?:\s*['\"][A-Za-z0-9_-]{4,}['\"]\s*,?){2,}\s*\]")
_KV_ID_RE = re.compile(
    r"\b(product_id|product_ids|order_id|user_id|userid|customer_id|session_id|tracking_id|"
    r"item_id|request_id|trace_id|span_id|cart_id|transaction_id|cookie)\s*([=:]\s*)(?:['\"][^'\"]+['\"]|[A-Za-z0-9._-]{8,})",
    re.I,
)
_ALNUM_ID_RE = re.compile(r"\b(?=[A-Za-z0-9_-]*\d)(?=[A-Za-z0-9_-]*[A-Za-z])[A-Za-z0-9_-]{8,}\b")
_QUOTED_HEX_RE = re.compile(r"['\"][0-9a-fA-F]{6,}['\"]")
_NOISE_WORDS = frozenset({
    "num", "nums", "ts", "ip", "port", "hex", "uuid", "path", "url", "email",
    "pod", "rs", "id", "ids", "val", "host", "dow", "time", "date", "syslog",
    "user", "http", "req", "rand", "thread",
    "jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec",
    "mon", "tue", "wed", "thu", "fri", "sat", "sun",
})
_K8S_GEN_NAME_RE = re.compile(r"\b([a-z][a-z0-9]*(?:-[a-z0-9]+){2,})-([a-z0-9]{5})\b")
_CREATE_OBJ_RE = re.compile(r"(Create new object:\s+[a-z][a-z0-9-]+)-[a-z0-9]{5}(?=\s|$)")
_USER_VAL_RE = re.compile(r"\b((?:for\s+(?:invalid\s+)?user|invalid\s+user|FAILED\s+LOGIN\s+for)\s+)[A-Za-z0-9._-]+", re.I)
_HTTP_REQ_RE = re.compile(
    r'"(?:GET|POST|PUT|DELETE|PATCH|HEAD|OPTIONS|PROPFIND|MKCOL|COPY|MOVE|LOCK|UNLOCK|TRACE|CONNECT)\s+[^"]+\s+HTTP/[^"]+"',
    re.I,
)
_HTTP_METHOD_RE = re.compile(
    r'"(GET|POST|PUT|DELETE|PATCH|HEAD|OPTIONS|PROPFIND|MKCOL|COPY|MOVE|LOCK|UNLOCK|TRACE|CONNECT)\s',
    re.I,
)
_WEB_ACCESS_ERR_RE = re.compile(r"(Web server <NUM> error code\.\s+<IP>\s+-\s+-\s+\[<TS>\]).*")
_ACCESS_LOG_TS_RE = re.compile(r"\[<TS>\]|\[[^\]]{15,32}\+\d{4}\]")
_QUOTED_UA_RE = re.compile(r'"Mozilla/[^"]*"')
_FIRING_RE = re.compile(r"\b(fail|failed|failure|err|error|err-|down|critical|unhealthy|degraded|problem|bad|timeout|expired)\b", re.I)
_RESOLVED_RE = re.compile(r"\b(ok|ok-|success|successful|successfully|succeeded|finished|completed|resolved|recovered|healthy|up)\b", re.I)
_NEG_FAIL_RE = re.compile(r"\b(fail|failed|failure|err|error|timeout|expired|applied|apply|down|unhealthy|degraded|critical)\b", re.I)
_NEG_RECOVER_RE = re.compile(r"\b(recovered|recover|resolved|resolve|healthy)\b", re.I)
_HTTP_STATUS_RE = re.compile(r'(?:HTTP/\d\.\d"\s+([1-5]\d{2})\b|\b([45]\d{2})\s+(?:Internal|Bad|Not|Service|Unauthorized|Forbidden|Gateway))')
_API_SVC_RE = re.compile(r"/api/v\d+/([a-z0-9_-]+)(?:/([a-z0-9_-]+))?", re.I)
_JAVA_METHOD_RE = re.compile(r"\bat\s+([a-zA-Z0-9_$.]+)\(")
_SEMANTIC_STATUS_WORDS = frozenset({
    "internal", "unavailable", "forbidden", "unauthorized", "timeout", "denied",
    "refused", "reset", "bad", "gateway", "overflow", "exhausted", "corrupt",
})


def _repeat_has_semantic_conflict(raw_a: str, raw_b: str) -> bool:
    """Reject real_repeat pairs where aggressive masking collapsed distinct errors, APIs, methods, or HTTP verbs."""
    sa = {m.group(1) or m.group(2) for m in _HTTP_STATUS_RE.finditer(raw_a)}
    sb = {m.group(1) or m.group(2) for m in _HTTP_STATUS_RE.finditer(raw_b)}
    if sa and sb and sa != sb:
        return True
    va = {m.upper() for m in _HTTP_METHOD_RE.findall(raw_a)}
    vb = {m.upper() for m in _HTTP_METHOD_RE.findall(raw_b)}
    if va and vb and va != vb:
        return True
    aa = {m.group(1).lower() for m in _API_SVC_RE.finditer(raw_a)}
    ab = {m.group(1).lower() for m in _API_SVC_RE.finditer(raw_b)}
    if aa and ab and aa != ab:
        return True
    ma = set(_JAVA_METHOD_RE.findall(raw_a))
    mb = set(_JAVA_METHOD_RE.findall(raw_b))
    if ma and mb and ma != mb:
        return True
    wa = set(_ALPHA_WORD_RE.findall(raw_a.lower())) & _SEMANTIC_STATUS_WORDS
    wb = set(_ALPHA_WORD_RE.findall(raw_b.lower())) & _SEMANTIC_STATUS_WORDS
    if wa != wb and (wa or wb):
        return True
    return False


def _dedup_skeleton(masked: str, source: str) -> str:
    """Normalize dynamic host/pod/ID/list/user/HTTP-target tokens so same-template variants collapse."""
    origin = "wazuh" if source == "ait-ads" else ""
    s = structural_skeleton(masked, origin)
    s = _MONTH_DAY_TIME_RE.sub("<TS>", s)
    s = _FQDN_HOST_RE.sub("<HOST>", s)
    s = _SYSLOG_HOST_RE.sub(r"\1<HOST>\2", s)
    s = _SUDO_RE.sub(r"\1<USER>\2<TTY>\3<PATH>", s)
    s = _SU_SWITCH_RE.sub(r"\1<USER>:<USER>", s)
    s = _THREAD_RE.sub("[<THREAD>]", s)
    s = _CONTEXT_WORDS_RE.sub(r"\1[<VAL>]", s)
    s = _KEY_ANGLE_VAL_RE.sub(lambda m: f"{m.group(1) or m.group(2)}=<VAL>", s)
    s = _ACCESS_LOG_TS_RE.sub("[<TS>]", s)
    s = re.sub(r"(?:<HOST>\s+)?(<IP>\s+-\s+-\s+\[<TS>\])", r"\1", s)
    s = _WEB_ACCESS_ERR_RE.sub(r"\1 <ACCESS_LOG>", s)
    s = _HTTP_REQ_RE.sub('"<HTTP_REQ>"', s)
    s = _QUOTED_UA_RE.sub('"<UA>"', s)
    s = _USER_VAL_RE.sub(r"\1<USER>", s)
    # Collapse K8s generateName 5-char random suffixes without collapsing real words like -chaos/-delay/-proxy.
    s = _CREATE_OBJ_RE.sub(r"\1-<RAND>", s)
    def _mask_gen_suffix(m: re.Match[str]) -> str:
        prefix, suf = m.group(1), m.group(2)
        if any(c.isdigit() for c in suf) or not any(c in "aeiou" for c in suf):
            return f"{prefix}-<RAND>"
        return m.group(0)
    s = _K8S_GEN_NAME_RE.sub(_mask_gen_suffix, s)
    s = _ID_LIST_RE.sub("[<IDS>]", s)
    s = _KV_ID_RE.sub(r"\1\2<ID>", s)
    s = _QUOTED_HEX_RE.sub("'<HEX>'", s)
    # Collapse remaining mixed alphanumeric IDs (skipping <TAGS>, dotted java/file names, and URLs already masked).
    def _mask_alnum(m: re.Match[str]) -> str:
        tok = m.group(0)
        # Keep version-like words or snake_case identifiers with mostly letters
        letters = sum(1 for c in tok if c.isalpha())
        digits = sum(1 for c in tok if c.isdigit())
        if digits >= 2 or (digits >= 1 and letters <= 10 and tok.isupper()):
            return "<ID>"
        return tok
    s = _ALNUM_ID_RE.sub(_mask_alnum, s)
    s = re.sub(r"\b(?:set\s+)?cookie[a-z0-9_-]{6,}\b", "cookie<ID>", s, flags=re.I)
    s = " ".join(s.split())
    return s


def _alpha_words(skel: str) -> frozenset[str]:
    stripped = _PLACEHOLDER_TAG_RE.sub(" ", skel).lower()
    return frozenset(w for w in _ALPHA_WORD_RE.findall(stripped) if w not in _NOISE_WORDS)


def _has_meaningful_diff(skel_a: str, skel_b: str) -> bool:
    """True only when two skeletons genuinely differ in non-placeholder alphabetic wording."""
    if not skel_a or not skel_b or skel_a == skel_b:
        return False
    wa = _alpha_words(skel_a)
    wb = _alpha_words(skel_b)
    if not wa or not wb:
        return False
    sym = wa ^ wb
    return len(sym) >= 2


def _tokens(text: str) -> frozenset[str]:
    return frozenset(
        w for w in _WORD_RE.findall(_PLACEHOLDER_TAG_RE.sub(" ", text).lower())
        if w not in _NOISE_WORDS
    )


def _jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a or not b:
        return 0.0
    u = len(a | b)
    return (len(a & b) / u) if u else 0.0


def _opposite_polarity(a: str, b: str) -> bool:
    fa, ra = bool(_NEG_FAIL_RE.search(a)), bool(_NEG_RECOVER_RE.search(a))
    fb, rb = bool(_NEG_FAIL_RE.search(b)), bool(_NEG_RECOVER_RE.search(b))
    # One side clearly firing/active-fault and the other clearly recovered/resolved.
    return (fa and not ra and rb and not fb) or (fb and not rb and ra and not fa)


def _mine_from_timelines_with_stats(
    timelines_path: Path,
    pp: LogPreprocessor,
    *,
    max_repeats: int = 1200,
    max_same_svc_neg: int = 1200,
    max_overlap_neg: int = 800,
    max_repeat_per_skel: int = 2,
    max_neg_per_skel: int = 4,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    rng = random.Random(seed)
    stats = {"rejected_repeat_conflicts": 0, "rejected_opposite_polarity_negs": 0}
    by_hash: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_raw_per_hash: dict[str, set[str]] = defaultdict(set)
    tpl_meta: dict[str, dict[str, Any]] = {}
    seen_skel_for_neg: set[str] = set()
    by_src_svc: dict[tuple[str, str], list[str]] = defaultdict(list)
    by_src_tok: dict[tuple[str, str], list[str]] = defaultdict(list)

    with timelines_path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            tl = json.loads(line)
            src = str(tl.get("source") or "unknown")
            lic = str(tl.get("license") or "")
            inc_id = str(tl.get("incident_id") or "")
            for ev in tl.get("events") or []:
                raw = " ".join(str(ev.get("text") or "").split())
                if not raw:
                    continue
                masked = pp.mask_message(raw)
                if not masked:
                    continue
                # Always compute template_hash from the exact emitted text masked by LogPreprocessor
                # (never trust stale pre-normalized hashes from timelines.jsonl).
                th = template_hash(masked)
                svc = str(ev.get("service") or "").strip().lower()
                if th not in tpl_meta:
                    skel = _dedup_skeleton(masked, src)
                    skel_h = template_hash(skel)
                    toks = _tokens(skel)
                    tpl_meta[th] = {
                        "hash": th,
                        "text": raw,
                        "masked": masked,
                        "skel": skel,
                        "skel_hash": skel_h,
                        "tokens": toks,
                        "source": src,
                        "license": lic,
                        "service": svc,
                        "incident_id": inc_id,
                    }
                    # Keep at most one representative per dedup skeleton in negative candidate pools.
                    if skel_h not in seen_skel_for_neg:
                        seen_skel_for_neg.add(skel_h)
                        if svc:
                            by_src_svc[(src, svc)].append(th)
                        for tok in list(sorted(toks))[:4]:
                            if len(tok) >= 4:
                                by_src_tok[(src, tok)].append(th)
                if raw not in seen_raw_per_hash[th] and len(by_hash[th]) < 6:
                    seen_raw_per_hash[th].add(raw)
                    by_hash[th].append({"raw": raw, "incident_id": inc_id, "source": src, "license": lic, "service": svc})

    pairs: list[dict[str, Any]] = []
    used_pair_keys: set[tuple[str, str, str]] = set()
    repeat_skel_count: Counter[str] = Counter()

    # 1. Exact real repeats (distinct raw messages -> identical masked template_hash, conflict-checked)
    repeat_candidates = [th for th, items in by_hash.items() if len(items) >= 2]
    rng.shuffle(repeat_candidates)
    for th in repeat_candidates:
        if len(pairs) >= max_repeats:
            break
        sh = tpl_meta[th]["skel_hash"]
        if repeat_skel_count[sh] >= max_repeat_per_skel:
            continue
        items = by_hash[th]
        rng.shuffle(items)
        chosen: tuple[dict[str, Any], dict[str, Any]] | None = None
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                a, b = items[i], items[j]
                if a["raw"] == b["raw"]:
                    continue
                if _repeat_has_semantic_conflict(a["raw"], b["raw"]):
                    stats["rejected_repeat_conflicts"] += 1
                    continue
                chosen = (a, b)
                break
            if chosen is not None:
                break
        if chosen is None:
            continue
        a, b = chosen
        repeat_skel_count[sh] += 1
        pairs.append({
            "a": a["raw"],
            "b": b["raw"],
            "score": 1.0,
            "pair_type": "real_repeat",
            "source_system": a["source"],
            "license": a["license"],
            "incident_id": a["incident_id"],
            "template_hash_a": th,
            "template_hash_b": th,
            "label_basis": "same_masked_template_distinct_raw_conflict_checked",
        })

    # Shared negative skeleton reuse counter across BOTH negative miners prevents hubness > max_neg_per_skel.
    neg_skel_count: Counter[str] = Counter()

    # 2. Hard same-service negatives (different dedup skeleton, same real source+service, moderate-high overlap)
    svc_neg: list[dict[str, Any]] = []
    svc_groups = list(by_src_svc.items())
    rng.shuffle(svc_groups)
    for (src, svc), hashes in svc_groups:
        uniq = list(dict.fromkeys(hashes))
        if len(uniq) < 2:
            continue
        rng.shuffle(uniq)
        sample_h = uniq[:40]
        cand_list: list[tuple[float, float, str, str]] = []
        for i in range(len(sample_h)):
            for j in range(i + 1, min(len(sample_h), i + 16)):
                ha, hb = sample_h[i], sample_h[j]
                ma, mb = tpl_meta[ha], tpl_meta[hb]
                if ma["skel_hash"] == mb["skel_hash"]:
                    continue
                if not _has_meaningful_diff(ma["skel"], mb["skel"]):
                    continue
                if _opposite_polarity(ma["text"], mb["text"]):
                    stats["rejected_opposite_polarity_negs"] += 1
                    continue
                jac = _jaccard(ma["tokens"], mb["tokens"])
                if 0.15 <= jac <= 0.72:
                    cand_list.append((abs(jac - 0.50), jac, ha, hb))
        cand_list.sort()
        for _dist, jac, ha, hb in cand_list[:12]:
            ma, mb = tpl_meta[ha], tpl_meta[hb]
            sha, shb = ma["skel_hash"], mb["skel_hash"]
            if neg_skel_count[sha] >= max_neg_per_skel or neg_skel_count[shb] >= max_neg_per_skel:
                continue
            key = ("neg", min(sha, shb), max(sha, shb))
            if key in used_pair_keys:
                continue
            used_pair_keys.add(key)
            neg_skel_count[sha] += 1
            neg_skel_count[shb] += 1
            svc_neg.append({
                "a": ma["text"],
                "b": mb["text"],
                "score": 0.0,
                "pair_type": "real_same_service_distinct",
                "jaccard": round(jac, 3),
                "source_system": src,
                "license": ma["license"],
                "incident_id": ma["incident_id"],
                "template_hash_a": ha,
                "template_hash_b": hb,
                "label_basis": "same_service_different_skeleton_wording",
            })
            if len(svc_neg) >= max_same_svc_neg * 2:
                break
        if len(svc_neg) >= max_same_svc_neg * 2:
            break
    svc_neg.sort(key=lambda r: (abs(r["jaccard"] - 0.50), r["template_hash_a"]))
    kept_svc_neg = svc_neg[:max_same_svc_neg]
    pairs.extend(kept_svc_neg)

    # Recompute neg_skel_count strictly from emitted same-service negatives (dropped excess shouldn't block overlap).
    neg_skel_count = Counter()
    for row in kept_svc_neg:
        neg_skel_count[tpl_meta[row["template_hash_a"]]["skel_hash"]] += 1
        neg_skel_count[tpl_meta[row["template_hash_b"]]["skel_hash"]] += 1
    used_pair_keys = {
        ("neg", min(tpl_meta[r["template_hash_a"]]["skel_hash"], tpl_meta[r["template_hash_b"]]["skel_hash"]),
         max(tpl_meta[r["template_hash_a"]]["skel_hash"], tpl_meta[r["template_hash_b"]]["skel_hash"]))
        for r in kept_svc_neg
    }

    # 3. High lexical-overlap negatives (different dedup skeleton, same source, Jaccard 0.30-0.72)
    ov_neg: list[dict[str, Any]] = []
    buckets = list(by_src_tok.items())
    rng.shuffle(buckets)
    for (src, _tok), hashes in buckets:
        if len(hashes) < 2:
            continue
        uniq = list(dict.fromkeys(hashes))
        rng.shuffle(uniq)
        for i in range(min(len(uniq), 24)):
            for j in range(i + 1, min(len(uniq), i + 12)):
                ha, hb = uniq[i], uniq[j]
                ma, mb = tpl_meta[ha], tpl_meta[hb]
                sha, shb = ma["skel_hash"], mb["skel_hash"]
                if sha == shb:
                    continue
                if neg_skel_count[sha] >= max_neg_per_skel or neg_skel_count[shb] >= max_neg_per_skel:
                    continue
                key = ("neg", min(sha, shb), max(sha, shb))
                if key in used_pair_keys:
                    continue
                if not _has_meaningful_diff(ma["skel"], mb["skel"]):
                    continue
                if _opposite_polarity(ma["text"], mb["text"]):
                    stats["rejected_opposite_polarity_negs"] += 1
                    continue
                jac = _jaccard(ma["tokens"], mb["tokens"])
                if 0.30 <= jac <= 0.72:
                    used_pair_keys.add(key)
                    neg_skel_count[sha] += 1
                    neg_skel_count[shb] += 1
                    ov_neg.append({
                        "a": ma["text"],
                        "b": mb["text"],
                        "score": 0.0,
                        "pair_type": "real_high_overlap_distinct",
                        "jaccard": round(jac, 3),
                        "source_system": src,
                        "license": ma["license"],
                        "incident_id": ma["incident_id"],
                        "template_hash_a": ha,
                        "template_hash_b": hb,
                        "label_basis": "different_skeleton_wording_high_lexical_overlap",
                    })
                    if len(ov_neg) >= max_overlap_neg:
                        break
            if len(ov_neg) >= max_overlap_neg:
                break
        if len(ov_neg) >= max_overlap_neg:
            break
    pairs.extend(ov_neg)
    return pairs, stats


def mine_from_timelines(
    timelines_path: Path,
    pp: LogPreprocessor,
    *,
    max_repeats: int = 1200,
    max_same_svc_neg: int = 1200,
    max_overlap_neg: int = 800,
    max_repeat_per_skel: int = 2,
    max_neg_per_skel: int = 4,
    seed: int = 42,
) -> list[dict[str, Any]]:
    pairs, _stats = _mine_from_timelines_with_stats(
        timelines_path,
        pp,
        max_repeats=max_repeats,
        max_same_svc_neg=max_same_svc_neg,
        max_overlap_neg=max_overlap_neg,
        max_repeat_per_skel=max_repeat_per_skel,
        max_neg_per_skel=max_neg_per_skel,
        seed=seed,
    )
    return pairs


def mine_from_formats(
    formats_path: Path,
    pp: LogPreprocessor,
    *,
    max_variants: int = 800,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], int]:
    """Mine clean value-variant repeats (1.0) and polarity-verified Firing<->Resolved pairs (0.9)."""
    rng = random.Random(seed)
    by_tool, values = _load_formats(formats_path)
    pairs: list[dict[str, Any]] = []
    rejected_fr = 0

    def render_tuple(entry: tuple[str, str, str], draw_seed: int) -> str:
        _, title, summary = entry
        local_rng = random.Random(draw_seed)
        bindings = _sample_bindings(_placeholders(title, summary), values, local_rng)
        return " ".join(_render_template(title, summary, bindings).split()).strip()

    # 1. Clean Firing <-> Resolved pairs from explicit specs WITH shared entity bindings, polarity & non-identity guard
    for idx, (tool_name, f_file, f_sub, r_file, r_sub) in enumerate(FIRING_RESOLVED_SPECS):
        entries = by_tool.get(tool_name)
        if not entries:
            continue
        f_entry = _find_format(entries, f_file, f_sub)
        r_entry = _find_format(entries, r_file, r_sub)
        if not f_entry or not r_entry:
            continue
        _, f_title, f_summary = f_entry
        _, r_title, r_summary = r_entry
        shared_ph = sorted(set(_placeholders(f_title, f_summary)) | set(_placeholders(r_title, r_summary)))
        bindings = _sample_bindings(shared_ph, values, random.Random(seed + idx * 17))
        f_raw = " ".join(_render_template(f_title, f_summary, bindings).split()).strip()
        r_raw = " ".join(_render_template(r_title, r_summary, bindings).split()).strip()
        if not f_raw or not r_raw or f_raw == r_raw:
            rejected_fr += 1
            continue
        f_has_bad = bool(_FIRING_RE.search(f_raw))
        r_has_ok = bool(_RESOLVED_RE.search(r_raw))
        if not (f_has_bad and r_has_ok) or (bool(_RESOLVED_RE.search(f_raw)) and not f_has_bad):
            rejected_fr += 1
            continue
        pairs.append({
            "a": f_raw,
            "b": r_raw,
            "score": 0.9,
            "pair_type": "format_firing_resolved",
            "source_system": tool_name,
            "license": "formats.toml",
            "incident_id": f"fmt-fr-{idx}",
            "template_hash_a": template_hash(pp.mask_message(f_raw)),
            "template_hash_b": template_hash(pp.mask_message(r_raw)),
            "split_pin": "train",
            "label_basis": "explicit_firing_resolved_spec_shared_entity_polarity_checked",
        })

    # 2. Value-variant repeats from real tool format strings (same format, different invented values)
    all_fmts = [(tname, entry) for tname, entries in by_tool.items() for entry in entries]
    rng.shuffle(all_fmts)
    var_count = 0
    for idx, (tool_name, entry) in enumerate(all_fmts):
        if var_count >= max_variants:
            break
        a = render_tuple(entry, seed + 10000 + idx * 2)
        b = render_tuple(entry, seed + 10001 + idx * 2)
        if not a or not b or a == b:
            continue
        tha = template_hash(pp.mask_message(a))
        thb = template_hash(pp.mask_message(b))
        pairs.append({
            "a": a,
            "b": b,
            "score": 1.0,
            "pair_type": "format_value_variant",
            "source_system": tool_name,
            "license": "formats.toml",
            "incident_id": f"fmt-var-{idx}",
            "template_hash_a": tha,
            "template_hash_b": thb,
            "split_pin": "train",
            "label_basis": "same_format_string_different_values",
        })
        var_count += 1
    return pairs, rejected_fr


def main() -> None:
    p = argparse.ArgumentParser(description="Mine clean real dedup pairs and hard near-misses.")
    p.add_argument("--timelines", default="data/labels/incidents/timelines.jsonl")
    p.add_argument("--formats", default="data/formats.toml")
    p.add_argument("--out", default="data/labels/incidents/real_dedup_pairs.jsonl")
    p.add_argument("--out-card", default="data/labels/incidents/real_dedup_card.json")
    p.add_argument("--max-repeats", type=int, default=1200)
    p.add_argument("--max-same-svc-neg", type=int, default=1200)
    p.add_argument("--max-overlap-neg", type=int, default=800)
    p.add_argument("--max-format-variants", type=int, default=800)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    pp = LogPreprocessor()
    pairs, mine_stats = _mine_from_timelines_with_stats(
        safe_path(args.timelines),
        pp,
        max_repeats=args.max_repeats,
        max_same_svc_neg=args.max_same_svc_neg,
        max_overlap_neg=args.max_overlap_neg,
        seed=args.seed,
    )
    fmt_pairs, rej_fr = mine_from_formats(
        safe_path(args.formats),
        pp,
        max_variants=args.max_format_variants,
        seed=args.seed,
    )
    pairs.extend(fmt_pairs)

    # Strictly drop anything touching heldout / use="test" sources
    gone = set(heldout_hashes())
    clean: list[dict[str, Any]] = []
    dropped_test = 0
    for pr in pairs:
        if is_test_only_pair(pr, gone):
            dropped_test += 1
            continue
        clean.append(pr)

    neg_jacs = sorted(float(p["jaccard"]) for p in clean if p["score"] == 0.0 and "jaccard" in p)
    neg_hub: Counter[str] = Counter()
    for p in clean:
        if p["score"] == 0.0:
            neg_hub[p["template_hash_a"]] += 1
            neg_hub[p["template_hash_b"]] += 1

    out_p = safe_path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("w", encoding="utf-8") as f:
        for pr in clean:
            f.write(json.dumps(pr, ensure_ascii=False) + "\n")

    card = {
        "total_pairs": len(clean),
        "verified": False,
        "verification_basis": "rule_mined_skeleton_and_polarity_checked_not_human_verified",
        "dropped_test_only": dropped_test,
        "rejected_firing_resolved_specs": rej_fr,
        "rejected_repeat_conflicts": mine_stats["rejected_repeat_conflicts"],
        "rejected_opposite_polarity_negs": mine_stats["rejected_opposite_polarity_negs"],
        "max_negative_template_reuse": neg_hub.most_common(1)[0][1] if neg_hub else 0,
        "negative_jaccard": {
            "min": neg_jacs[0] if neg_jacs else 0.0,
            "p50": neg_jacs[len(neg_jacs) // 2] if neg_jacs else 0.0,
            "max": neg_jacs[-1] if neg_jacs else 0.0,
        },
        "by_pair_type": dict(Counter(p["pair_type"] for p in clean).most_common()),
        "by_score": {str(k): v for k, v in sorted(Counter(p["score"] for p in clean).items())},
        "by_source": dict(Counter(p["source_system"] for p in clean).most_common(15)),
        "output": str(out_p),
    }
    card_p = safe_path(args.out_card)
    card_p.write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(card, indent=2))


if __name__ == "__main__":
    main()
