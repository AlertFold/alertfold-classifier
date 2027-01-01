"""Mine a clean, structurally diverse ~2k-5k real log/event/alert slice from real_log_templates.jsonl.

Collapses Kubernetes pod/ReplicaSet hash suffixes, high-cardinality demo/HTTP request variations,
and near-duplicate Drain3 clusters per (source, origin, event_type), while keeping rare error/warning
and long (>=60 word) messages prioritized.

Output schema matches `panel-labeler` and `adapt_texts.py` (preserving source/license/template_hash).
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from log_preprocessor import LogPreprocessor, template_hash
from only_to_test import is_test_only
from paths import safe_path

_K8S_POD_RE = re.compile(r"\b([a-z0-9]+(?:-[a-z0-9]+)*)-[a-f0-9]{6,10}-[a-z0-9]{5}\b")
_K8S_RS_RE = re.compile(r"\b([a-z0-9]+(?:-[a-z0-9]+)*)-[0-9a-f]{8,10}\b")
_URL_SEG_HEX_RE = re.compile(r"/[0-9a-fA-F]{12,}\b")
_WEEKDAY_RE = re.compile(r"\b(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)\b")
_EMPTY_K8S_RE = re.compile(r"^\[(?:Warning|Normal)\]\s+\w+\s+\(/\):\s*$")
_JSON_VAL_RE = re.compile(r'("(?:street|city|postcode|country|email|name|username|userID|id|number|card|cvv|expiration|address|phone|token|session|order_id|item_id|product_id|tracking_id)"\s*:\s*)"[^"]*"', re.I)
_WAZUH_HOST_RE = re.compile(r"(<TS>\s+)[a-zA-Z0-9._-]+(\s+[a-zA-Z0-9._-]+\[<NUM>\]:)")
_AMINER_AUDIT_RE = re.compile(r'acct="[^"]*"|res=\w+|ses=<NUM>|pid=<NUM>|auid=<NUM>|uid=<NUM>')
_SIGNAL_RE = re.compile(
    r"\b(error|err|fail|failed|failure|timeout|timed out|refused|denied|unhealthy|crash|"
    r"backoff|oom|killed|evict|panic|exception|traceback|unavailable|reset|broken|dropped|"
    r"unauthorized|forbidden|attack|scan|brute|exploit|warning|warn|fatal|critical|degraded|"
    r"restart|throttl|latency|slow|full|exhaust|corrupt|invalid|expired|revoked|missing)\b",
    re.I,
)


def structural_skeleton(masked: str, origin: str) -> str:
    s = masked
    # Collapse k8s pod/replicaset hashes everywhere
    s = _K8S_POD_RE.sub(r"\1-<POD>", s)
    s = _K8S_RS_RE.sub(r"\1-<RS>", s)
    s = _URL_SEG_HEX_RE.sub("/<ID>", s)
    # Collapse noisy JSON demo payload values
    s = _JSON_VAL_RE.sub(r'\1"<VAL>"', s)
    if origin == "wazuh":
        s = _WAZUH_HOST_RE.sub(r"\1<HOST>\2", s)
    elif origin == "aminer":
        s = _AMINER_AUDIT_RE.sub(lambda m: m.group(0).split("=")[0] + "=<V>", s)
        s = re.sub(r"/model/[a-zA-Z0-9_/]+", "/model/<P>", s)
    s = _WEEKDAY_RE.sub("<DOW>", s)
    # Collapse repeated whitespace and trailing punctuation jitter
    s = " ".join(s.split())
    # Drop dynamic query strings in HTTP logs
    s = re.sub(r"\?[^\s]+", "?<Q>", s)
    # Collapse long numeric/id token runs
    s = re.sub(r"(?:<NUM>\s*){3,}", "<NUMS> ", s)
    return s.strip()


def _drain_style_cluster_stdlib(items: list[dict[str, Any]], sim_th: float = 0.55) -> list[dict[str, Any]]:
    """Fast pure-stdlib Drain-inspired template clustering per (source, origin)."""
    # Bucket by (source, origin, token_len_bucket, first_2_tokens) for O(1) lookup on large sets.
    kept: list[dict[str, Any]] = []
    buckets: dict[tuple[str, str, int, str], list[tuple[frozenset[str], dict[str, Any]]]] = defaultdict(list)

    for rec in items:
        toks = rec["_skeleton"].split()
        tset = frozenset(toks)
        len_b = len(toks) // 4
        # Anchor on non-placeholder prefix so shifted timestamps still bucket together.
        anchor = " ".join(t for t in toks[:6] if not t.startswith("<"))[:32]
        bkey = (rec["source_system"], rec["origin"], len_b, anchor)
        matched = None
        # Bound per-bucket comparisons to keep runtime linear on high-cardinality HTTP demo logs.
        bucket = buckets[bkey]
        for other_set, other_rec in bucket[-64:]:
            union = len(tset | other_set)
            if union and (len(tset & other_set) / union) >= sim_th:
                matched = other_rec
                break
        if matched is None:
            rec["_cluster_size"] = 1
            bucket.append((tset, rec))
            kept.append(rec)
        else:
            matched["_cluster_size"] += 1
            matched["occurrences"] += rec["occurrences"]
    return kept


def try_drain_cluster(items: list[dict[str, Any]], sim_th: float = 0.55, depth: int = 4) -> list[dict[str, Any]]:
    """Collapse structurally similar templates per origin using Drain3 when available, else stdlib clustering."""
    try:
        from drain3 import TemplateMiner
        from drain3.template_miner_config import TemplateMinerConfig
    except Exception:
        return _drain_style_cluster_stdlib(items, sim_th=sim_th)

    cfg = TemplateMinerConfig()
    cfg.drain_sim_th = sim_th
    cfg.drain_depth = depth
    cfg.drain_max_children = 100
    miners: dict[tuple[str, str], TemplateMiner] = {}
    kept_by_cluster: dict[tuple[str, str, int], dict[str, Any]] = {}

    for rec in items:
        key = (rec["source_system"], rec["origin"])
        miner = miners.get(key)
        if miner is None:
            miner = TemplateMiner(config=cfg)
            miners[key] = miner
        res = miner.add_log_message(rec["_skeleton"])
        cid = int(res["cluster_id"])
        ckey = (key[0], key[1], cid)
        prev = kept_by_cluster.get(ckey)
        if prev is None:
            rec["_cluster_size"] = 1
            rec["_drain_template"] = res.get("template_mined", rec["_skeleton"])
            kept_by_cluster[ckey] = rec
        else:
            prev["_cluster_size"] += 1
            prev["occurrences"] += rec["occurrences"]
            # Prefer signal-bearing or longer representative within the cluster
            if (rec["_has_signal"], rec["word_count"]) > (prev["_has_signal"], prev["word_count"]):
                rec["_cluster_size"] = prev["_cluster_size"]
                rec["occurrences"] = prev["occurrences"]
                rec["_drain_template"] = res.get("template_mined", rec["_skeleton"])
                kept_by_cluster[ckey] = rec
    return list(kept_by_cluster.values())


def mine_slice(
    input_path: Path,
    out_path: Path,
    out_card: Path | None = None,
    *,
    target_max: int = 4500,
    per_origin_cap: int = 900,
    drain_sim_th: float = 0.55,
    exclude_test_only: bool = True,
) -> dict[str, Any]:
    pp = LogPreprocessor()
    by_skel: dict[tuple[str, str, str], dict[str, Any]] = {}
    total_in = 0
    skipped_test = 0

    with input_path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            total_in += 1
            if exclude_test_only and is_test_only(r):
                skipped_test += 1
                continue
            origin = str(r.get("origin") or "unknown")
            src = str(r.get("source_system") or "unknown")
            masked = str(r.get("masked_template") or pp.mask_message(r.get("raw_message", "")))
            if not masked:
                continue
            if origin == "k8s-event" and _EMPTY_K8S_RE.match(masked.strip()):
                continue
            skel = structural_skeleton(masked, origin)
            has_sig = bool(_SIGNAL_RE.search(r.get("raw_message", "")))
            skey = (src, origin, skel)
            prev = by_skel.get(skey)
            if prev is None:
                rec = dict(r)
                rec["_skeleton"] = skel
                rec["_has_signal"] = has_sig
                by_skel[skey] = rec
            else:
                prev["occurrences"] = int(prev.get("occurrences", 1)) + int(r.get("occurrences", 1))
                if (has_sig, r.get("word_count", 0)) > (prev["_has_signal"], prev.get("word_count", 0)):
                    occ = prev["occurrences"]
                    rec = dict(r)
                    rec["occurrences"] = occ
                    rec["_skeleton"] = skel
                    rec["_has_signal"] = has_sig
                    by_skel[skey] = rec

    skel_items = list(by_skel.values())
    print(f"After structural skeleton collapse: {total_in:,} -> {len(skel_items):,}", flush=True)

    # Sort so high-signal & longer items seed Drain3 clusters cleanly
    skel_items.sort(key=lambda r: (0 if r["_has_signal"] else 1, -int(r.get("occurrences", 1)), -int(r.get("word_count", 0))))
    clustered = try_drain_cluster(skel_items, sim_th=drain_sim_th, depth=4)
    print(f"After Drain3 clustering (sim_th={drain_sim_th}): {len(skel_items):,} -> {len(clustered):,}", flush=True)

    # Balance across origins: keep all prometheus-alert & wazuh; cap large origins prioritizing signal/long/frequent
    by_orig: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in clustered:
        by_orig[str(rec.get("origin") or "unknown")].append(rec)

    selected: list[dict[str, Any]] = []
    for orig, items in sorted(by_orig.items()):
        items.sort(key=lambda r: (
            0 if r["_has_signal"] else 1,
            0 if int(r.get("word_count", 0)) >= 40 else 1,
            -int(r.get("occurrences", 1)),
            r["template_hash"],
        ))
        cap = len(items) if orig in ("prometheus-alert", "wazuh") else per_origin_cap
        selected.extend(items[:cap])

    # Final global cap if still over target_max (preserving small origins completely)
    if len(selected) > target_max:
        must_keep = [r for r in selected if r.get("origin") in ("prometheus-alert", "wazuh") or r["_has_signal"] and int(r.get("word_count", 0)) >= 60]
        rest = [r for r in selected if r not in must_keep]
        rest.sort(key=lambda r: (0 if r["_has_signal"] else 1, -int(r.get("occurrences", 1)), r["template_hash"]))
        selected = must_keep + rest[: max(0, target_max - len(must_keep))]

    # Strip internal keys & format cleanly for panel-labeler / adapt_texts
    out_rows: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    for r in selected:
        raw = str(r.get("raw_message") or "").strip()
        masked = str(r.get("masked_template") or pp.mask_message(raw))
        th = str(r.get("template_hash") or template_hash(masked))
        if not raw or th in seen_hashes:
            continue
        seen_hashes.add(th)
        out_rows.append({
            "id": th,
            "template_hash": th,
            "raw_message": raw,
            "masked_template": masked,
            "source_system": str(r.get("source_system") or ""),
            "license": str(r.get("license") or ""),
            "event_type": str(r.get("event_type") or "log"),
            "origin": str(r.get("origin") or ""),
            "service": str(r.get("service") or ""),
            "occurrences": int(r.get("occurrences", 1)),
            "cluster_size": int(r.get("_cluster_size", 1)),
            "has_signal_keyword": bool(r.get("_has_signal", False)),
            "word_count": int(r.get("word_count", len(raw.split()))),
        })

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for row in out_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    wcs = sorted(r["word_count"] for r in out_rows)
    card = {
        "input_path": str(input_path),
        "input_rows": total_in,
        "skipped_test_only": skipped_test,
        "after_skeleton": len(skel_items),
        "after_drain3": len(clustered),
        "selected_rows": len(out_rows),
        "signal_rows": sum(1 for r in out_rows if r["has_signal_keyword"]),
        "long_rows_40w_plus": sum(1 for r in out_rows if r["word_count"] >= 40),
        "long_rows_100w_plus": sum(1 for r in out_rows if r["word_count"] >= 100),
        "by_origin": dict(Counter(r["origin"] for r in out_rows).most_common()),
        "by_event_type": dict(Counter(r["event_type"] for r in out_rows).most_common()),
        "by_source": dict(Counter(r["source_system"] for r in out_rows).most_common()),
        "word_count": {
            "min": wcs[0] if wcs else 0,
            "p50": wcs[len(wcs) // 2] if wcs else 0,
            "p90": wcs[int(len(wcs) * 0.9)] if wcs else 0,
            "p99": wcs[int(len(wcs) * 0.99)] if wcs else 0,
            "max": wcs[-1] if wcs else 0,
        },
        "settings": {
            "target_max": target_max,
            "per_origin_cap": per_origin_cap,
            "drain_sim_th": drain_sim_th,
        },
    }
    if out_card is not None:
        out_card.parent.mkdir(parents=True, exist_ok=True)
        out_card.write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")
    return card


def main() -> None:
    p = argparse.ArgumentParser(description="Mine a clean diverse real log/event/alert slice.")
    p.add_argument("--input", default="data/labels/incidents/real_log_templates.jsonl")
    p.add_argument("--out", default="data/labels/incidents/log_slice_diverse.jsonl")
    p.add_argument("--out-card", default="data/labels/incidents/log_slice_card.json")
    p.add_argument("--target-max", type=int, default=4500)
    p.add_argument("--per-origin-cap", type=int, default=900)
    p.add_argument("--drain-sim-th", type=float, default=0.55)
    args = p.parse_args()

    card = mine_slice(
        safe_path(args.input),
        safe_path(args.out),
        safe_path(args.out_card),
        target_max=args.target_max,
        per_origin_cap=args.per_origin_cap,
        drain_sim_th=args.drain_sim_th,
    )
    print(json.dumps(card, indent=2))


if __name__ == "__main__":
    main()
