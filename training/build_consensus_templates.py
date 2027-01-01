"""Data-independent consensus builder: turn any templates JSONL + panel-labeler cache JSONL into labeled training templates.

Zero hardcoded model names or dataset paths. Works with any subset of annotators, custom weights,
soft-probability blending strategies, and optional human override caches. Outputs both a labeled
JSONL (ready for `split_dataset.py`) and a reproducible dataset card JSON with SHA-256 provenance.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from log_preprocessor import LogPreprocessor, template_hash
from only_to_test import is_test_only
from paths import safe_path
from taxonomy import KIND_LABELS, KIND_TO_NATURE, canonical_nature


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_weights(spec: str | None) -> dict[str, float]:
    out: dict[str, float] = {}
    if not spec:
        return out
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"Invalid --weights entry {part!r}; expected name=weight")
        k, v = part.split("=", 1)
        w = float(v.strip())
        if w <= 0:
            raise ValueError(f"Weight for {k!r} must be > 0, got {w}")
        out[k.strip()] = w
    return out


def _normalize_probs(raw: dict[str, Any], valid_labels: set[str]) -> dict[str, float]:
    clean: dict[str, float] = {}
    for k, v in raw.items():
        if k in valid_labels:
            try:
                fv = float(v)
            except (TypeError, ValueError):
                continue
            if fv > 0.0:
                clean[k] = fv
    total = sum(clean.values())
    if total <= 0.0:
        return {}
    return {k: v / total for k, v in clean.items()}


def load_cache_votes(
    cache_paths: list[Path],
    *,
    annotators: set[str] | None = None,
    prompt_tag: str | None = None,
) -> tuple[dict[str, dict[str, dict[str, Any]]], set[str]]:
    """Load latest valid vote per (item_hash, annotator_name) across one or more cache files."""
    votes: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    seen_annotators: set[str] = set()
    valid = set(KIND_LABELS)
    for path in cache_paths:
        with path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if prompt_tag and rec.get("prompt_tag") != prompt_tag:
                    continue
                ann = str(rec.get("annotator_name") or "").strip()
                if not ann or (annotators is not None and ann not in annotators):
                    continue
                h = str(rec.get("item_hash") or "").strip()
                res = rec.get("result") or {}
                label = str(res.get("label") or "").strip()
                if not h or label not in valid:
                    continue
                probs = _normalize_probs(res.get("probs") or {}, valid)
                sec = str(res.get("secondary") or "").strip() or None
                votes[h][ann] = {
                    "label": label,
                    "secondary": sec,
                    "confidence": res.get("confidence"),
                    "probs": probs,
                    "is_arbiter": bool(rec.get("is_arbiter")),
                }
                seen_annotators.add(ann)
    return votes, seen_annotators


def _aggregate_item(
    item_votes: dict[str, dict[str, Any]],
    weights: dict[str, float],
    *,
    min_votes: int,
    min_ratio: float,
    soft_prob_mode: str,
    blend_alpha: float,
    tie_break_priority: list[str],
) -> dict[str, Any] | None:
    if len(item_votes) < min_votes:
        return None

    vote_counts: Counter[str] = Counter()
    weighted_votes: dict[str, float] = defaultdict(float)
    total_weight = 0.0
    for ann, v in item_votes.items():
        w = weights.get(ann, 1.0)
        lbl = v["label"]
        vote_counts[lbl] += 1
        weighted_votes[lbl] += w
        total_weight += w

    ranked = sorted(
        weighted_votes.items(),
        key=lambda kv: (kv[1], vote_counts[kv[0]], kv[0]),
        reverse=True,
    )
    top_label, top_weight = ranked[0]
    ratio = top_weight / max(total_weight, 1e-9)
    is_tie = len(ranked) > 1 and abs(ranked[0][1] - ranked[1][1]) < 1e-9
    unanimous = len(vote_counts) == 1

    status = "consensus"
    if is_tie:
        status = "tie"
    elif ratio + 1e-9 < min_ratio:
        status = "split"

    # Optional deterministic tie-break priority when caller keeps splits/ties.
    winning_label = top_label
    if is_tie and tie_break_priority:
        tied = {k for k, wv in weighted_votes.items() if abs(wv - top_weight) < 1e-9}
        for ann in tie_break_priority:
            if ann in item_votes and item_votes[ann]["label"] in tied:
                winning_label = item_votes[ann]["label"]
                status = "tie_broken"
                break

    # Build soft probability distribution over the 22 kinds.
    vote_dist = {k: round(v / max(total_weight, 1e-9), 6) for k, v in weighted_votes.items()}
    dec_sum: dict[str, float] = defaultdict(float)
    dec_w = 0.0
    for ann, v in item_votes.items():
        probs = v.get("probs") or {}
        if probs:
            w = weights.get(ann, 1.0)
            for k, p in probs.items():
                dec_sum[k] += w * p
            dec_w += w
    dec_dist = {k: v / dec_w for k, v in dec_sum.items()} if dec_w > 0.0 else {}

    if soft_prob_mode == "avg_deciders":
        soft_probs = dec_dist or vote_dist
    elif soft_prob_mode == "vote_dist":
        soft_probs = vote_dist
    elif soft_prob_mode == "blend":
        if dec_dist:
            keys = set(vote_dist) | set(dec_dist)
            soft_probs = {
                k: blend_alpha * dec_dist.get(k, 0.0) + (1.0 - blend_alpha) * vote_dist.get(k, 0.0)
                for k in keys
            }
        else:
            soft_probs = vote_dist
    else:
        raise ValueError(f"Unknown soft_prob_mode: {soft_prob_mode!r}")

    sp_tot = sum(soft_probs.values())
    if sp_tot > 0.0:
        soft_probs = {k: round(v / sp_tot, 6) for k, v in sorted(soft_probs.items(), key=lambda kv: -kv[1]) if v / sp_tot >= 1e-5}

    # Pick secondary kind/nature only if most voters on winning label agree, else runner-up if close.
    sec_counter = Counter(
        v["secondary"]
        for v in item_votes.values()
        if v["label"] == winning_label and v.get("secondary")
    )
    secondary = None
    if sec_counter:
        sk, sn = sec_counter.most_common(1)[0]
        if 2 * sn > vote_counts[winning_label]:
            secondary = sk

    return {
        "kind": winning_label,
        "nature": canonical_nature(winning_label),
        "secondary": secondary,
        "status": status,
        "unanimous": unanimous,
        "n_votes": len(item_votes),
        "consensus_ratio": round(ratio, 4),
        "vote_counts": dict(vote_counts),
        "weighted_votes": {k: round(v, 4) for k, v in weighted_votes.items()},
        "soft_kind_probs": soft_probs,
        "has_decider_probs": bool(dec_dist),
        "label_source": (
            "panel_unanimous"
            if unanimous
            else "panel_consensus"
            if status == "consensus"
            else f"panel_{status}"
        ),
    }


def _pairwise_agreement(votes: dict[str, dict[str, dict[str, Any]]], names: list[str]) -> dict[str, dict[str, float]]:
    matrix: dict[str, dict[str, float]] = {}
    for a in names:
        matrix[a] = {}
        for b in names:
            if a == b:
                matrix[a][b] = 1.0
                continue
            shared = 0
            agree = 0
            for item_v in votes.values():
                if a in item_v and b in item_v:
                    shared += 1
                    if item_v[a]["label"] == item_v[b]["label"]:
                        agree += 1
            matrix[a][b] = round(agree / shared, 4) if shared else 0.0
    return matrix


def build_consensus(
    templates_path: Path,
    cache_paths: list[Path],
    out_path: Path,
    out_card_path: Path | None = None,
    *,
    annotators: set[str] | None = None,
    prompt_tag: str | None = None,
    weights: dict[str, float] | None = None,
    min_votes: int = 2,
    min_ratio: float = 0.60,
    soft_prob_mode: str = "blend",
    blend_alpha: float = 0.6,
    keep_splits: bool = False,
    tie_break_priority: list[str] | None = None,
    exclude_test_only: bool = True,
    human_override_cache: list[Path] | None = None,
) -> dict[str, Any]:
    pp = LogPreprocessor()
    votes, seen_anns = load_cache_votes(cache_paths, annotators=annotators, prompt_tag=prompt_tag)
    human_votes: dict[str, dict[str, dict[str, Any]]] = {}
    if human_override_cache:
        hv, _ = load_cache_votes(human_override_cache, prompt_tag=prompt_tag)
        human_votes = {
            h: {k: v for k, v in m.items() if k == "human" or k.startswith("human:")}
            for h, m in hv.items()
        }

    w_map = weights or {}
    tb_prio = tie_break_priority or []
    statuses: Counter[str] = Counter()
    kind_counts: Counter[str] = Counter()
    nature_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    vote_depth: Counter[int] = Counter()
    skipped_test = 0
    skipped_missing = 0
    skipped_split = 0
    written_rows: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()

    with templates_path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            raw = str(row.get("raw_message") or f"{row.get('title','')}\n{row.get('summary','')}".strip())
            masked = str(row.get("masked_template") or pp.mask_message(raw))
            h = str(row.get("template_hash") or row.get("item_hash") or template_hash(masked))
            if not masked or h in seen_hashes:
                continue
            seen_hashes.add(h)

            if exclude_test_only and is_test_only({"raw_message": raw, "template_hash": h, "source_system": row.get("source_system") or row.get("source", "")}):
                skipped_test += 1
                continue

            # Human override takes priority when present.
            hv = human_votes.get(h) or {}
            if hv:
                reviewer, hrec = next(reversed(list(hv.items())))
                label = hrec["label"]
                agg = {
                    "kind": label,
                    "nature": canonical_nature(label),
                    "secondary": hrec.get("secondary"),
                    "status": "human",
                    "unanimous": True,
                    "n_votes": 1,
                    "consensus_ratio": 1.0,
                    "vote_counts": {label: 1},
                    "weighted_votes": {label: 1.0},
                    "soft_kind_probs": {label: 1.0},
                    "has_decider_probs": False,
                    "label_source": f"human:{reviewer.removeprefix('human:')}",
                }
            else:
                iv = votes.get(h)
                if not iv:
                    skipped_missing += 1
                    continue
                agg = _aggregate_item(
                    iv,
                    w_map,
                    min_votes=min_votes,
                    min_ratio=min_ratio,
                    soft_prob_mode=soft_prob_mode,
                    blend_alpha=blend_alpha,
                    tie_break_priority=tb_prio,
                )
                if agg is None:
                    skipped_missing += 1
                    continue
                if agg["status"] in ("tie", "split") and not keep_splits:
                    skipped_split += 1
                    statuses[agg["status"]] += 1
                    continue

            statuses[agg["status"]] += 1
            kind_counts[agg["kind"]] += 1
            nature_counts[agg["nature"]] += 1
            vote_depth[agg["n_votes"]] += 1
            src = str(row.get("source_system") or row.get("source") or "unknown")
            source_counts[src] += 1

            out_row: dict[str, Any] = {
                "id": row.get("id") or h,
                "template_hash": h,
                "raw_message": raw,
                "masked_template": masked,
                "source_system": src,
                "license": row.get("license", ""),
                "kind": agg["kind"],
                "nature": agg["nature"],
                "label_source": agg["label_source"],
                "label_status": agg["status"],
                "n_votes": agg["n_votes"],
                "consensus_ratio": agg["consensus_ratio"],
                "vote_counts": agg["vote_counts"],
                "soft_kind_probs": agg["soft_kind_probs"],
                "has_decider_probs": agg["has_decider_probs"],
            }
            if agg["secondary"]:
                if agg["secondary"] in KIND_TO_NATURE:
                    out_row["secondary_kind"] = agg["secondary"]
                    out_row["secondary_nature"] = KIND_TO_NATURE[agg["secondary"]]
                else:
                    out_row["also"] = agg["secondary"]
            for pass_key in ("split_pin", "written", "format", "service", "incident_id"):
                if pass_key in row and row[pass_key] is not None:
                    out_row[pass_key] = row[pass_key]
            written_rows.append(out_row)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as dst:
        for r in written_rows:
            dst.write(json.dumps(r, ensure_ascii=False) + "\n")

    ann_list = sorted(seen_anns)
    card: dict[str, Any] = {
        "inputs": {
            "templates": str(templates_path),
            "templates_sha256": sha256_file(templates_path),
            "caches": [str(p) for p in cache_paths],
            "caches_sha256": {str(p): sha256_file(p) for p in cache_paths},
            "prompt_tag": prompt_tag,
        },
        "settings": {
            "annotators": ann_list,
            "weights": {a: w_map.get(a, 1.0) for a in ann_list},
            "min_votes": min_votes,
            "min_ratio": min_ratio,
            "soft_prob_mode": soft_prob_mode,
            "blend_alpha": blend_alpha,
            "keep_splits": keep_splits,
            "tie_break_priority": tb_prio,
            "exclude_test_only": exclude_test_only,
        },
        "output": {
            "path": str(out_path),
            "sha256": sha256_file(out_path),
            "rows": len(written_rows),
            "skipped_test_only": skipped_test,
            "skipped_missing_or_low_votes": skipped_missing,
            "skipped_splits": skipped_split,
        },
        "statuses": dict(statuses),
        "vote_depth": {str(k): v for k, v in sorted(vote_depth.items())},
        "nature_counts": dict(nature_counts.most_common()),
        "kind_counts": dict(kind_counts.most_common()),
        "top_sources": dict(source_counts.most_common(25)),
        "pairwise_agreement": _pairwise_agreement(votes, ann_list),
    }
    if out_card_path is not None:
        out_card_path.parent.mkdir(parents=True, exist_ok=True)
        out_card_path.write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")
    return card


def main() -> None:
    p = argparse.ArgumentParser(description="Build labeled templates JSONL from any templates + panel-labeler cache(s).")
    p.add_argument("--templates", required=True, help="Input templates JSONL (e.g. templates_taken.jsonl).")
    p.add_argument("--cache", required=True, action="append", help="panel-labeler cache JSONL (repeatable).")
    p.add_argument("--out", required=True, help="Output labeled templates JSONL.")
    p.add_argument("--out-card", default=None, help="Optional dataset card JSON output path.")
    p.add_argument("--annotators", default=None, help="Optional comma-separated annotator allow-list.")
    p.add_argument("--prompt-tag", default=None, help="Optional prompt_tag filter (e.g. kinds-v3).")
    p.add_argument("--weights", default=None, help="Optional weights: name=w,name2=w2.")
    p.add_argument("--min-votes", type=int, default=2, help="Minimum distinct annotator votes required.")
    p.add_argument("--min-ratio", type=float, default=0.60, help="Minimum winning weighted-vote ratio for consensus.")
    p.add_argument("--soft-prob-mode", choices=["avg_deciders", "vote_dist", "blend"], default="blend")
    p.add_argument("--blend-alpha", type=float, default=0.6, help="Weight on decider soft probs when --soft-prob-mode=blend.")
    p.add_argument("--keep-splits", action="store_true", help="Include unresolved ties/splits instead of dropping them.")
    p.add_argument("--tie-break-priority", default=None, help="Optional comma-separated annotator priority to break ties.")
    p.add_argument("--human-override-cache", action="append", default=None, help="Optional cache(s) containing human:* overrides.")
    p.add_argument("--include-test-only", action="store_true", help="Disable only_to_test exclusion (debug only).")
    args = p.parse_args()

    tpath = safe_path(args.templates)
    cpaths = [safe_path(c) for c in args.cache]
    opath = safe_path(args.out)
    ocpath = safe_path(args.out_card) if args.out_card else None
    hpaths = [safe_path(c) for c in args.human_override_cache] if args.human_override_cache else None
    ann_set = {a.strip() for a in args.annotators.split(",") if a.strip()} if args.annotators else None
    tb_prio = [a.strip() for a in args.tie_break_priority.split(",") if a.strip()] if args.tie_break_priority else []

    card = build_consensus(
        tpath,
        cpaths,
        opath,
        ocpath,
        annotators=ann_set,
        prompt_tag=args.prompt_tag,
        weights=parse_weights(args.weights),
        min_votes=args.min_votes,
        min_ratio=args.min_ratio,
        soft_prob_mode=args.soft_prob_mode,
        blend_alpha=args.blend_alpha,
        keep_splits=args.keep_splits,
        tie_break_priority=tb_prio,
        exclude_test_only=not args.include_test_only,
        human_override_cache=hpaths,
    )
    print(json.dumps({
        "rows": card["output"]["rows"],
        "statuses": card["statuses"],
        "skipped_splits": card["output"]["skipped_splits"],
        "skipped_missing": card["output"]["skipped_missing_or_low_votes"],
        "skipped_test_only": card["output"]["skipped_test_only"],
        "annotators": card["settings"]["annotators"],
    }, indent=2))


if __name__ == "__main__":
    main()
