#!/usr/bin/env python3
"""Stage 2 uncertainty miner: rank ambiguous/rare/disagreeing templates using an exported ONNX bundle.

Outputs JSONL directly compatible with `panel-labeler run` and `panel-labeler estimate`.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer

from log_preprocessor import LogPreprocessor, template_hash
from paths import safe_path

RARE_8_KINDS = frozenset({
    "success",
    "other",
    "available",
    "installed",
    "action-needed",
    "redundancy",
    "no-data",
    "deadline",
})
_TOK_RE = re.compile(r"[a-z0-9]+")


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=-1, keepdims=True)


def _entropy(probs: np.ndarray) -> float:
    clipped = np.clip(probs, 1e-12, 1.0)
    return float(-np.sum(probs * np.log(clipped)))


def _token_set(text: str) -> frozenset[str]:
    return frozenset(_TOK_RE.findall(text.lower()))


def load_human_reviewed_hashes(cache_path: Path | None) -> set[str]:
    """Read panel_labeler JSONL cache and return hashes reviewed by `human` or `human:*`."""
    if not cache_path or not cache_path.exists():
        return set()
    active: dict[str, bool] = {}
    with cache_path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                ann = str(rec.get("annotator_name") or rec.get("annotator") or "")
                if not (ann == "human" or ann.startswith("human:")):
                    continue
                ih = str(rec.get("item_hash") or rec.get("template_hash") or "").strip()
                if not ih:
                    continue
                active[ih] = not bool(rec.get("tombstone", False))
            except (json.JSONDecodeError, TypeError):
                continue
    return {ih for ih, present in active.items() if present}


def _extract_text(row: dict[str, Any]) -> str:
    # Always prefer masked_template so zero unmasked text leaves the host for cloud APIs.
    return str(
        row.get("masked_template")
        or row.get("text")
        or row.get("raw_message")
        or f"{row.get('title', '')}\n{row.get('summary', '')}".strip()
    )


def score_candidates(
    rows: list[dict[str, Any]],
    probs_matrix: np.ndarray,
    kind_labels: list[str],
    pp: LogPreprocessor,
    *,
    excluded_hashes: set[str] | None = None,
) -> list[dict[str, Any]]:
    excluded = excluded_hashes or set()
    scored: list[dict[str, Any]] = []

    for row, probs in zip(rows, probs_matrix):
        text = _extract_text(row)
        if not text:
            continue
        masked = str(row.get("masked_template") or pp.mask_message(text))
        th = str(row.get("template_hash") or row.get("item_hash") or template_hash(masked))
        if th in excluded:
            continue

        order = np.argsort(probs)[::-1]
        i1, i2 = int(order[0]), int(order[1]) if len(order) > 1 else int(order[0])
        p1, p2 = float(probs[i1]), float(probs[i2])
        top1, top2 = kind_labels[i1], kind_labels[i2]
        margin = p1 - p2
        ent = _entropy(probs)
        current_label = row.get("kind") or row.get("label")
        disagrees = bool(current_label and str(current_label) != top1)
        touches_rare = (top1 in RARE_8_KINDS) or (top2 in RARE_8_KINDS)

        reasons: list[str] = []
        if disagrees:
            reasons.append("disagrees_with_label")
        if touches_rare:
            reasons.append("touches_rare_8")
        if margin < 0.25:
            reasons.append("low_margin")
        if ent > 1.2:
            reasons.append("high_entropy")

        scored.append(
            {
                "template_hash": th,
                "item_hash": th,
                "text": masked,
                "source": str(row.get("source_system") or row.get("source") or "unknown"),
                "source_system": str(row.get("source_system") or row.get("source") or "unknown"),
                "label": current_label,
                "v1_pred": top1,
                "v1_top2": top2,
                "p_top1": round(p1, 5),
                "p_top2": round(p2, 5),
                "margin": round(margin, 5),
                "entropy": round(ent, 5),
                "disagrees_with_label": disagrees,
                "touches_rare_8": touches_rare,
                "reason_tags": reasons or ["uncertain"],
            }
        )
    return scored


def parse_reserve_kinds(spec: str | None) -> dict[str, int]:
    """Parse 'action-needed:70,attack:50,redundancy:40' into a dict of quotas."""
    out: dict[str, int] = {}
    if not spec:
        return out
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" not in part:
            raise ValueError(f"Invalid --reserve-kind entry {part!r} (expected kind:count)")
        k, n_str = part.split(":", 1)
        k = k.strip()
        n = int(n_str.strip())
        if k and n > 0:
            out[k] = n
    return out


def select_hard_examples(
    scored: list[dict[str, Any]],
    *,
    top_k: int = 2500,
    rare_quota: int = 0,
    reserve_kinds: dict[str, int] | None = None,
    dedup_similar: float = 0.0,
) -> list[dict[str, Any]]:
    """Deterministic ranking: smallest margin first (ties broken by highest entropy, hash)."""
    ranked = sorted(scored, key=lambda r: (r["margin"], -r["entropy"], r["template_hash"]))
    selected: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    seen_toks: list[frozenset[str]] = []

    def _accept(item: dict[str, Any]) -> bool:
        if item["template_hash"] in seen_hashes:
            return False
        if dedup_similar > 0.0:
            toks = _token_set(item["text"])
            for prev in seen_toks:
                union = len(toks | prev)
                if union > 0 and (len(toks & prev) / union) >= dedup_similar:
                    return False
            seen_toks.append(toks)
        seen_hashes.add(item["template_hash"])
        selected.append(item)
        return True

    # 1. Reserve explicit true-label quotas first (e.g., starved classes v1 rarely predicts).
    if reserve_kinds:
        for want_kind, want_n in reserve_kinds.items():
            picked_for_kind = 0
            for item in ranked:
                if len(selected) >= top_k or picked_for_kind >= want_n:
                    break
                if str(item.get("label") or "") == want_kind and _accept(item):
                    picked_for_kind += 1

    # 2. Reserve rare-8 quota next (most ambiguous rare-predicting items).
    if rare_quota > 0:
        rare_picked = sum(1 for item in selected if item["touches_rare_8"])
        for item in ranked:
            if rare_picked >= rare_quota or len(selected) >= top_k:
                break
            if item["touches_rare_8"] and _accept(item):
                rare_picked += 1

    # 3. Fill remaining budget strictly by global uncertainty rank.
    for item in ranked:
        if len(selected) >= top_k:
            break
        _accept(item)

    # Final output stays sorted deterministically by uncertainty.
    selected.sort(key=lambda r: (r["margin"], -r["entropy"], r["template_hash"]))
    return selected


def run_onnx_probs(
    bundle_dir: Path,
    model_name: str,
    rows: list[dict[str, Any]],
    *,
    threads: int = 1,
    batch_size: int = 64,
    allow_dummy_tokenizer: bool = False,
) -> tuple[np.ndarray, list[str], LogPreprocessor]:
    manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    kind_labels = list(manifest["kind_labels"])
    pp_cfg = manifest.get("preprocess", {})
    pp = LogPreprocessor(
        max_length=int(pp_cfg.get("max_length", 256)),
        head_tokens=int(pp_cfg.get("head_tokens", 180)),
        tail_tokens=int(pp_cfg.get("tail_tokens", 74)),
    )

    tok_path = bundle_dir / "tokenizer.json"
    if tok_path.exists():
        tokenizer: Any = AutoTokenizer.from_pretrained(str(bundle_dir))
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        use_dummy = False
    elif allow_dummy_tokenizer:
        tokenizer = None
        pad_id = 0
        use_dummy = True
    else:
        raise FileNotFoundError(f"Missing tokenizer.json in {bundle_dir}")

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.enable_mem_pattern = False
    opts.log_severity_level = 3
    sess = ort.InferenceSession(str(bundle_dir / model_name), opts, providers=["CPUExecutionProvider"])

    all_probs: list[np.ndarray] = []
    for start in range(0, len(rows), batch_size):
        chunk = rows[start : start + batch_size]
        encoded: list[list[int]] = []
        for r in chunk:
            masked = pp.mask_message(_extract_text(r))
            if use_dummy:
                encoded.append([(hash(w) % 250) + 1 for w in masked.split()][: pp.max_length] or [1])
            else:
                encoded.append(pp.smart_tokenize(masked, tokenizer)["input_ids"])
        max_len = max(len(x) for x in encoded)
        ids = np.full((len(chunk), max_len), pad_id, dtype=np.int64)
        mask = np.zeros((len(chunk), max_len), dtype=np.int64)
        for i, seq in enumerate(encoded):
            ids[i, : len(seq)] = seq
            mask[i, : len(seq)] = 1
        kind_logits = sess.run(["kind_logits"], {"input_ids": ids, "attention_mask": mask})[0]
        all_probs.append(_softmax(kind_logits))

    return np.concatenate(all_probs, axis=0), kind_labels, pp


def summarize_mined(selected: list[dict[str, Any]]) -> dict[str, Any]:
    reasons = Counter(tag for r in selected for tag in r["reason_tags"])
    preds = Counter(r["v1_pred"] for r in selected)
    sources = Counter(r["source"] for r in selected)
    rare_hits = {k: sum(1 for r in selected if r["v1_pred"] == k or r["v1_top2"] == k) for k in sorted(RARE_8_KINDS)}
    return {
        "selected": len(selected),
        "reason_counts": dict(reasons.most_common()),
        "top_pred_kinds": dict(preds.most_common(12)),
        "rare_8_coverage": rare_hits,
        "unique_sources": len(sources),
        "top_sources": dict(sources.most_common(8)),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Mine Stage 2 uncertain/rare/disagreeing examples from an ONNX bundle.")
    p.add_argument("--bundle", required=True)
    p.add_argument("--model", default="model-gather-i8.onnx")
    p.add_argument("--input", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--exclude-cache", default=None, help="panel_labeler JSONL cache; skips human-reviewed items.")
    p.add_argument("--top-k", type=int, default=2500)
    p.add_argument("--rare-quota", type=int, default=0, help="Reserve up to N slots for touches_rare_8 rows.")
    p.add_argument("--reserve-kind", default="", help="Optional true-label quotas, e.g. 'action-needed:70,attack:50,redundancy:40'.")
    p.add_argument("--dedup-similar", type=float, default=0.0, help="Optional Jaccard threshold (e.g. 0.85) to drop near-dups.")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--allow-dummy-tokenizer", action="store_true")
    p.add_argument("--out-summary", default=None)
    args = p.parse_args()

    rows = [json.loads(ln) for ln in safe_path(args.input).open(encoding="utf-8") if ln.strip()]
    excluded = load_human_reviewed_hashes(safe_path(args.exclude_cache) if args.exclude_cache else None)
    probs, kind_labels, pp = run_onnx_probs(
        safe_path(args.bundle),
        Path(args.model).name,
        rows,
        threads=args.threads,
        batch_size=args.batch_size,
        allow_dummy_tokenizer=args.allow_dummy_tokenizer,
    )
    scored = score_candidates(rows, probs, kind_labels, pp, excluded_hashes=excluded)
    selected = select_hard_examples(
        scored,
        top_k=args.top_k,
        rare_quota=args.rare_quota,
        reserve_kinds=parse_reserve_kinds(args.reserve_kind),
        dedup_similar=args.dedup_similar,
    )

    out_path = safe_path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in selected:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(out_path)

    summary = summarize_mined(selected)
    summary["excluded_human_count"] = len(excluded)
    print(json.dumps(summary, indent=2))
    if args.out_summary:
        safe_path(args.out_summary).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
