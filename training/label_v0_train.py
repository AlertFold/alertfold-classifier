#!/usr/bin/env python3
"""Label filtered 0.0.1 train candidates into 22 kinds + soft_probs via local qwen4-35b-a3b."""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from paths import safe_path
from run_labeling import (
    PROMPTS_DIR,
    DecisionLabel,
    append_cache,
    build_system_prompt,
    call_chat_label,
    load_cache,
    parse_kinds_guide,
    prompt_sha256,
    render_decision_user,
)
from taxonomy import KIND_LABELS, KIND_TO_NATURE, NATURE_LABELS


def _soft_nature_argmax(soft_probs: dict[str, float] | None) -> str | None:
    if not soft_probs:
        return None
    nat_sums: dict[str, float] = {n: 0.0 for n in NATURE_LABELS}
    for k, v in soft_probs.items():
        if k in KIND_TO_NATURE:
            nat_sums[KIND_TO_NATURE[k]] += max(0.0, float(v))
    if sum(nat_sums.values()) <= 0.0:
        return None
    return max(nat_sums.items(), key=lambda kv: kv[1])[0]


def _clean_soft_probs(soft_probs: dict[str, float] | None) -> dict[str, float] | None:
    if not soft_probs:
        return None
    pos = {k: max(0.0, float(v)) for k, v in soft_probs.items() if k in KIND_TO_NATURE and float(v) > 0.0}
    total = sum(pos.values())
    if total <= 0.0:
        return None
    return {k: round(v / total, 6) for k, v in pos.items()}


def main() -> int:
    p = argparse.ArgumentParser(description="Label v0_train_candidates.jsonl via local qwen4-35b-a3b.")
    p.add_argument("--input", type=Path, default=Path("data/labels/v0_train_candidates.jsonl"))
    p.add_argument("--cache", type=Path, default=Path("data/labels/v0_train_qwen4_cache.jsonl"))
    p.add_argument("--out", type=Path, default=Path("data/labels/v0_train_qwen4_labeled.jsonl"))
    p.add_argument("--url", default="http://127.0.0.1:18311")
    p.add_argument("--model", default="qwen4-35b-a3b")
    p.add_argument("--parallel", type=int, default=16)
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()
    args.input = safe_path(args.input)
    args.cache = safe_path(args.cache)
    args.out = safe_path(args.out)

    rows = [json.loads(l) for l in args.input.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit > 0:
        rows = rows[: args.limit]

    guide, _, _ = parse_kinds_guide()
    sys_prompt = build_system_prompt(guide)
    decision_schema = json.loads((PROMPTS_DIR / "decision_label_v1.json").read_text(encoding="utf-8"))
    pv = prompt_sha256(sys_prompt, decision_schema, args.model)

    cache = load_cache(args.cache)
    cache_lock = threading.Lock()
    pending = [r for r in rows if (str(r["template_hash"]), pv, args.model) not in cache]
    print(f"Total={len(rows)}, cached={len(rows) - len(pending)}, pending={len(pending)}, pv={pv}, parallel={args.parallel}", flush=True)

    t0 = time.time()
    ok = 0
    err = 0

    def _work(r: dict[str, Any]) -> tuple[str, bool, str | None]:
        th = str(r["template_hash"])
        masked = str(r["masked_template"])
        try:
            parsed, raw, soft_probs = call_chat_label(
                args.url,
                args.model,
                sys_prompt,
                render_decision_user(masked, [masked]),
                decision_schema,
                "decision_label_v1",
                DecisionLabel,
                headers={},
                extra_body={"chat_template_kwargs": {"enable_thinking": False}, "max_tokens": 512},
                request_logprobs=True,
            )
            rec = {
                "template_hash": th,
                "prompt_version": pv,
                "model_id": args.model,
                "soft_probs": soft_probs,
                "parsed": parsed.model_dump(),
                "raw_json": None,  # keep cache compact
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
            with cache_lock:
                cache[(th, pv, args.model)] = rec
                append_cache(args.cache, rec)
            return th, True, None
        except Exception as exc:  # noqa: BLE001
            return th, False, f"{type(exc).__name__}: {exc}"

    if pending:
        with ThreadPoolExecutor(max_workers=args.parallel) as ex:
            futs = [ex.submit(_work, r) for r in pending]
            for i, fut in enumerate(as_completed(futs), 1):
                th, success, msg = fut.result()
                if success:
                    ok += 1
                else:
                    err += 1
                    print(f"  ERR {th}: {msg}", flush=True)
                if i % 100 == 0 or i == len(pending):
                    dt = max(time.time() - t0, 1e-6)
                    rate = i / dt
                    eta = (len(pending) - i) / max(rate, 1e-6)
                    print(f"  progress {i}/{len(pending)} (ok={ok}, err={err}, {rate:.2f}/s, eta={eta:.0f}s)", flush=True)

    # Filter to rows where qwen4's derived nature agrees with 0.0.1's ground-truth nature.
    accepted: list[dict[str, Any]] = []
    disagreed: list[tuple[str, str, str, str]] = []
    missing = 0
    soft_mismatch = 0
    gh_kinds: Counter[str] = Counter()
    gh_rejected: list[tuple[str, str, str]] = []
    src_total: Counter[str] = Counter()
    src_kept: Counter[str] = Counter()
    kind_kept: Counter[str] = Counter()

    for r in rows:
        th = str(r["template_hash"])
        src = str(r.get("source_system") or "unknown")
        v0_nat = str(r.get("v0_nature") or "")
        src_total[src] += 1
        rec = cache.get((th, pv, args.model))
        if not rec:
            missing += 1
            continue
        parsed = DecisionLabel.model_validate(rec["parsed"])
        pred_kind = parsed.kind
        pred_nat = KIND_TO_NATURE[pred_kind]
        soft_clean = _clean_soft_probs(rec.get("soft_probs"))
        soft_nat = _soft_nature_argmax(soft_clean)
        if src == "github-advisories":
            gh_kinds[pred_kind] += 1
        if pred_nat != v0_nat:
            disagreed.append((src, v0_nat, pred_nat, pred_kind))
            if src == "github-advisories" and len(gh_rejected) < 10:
                gh_rejected.append((pred_kind, pred_nat, str(r.get("raw_message", ""))[:80]))
            continue
        if soft_nat is not None and soft_nat != v0_nat:
            soft_mismatch += 1
            continue

        # Keep valid secondary nature if present in 0.0.1 or qwen4 (preferring qwen4 non-redundant).
        also = parsed.also if parsed.also and parsed.also != pred_nat and parsed.also != "none" else r.get("v0_also")
        if also == pred_nat or also == "none":
            also = None
        out_row: dict[str, Any] = {
            "template_hash": th,
            "raw_message": r["raw_message"],
            "masked_template": r["masked_template"],
            "kind": pred_kind,
            "nature": pred_nat,
            "also": also,
            "source_system": src,
            "label_source": "v0_qwen4_agreed",
            "split_pin": "train",
        }
        if soft_clean:
            out_row["soft_probs"] = soft_clean
        accepted.append(out_row)
        src_kept[src] += 1
        kind_kept[pred_kind] += 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(args.out.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for row in accepted:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(args.out)

    labeled_n = len(rows) - missing
    agree_rate = (100.0 * len(accepted) / labeled_n) if labeled_n else 0.0
    print("\n=== qwen4 Labeling Summary ===", flush=True)
    print(f"Total candidates : {len(rows)}", flush=True)
    print(f"Labeled          : {labeled_n} (missing={missing}, api_err={err})", flush=True)
    print(f"Accepted (agreed): {len(accepted)} ({agree_rate:.1f}%)", flush=True)
    print(f"Disagreed (nat)  : {len(disagreed)} | soft_nat_mismatch={soft_mismatch}", flush=True)
    print("\nAccepted by source (kept / total):", flush=True)
    for src, tot in src_total.most_common():
        k = src_kept[src]
        print(f"  {src:<20} {k:>4} / {tot:<4} ({100.0*k/max(tot,1):5.1f}%)", flush=True)
    print("\ngithub-advisories qwen4 predicted kinds (ALL):", dict(gh_kinds.most_common()), flush=True)
    if gh_rejected:
        print("github-advisories sample rejects:", flush=True)
        for pk, pn, txt in gh_rejected[:5]:
            print(f"  pred={pk} ({pn}) | {txt}", flush=True)
    print("\nAccepted by kind:", dict(kind_kept.most_common()), flush=True)
    print(f"Wrote {args.out}", flush=True)
    return 0 if missing == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
