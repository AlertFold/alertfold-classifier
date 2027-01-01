"""Build a balanced, reproducible, source-disjoint train/val/test split from any labeled templates JSONL.

Unlike row/component-level splits where `val_only_sources == 0`, this assigns entire
`source_system` groups to `val` and `test` (keeping `split_pin="train"`, `written`, and
`format` sources strictly in `train`) so model selection tracks true cross-source generalization.

Also enforces `only_to_test` exclusion and `split_dataset.assert_zero_leakage`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from log_preprocessor import LogPreprocessor, template_hash
from only_to_test import is_test_only
from paths import safe_path
from split_dataset import assert_zero_leakage, is_train_pinned_row
from taxonomy import KIND_LABELS, NATURE_LABELS


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _org_of(source_key: str) -> str:
    return source_key.split("/", 1)[0].strip().lower()


def _pick_balanced_sources(
    pool: list[tuple[str, int, Counter[str], Counter[str]]],
    target_rows: int,
    *,
    max_source_rows: int,
    max_per_org: int = 1,
    overshoot: int = 250,
    size_exp: float = 0.35,
) -> tuple[list[str], list[tuple[str, int, Counter[str], Counter[str]]]]:
    chosen: list[str] = []
    remaining = [x for x in pool]
    tot = 0
    kc: Counter[str] = Counter()
    nc: Counter[str] = Counter()
    org_c: Counter[str] = Counter()

    def _select_pass(org_limit: int) -> None:
        nonlocal tot
        while tot < target_rows and remaining:
            best = None
            best_score = -1e9
            for item in remaining:
                s, n, sk, sn = item
                if n > max_source_rows:
                    continue
                if tot + n > target_rows + overshoot:
                    continue
                if org_limit > 0 and org_c[_org_of(s)] >= org_limit:
                    continue
                # Reward covering rare kinds AND rare natures simultaneously.
                kind_gain = sum(sk[k] / (kc[k] + 8.0) for k in sk)
                nat_gain = sum(sn[nat] / (nc[nat] + 40.0) for nat in sn)
                score = (kind_gain + 1.5 * nat_gain) / (n ** size_exp)
                if score > best_score:
                    best_score = score
                    best = item
            if best is None:
                break
            remaining.remove(best)
            chosen.append(best[0])
            tot += best[1]
            kc.update(best[2])
            nc.update(best[3])
            org_c[_org_of(best[0])] += 1

    # First pass respects org diversity cap; fallback relaxes it only if target wasn't reached.
    _select_pass(max_per_org)
    if tot < int(target_rows * 0.90) and max_per_org > 0:
        _select_pass(max_per_org + 1)
    return chosen, remaining


def build_source_disjoint_split(
    templates_path: Path,
    out_dir: Path,
    *,
    val_ratio: float = 0.10,
    test_ratio: float = 0.05,
    max_eval_source_rows: int = 350,
    max_per_org: int = 1,
    seed: int = 42,
    exclude_test_only: bool = True,
) -> dict[str, Any]:
    pp = LogPreprocessor()
    rows: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    skipped_test_only = 0

    with templates_path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            raw = str(r.get("raw_message") or "")
            masked = str(r.get("masked_template") or pp.mask_message(raw))
            th = str(r.get("template_hash") or template_hash(masked))
            if not raw or not masked or th in seen_hashes:
                continue
            seen_hashes.add(th)
            r["template_hash"] = th
            if exclude_test_only and is_test_only(r):
                skipped_test_only += 1
                continue
            rows.append(r)

    by_src: dict[str, list[dict[str, Any]]] = defaultdict(list)
    pinned_srcs: set[str] = set()
    for r in rows:
        # Canonicalize case so "Foo/Bar" and "foo/bar" can never split across train/val/test.
        src_key = str(r.get("source_system") or r.get("source") or "unknown").strip().lower()
        by_src[src_key].append(r)
        if is_train_pinned_row(r) or r.get("written") or r.get("format"):
            pinned_srcs.add(src_key)

    eligible_srcs = sorted(s for s in by_src if s not in pinned_srcs)
    rng = random.Random(seed)
    rng.shuffle(eligible_srcs)

    pool = [
        (
            s,
            len(by_src[s]),
            Counter(str(r.get("kind") or "") for r in by_src[s] if r.get("kind")),
            Counter(str(r.get("nature") or "") for r in by_src[s] if r.get("nature")),
        )
        for s in eligible_srcs
    ]

    val_target = int(round(len(rows) * val_ratio))
    test_target = int(round(len(rows) * test_ratio))
    val_srcs, rem = _pick_balanced_sources(pool, val_target, max_source_rows=max_eval_source_rows, max_per_org=max_per_org)
    test_srcs, _rem2 = _pick_balanced_sources(rem, test_target, max_source_rows=max_eval_source_rows, max_per_org=max_per_org)

    val_set = set(val_srcs)
    test_set = set(test_srcs)
    splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for src_key, srows in by_src.items():
        if src_key in val_set:
            splits["val"].extend(srows)
        elif src_key in test_set:
            splits["test"].extend(srows)
        else:
            splits["train"].extend(srows)

    # Enforce zero hash/incident leakage AND zero case-insensitive source overlap.
    assert_zero_leakage(splits)
    tr_s = {str(r.get("source_system") or r.get("source") or "").strip().lower() for r in splits["train"]}
    va_s = {str(r.get("source_system") or r.get("source") or "").strip().lower() for r in splits["val"]}
    te_s = {str(r.get("source_system") or r.get("source") or "").strip().lower() for r in splits["test"]}
    assert not (tr_s & va_s), f"train/val source overlap: {sorted(tr_s & va_s)[:5]}"
    assert not (tr_s & te_s), f"train/test source overlap: {sorted(tr_s & te_s)[:5]}"
    assert not (va_s & te_s), f"val/test source overlap: {sorted(va_s & te_s)[:5]}"

    out_dir.mkdir(parents=True, exist_ok=True)
    for name in ("train", "val", "test"):
        out_p = out_dir / f"{name}_templates.jsonl"
        with out_p.open("w", encoding="utf-8") as f:
            for r in splits[name]:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    def _split_summary(name: str) -> dict[str, Any]:
        sr = splits[name]
        kc = Counter(str(r.get("kind") or "") for r in sr if r.get("kind"))
        nc = Counter(str(r.get("nature") or "") for r in sr if r.get("nature"))
        srcs = sorted({str(r.get("source_system") or r.get("source") or "").strip().lower() for r in sr})
        return {
            "rows": len(sr),
            "sources_count": len(srcs),
            "orgs_count": len({_org_of(s) for s in srcs}),
            "kinds_covered": len(kc),
            "natures_covered": len(nc),
            "missing_kinds": sorted(set(KIND_LABELS) - set(kc)),
            "missing_natures": sorted(set(NATURE_LABELS) - set(nc)),
            "nature_counts": dict(nc.most_common()),
            "kind_counts": dict(kc.most_common()),
            "sources": srcs if name != "train" else [],
            "sha256": _sha256(out_dir / f"{name}_templates.jsonl"),
        }

    card = {
        "input": str(templates_path),
        "input_sha256": _sha256(templates_path),
        "skipped_test_only": skipped_test_only,
        "settings": {
            "val_ratio": val_ratio,
            "test_ratio": test_ratio,
            "max_eval_source_rows": max_eval_source_rows,
            "max_per_org": max_per_org,
            "seed": seed,
            "source_disjoint": True,
        },
        "overlap_checks": {
            "train_val_sources": len(tr_s & va_s),
            "train_test_sources": len(tr_s & te_s),
            "val_test_sources": len(va_s & te_s),
            "hash_and_incident_leakage": 0,
        },
        "splits": {name: _split_summary(name) for name in ("train", "val", "test")},
    }
    (out_dir / "split_card.json").write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")
    return card


def main() -> None:
    p = argparse.ArgumentParser(description="Build a balanced source-disjoint train/val/test split.")
    p.add_argument("--templates", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--val-ratio", type=float, default=0.10)
    p.add_argument("--test-ratio", type=float, default=0.05)
    p.add_argument("--max-eval-source-rows", type=int, default=350)
    p.add_argument("--max-per-org", type=int, default=1, help="Max repos per GitHub org prefix inside each eval split (0 = unlimited).")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    card = build_source_disjoint_split(
        safe_path(args.templates),
        safe_path(args.out_dir),
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        max_eval_source_rows=args.max_eval_source_rows,
        max_per_org=args.max_per_org,
        seed=args.seed,
    )
    print(json.dumps({
        "overlap_checks": card["overlap_checks"],
        "skipped_test_only": card["skipped_test_only"],
        "splits": {
            k: {fk: v[fk] for fk in ("rows", "sources_count", "kinds_covered", "natures_covered", "missing_kinds", "nature_counts")}
            for k, v in card["splits"].items()
        },
    }, indent=2))


if __name__ == "__main__":
    main()
