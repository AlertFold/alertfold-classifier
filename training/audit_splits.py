#!/usr/bin/env python3
"""Pre-flight audit for AlertFold v1 splits before GB10 training.

Checks:
  1. Zero template_hash leakage across train/val/test (including cross-file
     leakage between templates, dedup_pairs, and issue_pairs).
  2. Zero incident_id leakage across train/val/test.
  3. Max pairs-per-template cap (default: 8) for dedup_pairs and issue_pairs.
  4. Rare-8 kind counts and full kind distribution across splits.
  5. dedup_pairs and issue_pairs score distributions (incl. 0.75 vs 0.15 hard slice).
  6. Nothing that is only to test (see only_to_test.py).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
from log_preprocessor import LogPreprocessor, template_hash  # noqa: E402
from only_to_test import leave_out  # noqa: E402
from paths import safe_path  # noqa: E402
from taxonomy import canonical_nature  # noqa: E402

_PP = LogPreprocessor()

SPLITS = ("train", "val", "test")
RARE_8_KINDS = (
    "success",
    "other",
    "available",
    "installed",
    "action-needed",
    "redundancy",
    "no-data",
    "deadline",
)

EXPECTED_SCORES: dict[str, tuple[float, ...]] = {
    "dedup_pairs": (0.0, 0.9, 1.0),
    "issue_pairs": (0.0, 0.15, 0.75),
}

SCORE_BUCKETS = (
    ("0.00-0.25 (neg/hard-neg)", 0.0, 0.25, True),
    ("0.25-0.50 (weak-neg)", 0.25, 0.50, False),
    ("0.50-0.70 (borderline)", 0.50, 0.70, False),
    ("0.70-0.85 (pos-cluster)", 0.70, 0.85, False),
    ("0.85-1.00 (strong-pos)", 0.85, 1.0001, False),
)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno}: invalid JSON: {exc}") from exc
    return rows


def _hash_text(text: str) -> str:
    """The identity that split_dataset.py gives to the same text."""
    return template_hash(_PP.mask_message(text))


def _endpoint_hash(value: Any) -> str | None:
    if isinstance(value, dict):
        if value.get("template_hash"):
            return str(value["template_hash"])
        value = value.get("raw_message")
    return _hash_text(value) if isinstance(value, str) and value.strip() else None


def extract_template_hash(row: dict[str, Any]) -> tuple[str | None, bool]:
    for key in ("template_hash", "item_hash", "hash", "id"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip(), False
    for key in ("raw_message", "masked_template", "text", "template", "alert_text"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            return _hash_text(val), True
    return None, False


def extract_pair_hashes(row: dict[str, Any]) -> tuple[list[str], bool]:
    for ka, kb in (
        ("template_hash_a", "template_hash_b"),
        ("hash_a", "hash_b"),
        ("a_hash", "b_hash"),
        ("left_hash", "right_hash"),
        ("anchor_hash", "other_hash"),
    ):
        va, vb = row.get(ka), row.get(kb)
        if isinstance(va, str) and va.strip() and isinstance(vb, str) and vb.strip():
            return [va.strip(), vb.strip()], False

    th_list = row.get("template_hashes")
    if isinstance(th_list, list) and len(th_list) == 2:
        vals = [str(v).strip() for v in th_list if str(v).strip()]
        if len(vals) == 2:
            return vals, False

    for ka, kb in (
        ("text_a", "text_b"),
        ("template_a", "template_b"),
        ("a", "b"),
        ("sentence1", "sentence2"),
        ("left", "right"),
    ):
        ha, hb = _endpoint_hash(row.get(ka)), _endpoint_hash(row.get(kb))
        if ha and hb:
            return [ha, hb], True

    return [], False


def extract_incident_ids(row: dict[str, Any]) -> list[str]:
    found: list[str] = []
    for key in (
        "incident_id",
        "incident_id_a",
        "incident_id_b",
        "cluster_id",
        "cluster_id_a",
        "cluster_id_b",
    ):
        val = row.get(key)
        if val is not None and str(val).strip():
            found.append(str(val).strip())
    return found


def extract_kind(row: dict[str, Any]) -> str | None:
    for key in ("kind", "label", "primary_kind"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def extract_score(row: dict[str, Any]) -> float | None:
    for key in ("score", "similarity", "target", "label"):
        val = row.get(key)
        if isinstance(val, bool):
            return 1.0 if val else 0.0
        if isinstance(val, (int, float)):
            return float(val)
    return None


def percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    idx = (len(sorted_vals) - 1) * pct
    lo = int(idx)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = idx - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def summarize_scores(scores: list[float]) -> dict[str, Any]:
    if not scores:
        return {"count": 0}
    s = sorted(scores)
    buckets: dict[str, int] = {}
    for label, lo, hi, incl_lo in SCORE_BUCKETS:
        if incl_lo:
            cnt = sum(1 for v in s if lo <= v <= hi)
        else:
            cnt = sum(1 for v in s if lo < v <= hi)
        buckets[label] = cnt

    hard_neg_015 = sum(1 for v in s if abs(v - 0.15) <= 0.05)
    pos_075 = sum(1 for v in s if abs(v - 0.75) <= 0.05)
    exact_counts = Counter(round(v, 3) for v in s)

    return {
        "count": len(s),
        "min": round(s[0], 4),
        "p25": round(percentile(s, 0.25), 4),
        "median": round(statistics.median(s), 4),
        "mean": round(statistics.fmean(s), 4),
        "p75": round(percentile(s, 0.75), 4),
        "max": round(s[-1], 4),
        "buckets": buckets,
        "hard_slice_015_count": hard_neg_015,
        "hard_slice_075_count": pos_075,
        "top_exact_values": dict(exact_counts.most_common(8)),
    }


def pairwise_overlap(sets_by_split: dict[str, set[str]]) -> dict[str, list[str]]:
    overlaps: dict[str, list[str]] = {}
    pairs = (("train", "val"), ("train", "test"), ("val", "test"))
    for a, b in pairs:
        inter = sorted(sets_by_split[a] & sets_by_split[b])
        if inter:
            overlaps[f"{a}&{b}"] = inter
    return overlaps


def audit_splits(
    splits_dir: Path,
    max_pairs_per_template: int,
    rare_min: int,
    strict_rare: bool,
) -> tuple[bool, dict[str, Any]]:
    failures: list[str] = []
    warnings: list[str] = []

    datasets: dict[str, dict[str, list[dict[str, Any]]]] = {
        "templates": {},
        "dedup_pairs": {},
        "issue_pairs": {},
    }

    # 1. Load all split files
    for split in SPLITS:
        for ds in ("templates", "dedup_pairs", "issue_pairs"):
            path = splits_dir / f"{split}_{ds}.jsonl"
            if not path.exists():
                failures.append(f"Missing required split file: {path}")
                datasets[ds][split] = []
                continue
            rows = load_jsonl(path)
            datasets[ds][split] = rows
            if not rows:
                failures.append(f"Empty split file: {path}")

    _, _, only_to_test = leave_out(datasets["templates"], {ds: datasets[ds] for ds in ("dedup_pairs", "issue_pairs")})
    for ds, count in sorted(only_to_test.items()):
        failures.append(f"{ds}: {count} rows are only to test (data/sources.toml, data/heldout.jsonl)")

    # 2. Collect template_hash and incident_id sets across all files per split
    all_tpl_hashes: dict[str, set[str]] = {s: set() for s in SPLITS}
    tpl_only_hashes: dict[str, set[str]] = {s: set() for s in SPLITS}
    all_incident_ids: dict[str, set[str]] = {s: set() for s in SPLITS}
    fallback_hash_rows = Counter()

    kind_counts: dict[str, Counter[str]] = {s: Counter() for s in SPLITS}
    pair_cap_counts: dict[str, dict[str, Counter[str]]] = {
        "dedup_pairs": {s: Counter() for s in SPLITS},
        "issue_pairs": {s: Counter() for s in SPLITS},
    }
    pair_cap_global: dict[str, Counter[str]] = {
        "dedup_pairs": Counter(),
        "issue_pairs": Counter(),
    }
    score_summaries: dict[str, dict[str, Any]] = {
        "dedup_pairs": {},
        "issue_pairs": {},
    }

    for split in SPLITS:
        for row in datasets["templates"][split]:
            th, used_fb = extract_template_hash(row)
            if used_fb:
                fallback_hash_rows[f"{split}_templates"] += 1
            if th:
                all_tpl_hashes[split].add(th)
                tpl_only_hashes[split].add(th)
            for inc in extract_incident_ids(row):
                all_incident_ids[split].add(inc)
            kind = extract_kind(row)
            if kind:
                kind_counts[split][kind] += 1
                try:
                    exp_nat = canonical_nature(kind)
                except ValueError:
                    failures.append(f"{split}_templates: unknown kind {kind!r}")
                else:
                    row_nat = row.get("nature")
                    if row_nat is not None and row_nat != exp_nat:
                        failures.append(
                            f"{split}_templates: nature mismatch for kind={kind!r}: got {row_nat!r}, expected {exp_nat!r}"
                        )
            else:
                warnings.append(f"{split}_templates contains row missing kind/label")

        for ds in ("dedup_pairs", "issue_pairs"):
            scores: list[float] = []
            missing_scores = 0
            for row in datasets[ds][split]:
                hashes, used_fb = extract_pair_hashes(row)
                if used_fb:
                    fallback_hash_rows[f"{split}_{ds}"] += 1
                for h in hashes:
                    all_tpl_hashes[split].add(h)
                    pair_cap_counts[ds][split][h] += 1
                    pair_cap_global[ds][h] += 1
                for inc in extract_incident_ids(row):
                    all_incident_ids[split].add(inc)
                sc = extract_score(row)
                if sc is None:
                    missing_scores += 1
                else:
                    scores.append(sc)
            if missing_scores:
                failures.append(f"{split}_{ds}: {missing_scores} rows missing numeric score")
            allowed_scores = EXPECTED_SCORES[ds]
            unexpected = [
                round(v, 4) for v in scores if not any(abs(v - a) <= 1e-6 for a in allowed_scores)
            ]
            if unexpected:
                sample = sorted(set(unexpected))[:5]
                failures.append(
                    f"{split}_{ds}: {len(unexpected)} unexpected score(s) outside {allowed_scores} (sample: {sample})"
                )
            score_summaries[ds][split] = summarize_scores(scores)

    if fallback_hash_rows:
        warnings.append(
            "Fell back to text SHA-256 (missing explicit template_hash) in: "
            + ", ".join(f"{k}={v}" for k, v in sorted(fallback_hash_rows.items()))
        )

    # 3. Leakage checks
    tpl_leak = pairwise_overlap(all_tpl_hashes)
    inc_leak = pairwise_overlap(all_incident_ids)
    for pair_key, leaked in tpl_leak.items():
        failures.append(
            f"template_hash leakage across {pair_key}: {len(leaked)} overlapping hashes "
            f"(sample: {leaked[:5]})"
        )
    for pair_key, leaked in inc_leak.items():
        failures.append(
            f"incident_id leakage across {pair_key}: {len(leaked)} overlapping IDs "
            f"(sample: {leaked[:5]})"
        )

    # 4. Pair cap checks (max N pairs per template per pair dataset)
    cap_report: dict[str, Any] = {}
    for ds in ("dedup_pairs", "issue_pairs"):
        offenders = [
            (h, cnt)
            for h, cnt in pair_cap_global[ds].most_common()
            if cnt > max_pairs_per_template
        ]
        max_seen = pair_cap_global[ds].most_common(1)[0][1] if pair_cap_global[ds] else 0
        cap_report[ds] = {
            "unique_templates": len(pair_cap_global[ds]),
            "max_pairs_seen": max_seen,
            "violations_count": len(offenders),
            "top_offenders": offenders[:10],
        }
        if offenders:
            failures.append(
                f"{ds}: {len(offenders)} templates exceed max {max_pairs_per_template} "
                f"pairs/template (worst: {offenders[0][0]}={offenders[0][1]})"
            )

    # 5. Rare-8 kind counts
    total_kinds: Counter[str] = sum(kind_counts.values(), Counter())
    rare_report: dict[str, dict[str, int | str]] = {}
    for k in RARE_8_KINDS:
        tr, va, te = kind_counts["train"][k], kind_counts["val"][k], kind_counts["test"][k]
        tot = tr + va + te
        status = "OK"
        if va == 0 or te == 0:
            status = "ZERO_IN_EVAL"
            failures.append(f"Rare kind '{k}' has 0 rows in val ({va}) or test ({te})")
        elif tot < rare_min:
            status = f"UNDER_{rare_min}"
            msg = f"Rare kind '{k}' total={tot} below target {rare_min} (train={tr}, val={va}, test={te})"
            if strict_rare:
                failures.append(msg)
            else:
                warnings.append(msg)
        rare_report[k] = {"train": tr, "val": va, "test": te, "total": tot, "status": status}

    # 6. Hard-slice check on issue_pairs eval splits (0.75 vs 0.15 ROC-AUC)
    for split in ("val", "test"):
        iss = score_summaries["issue_pairs"].get(split, {})
        if iss.get("count", 0) > 0:
            c015 = iss.get("hard_slice_015_count", 0)
            c075 = iss.get("hard_slice_075_count", 0)
            if c015 == 0 or c075 == 0:
                warnings.append(
                    f"{split}_issue_pairs hard-slice incomplete: "
                    f"~0.15 count={c015}, ~0.75 count={c075}"
                )

    report = {
        "splits_dir": str(splits_dir),
        "passed": len(failures) == 0,
        "row_counts": {
            ds: {s: len(datasets[ds][s]) for s in SPLITS}
            for ds in ("templates", "dedup_pairs", "issue_pairs")
        },
        "leakage": {
            "template_hash_overlaps": {k: len(v) for k, v in tpl_leak.items()},
            "incident_id_overlaps": {k: len(v) for k, v in inc_leak.items()},
            "incident_ids_seen": {s: len(all_incident_ids[s]) for s in SPLITS},
        },
        "pair_cap": {
            "limit": max_pairs_per_template,
            **cap_report,
        },
        "rare_8_kinds": rare_report,
        "all_kinds_total": dict(total_kinds.most_common()),
        "score_distributions": score_summaries,
        "warnings": warnings,
        "failures": failures,
    }
    return len(failures) == 0, report


def print_report(report: dict[str, Any]) -> None:
    print(f"=== Split Audit: {report['splits_dir']} ===\n")

    print("1. Row Counts")
    print(f"  {'Dataset':<14} {'Train':>8} {'Val':>8} {'Test':>8} {'Total':>9}")
    for ds, counts in report["row_counts"].items():
        tot = sum(counts.values())
        print(
            f"  {ds:<14} {counts['train']:>8,} {counts['val']:>8,} "
            f"{counts['test']:>8,} {tot:>9,}"
        )

    print("\n2. Leakage Check")
    tpl_ov = report["leakage"]["template_hash_overlaps"]
    inc_ov = report["leakage"]["incident_id_overlaps"]
    inc_seen = report["leakage"]["incident_ids_seen"]
    print(f"  template_hash overlaps : {'NONE (PASS)' if not tpl_ov else tpl_ov}")
    print(f"  incident_id overlaps   : {'NONE (PASS)' if not inc_ov else inc_ov}")
    print(f"  incident_ids tracked   : {inc_seen}")

    print(f"\n3. Pair Cap Check (max {report['pair_cap']['limit']} pairs/template)")
    for ds in ("dedup_pairs", "issue_pairs"):
        c = report["pair_cap"][ds]
        status = "PASS" if c["violations_count"] == 0 else f"FAIL ({c['violations_count']} over cap)"
        print(
            f"  {ds:<14} unique_tpl={c['unique_templates']:,}  "
            f"max_seen={c['max_pairs_seen']}  status={status}"
        )
        if c["top_offenders"]:
            sample = ", ".join(f"{h}:{n}" for h, n in c["top_offenders"][:5])
            print(f"    top offenders: {sample}")

    print("\n4. Rare-8 Kind Counts")
    print(f"  {'Kind':<16} {'Train':>7} {'Val':>6} {'Test':>6} {'Total':>7}  Status")
    for k, row in report["rare_8_kinds"].items():
        print(
            f"  {k:<16} {row['train']:>7,} {row['val']:>6,} {row['test']:>6,} "
            f"{row['total']:>7,}  {row['status']}"
        )

    print(f"\n  All Kinds Observed ({len(report['all_kinds_total'])} total):")
    for k, cnt in report["all_kinds_total"].items():
        marker = " *" if k in RARE_8_KINDS else ""
        print(f"    {k:<18} {cnt:>7,}{marker}")

    print("\n5. Score Distributions")
    for ds in ("dedup_pairs", "issue_pairs"):
        print(f"  [{ds}]")
        for split in SPLITS:
            s = report["score_distributions"][ds].get(split, {})
            if not s or s.get("count", 0) == 0:
                print(f"    {split:<5}: (empty)")
                continue
            print(
                f"    {split:<5}: n={s['count']:,}  min={s['min']}  p25={s['p25']}  "
                f"med={s['median']}  mean={s['mean']}  p75={s['p75']}  max={s['max']}  "
                f"| ~0.15={s['hard_slice_015_count']:,}, ~0.75={s['hard_slice_075_count']:,}"
            )
            b_str = "  ".join(f"{k.split()[0]}={v:,}" for k, v in s["buckets"].items())
            print(f"           buckets: {b_str}")

    if report["warnings"]:
        print("\nWarnings:")
        for w in report["warnings"]:
            print(f"  [WARN] {w}")

    if report["failures"]:
        print("\nFailures:")
        for f in report["failures"]:
            print(f"  [FAIL] {f}")

    verdict = "PASS — ready to sync to spark for GB10 training" if report["passed"] else "FAIL — fix issues before GB10 training"
    print(f"\nVERDICT: {verdict}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit AlertFold v1 splits before GB10 training.")
    parser.add_argument("--splits-dir", type=Path, default=Path("data/splits/v1"))
    parser.add_argument("--max-pairs-per-template", type=int, default=8)
    parser.add_argument("--rare-min", type=int, default=500)
    parser.add_argument(
        "--strict-rare",
        action="store_true",
        help="Fail (exit 1) if any rare-8 kind has fewer than --rare-min total templates.",
    )
    parser.add_argument("--out-json", type=Path, default=None, help="Optional JSON report path.")
    args = parser.parse_args()

    passed, report = audit_splits(
        splits_dir=safe_path(args.splits_dir),
        max_pairs_per_template=args.max_pairs_per_template,
        rare_min=args.rare_min,
        strict_rare=args.strict_rare,
    )
    print_report(report)

    if args.out_json:
        out_json = safe_path(args.out_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nWrote JSON audit report to {out_json}")

    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
