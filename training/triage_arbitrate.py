#!/usr/bin/env python3
"""Interactive, resumable CLI triage helper for to_arbitrate_ranked.jsonl."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_CAL_DIR = Path(
    "/Users/leon/.gemini/antigravity-cli/brain/"
    "d9461a64-1abb-4810-91d3-f31071ca22a0/scratch/unmatched_v3"
)
DEFAULT_REPO_TRAINING = Path(
    "/Users/leon/code/alertfold-classifier-log-encoder/training"
)


def load_taxonomy(taxonomy_dir: Path) -> tuple[dict[str, str], frozenset[str]]:
    resolved = taxonomy_dir.resolve()
    if not (resolved / "taxonomy.py").is_file():
        raise FileNotFoundError(
            f"taxonomy.py not found in {resolved}. Pass --taxonomy-dir."
        )
    if str(resolved) not in sys.path:
        sys.path.insert(0, str(resolved))
    import taxonomy  # type: ignore[import-not-found]

    kind_to_nature: dict[str, str] = dict(taxonomy.KIND_TO_NATURE)
    nature_set = frozenset(getattr(taxonomy, "NATURE_SET", kind_to_nature.values()))
    return kind_to_nature, nature_set


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            s = line.strip()
            if not s:
                continue
            try:
                rows.append(json.loads(s))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed JSON in {path}:{lineno}: {exc}") from exc
    return rows


def append_jsonl_fsync(path: Path, obj: dict[str, Any]) -> tuple[int, bool]:
    """Append one JSONL row; return (byte_size_before, file_existed_before)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    existed = path.exists()
    line = json.dumps(obj, ensure_ascii=False) + "\n"
    with path.open("a", encoding="utf-8") as f:
        prev_size = os.fstat(f.fileno()).st_size
        f.write(line)
        f.flush()
        os.fsync(f.fileno())
    return prev_size, existed


def truncate_undo(path: Path, prev_size: int, existed: bool) -> None:
    if not path.exists():
        return
    if not existed and prev_size == 0:
        path.unlink()
        return
    with path.open("r+b") as f:
        f.truncate(prev_size)
        f.flush()
        os.fsync(f.fileno())


def row_hash(r: dict[str, Any]) -> str | None:
    val = r.get("template_hash") or r.get("item_hash") or r.get("hash")
    return str(val) if val else None


def row_text(r: dict[str, Any]) -> str:
    for key in (
        "raw_message",
        "masked_template",
        "text",
        "template",
        "masked_text",
        "message",
        "raw",
    ):
        val = r.get(key)
        if isinstance(val, str) and val.strip():
            return val.rstrip("\n")
    return "<no text field found>"


def row_tier(r: dict[str, Any]) -> int | None:
    raw = r.get("_tier", r.get("tier"))
    if isinstance(raw, bool) or raw is None:
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


def extract_candidates(
    r: dict[str, Any], kind_to_nature: dict[str, str]
) -> list[str]:
    found: list[str] = []
    if isinstance(r.get("_cands"), list):
        found.extend(
            x for x in r["_cands"] if isinstance(x, str) and x in kind_to_nature
        )
    if not found:
        for key in (
            "nemotron_kind",
            "qwen_kind",
            "qwen4_kind",
            "pred_a",
            "pred_b",
            "candidates",
            "proposed_kinds",
        ):
            val = r.get(key)
            if isinstance(val, str) and val in kind_to_nature:
                found.append(val)
            elif isinstance(val, list):
                found.extend(
                    x for x in val if isinstance(x, str) and x in kind_to_nature
                )
        votes = r.get("votes") or r.get("models") or r.get("preds")
        if isinstance(votes, dict):
            for v in votes.values():
                k = v.get("kind") or v.get("label") if isinstance(v, dict) else v
                if isinstance(k, str) and k in kind_to_nature:
                    found.append(k)
    return list(dict.fromkeys(found))


def load_live_counts(
    cal_dir: Path,
    existing_arb: list[dict[str, Any]],
    kind_to_nature: dict[str, str],
) -> tuple[Counter[str], Counter[str], bool]:
    """Return (row_counts, unique_template_counts, loaded)."""
    row_counts: Counter[str] = Counter()
    tpl_counts: Counter[str] = Counter()
    loaded = False

    matched_path = cal_dir / "matched_counts.json"
    if matched_path.is_file():
        data = json.loads(matched_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            if isinstance(data.get("matched_by_kind"), dict):
                src = data["matched_by_kind"]
            elif isinstance(data.get("counts"), dict):
                src = data["counts"]
            else:
                src = data
            for k, v in src.items():
                if k in kind_to_nature and isinstance(v, (int, float)):
                    row_counts[k] += int(v)
                    tpl_counts[k] += int(v)
            loaded = True

    for name in ("consensus_v3.jsonl", "auto_resolved_qwen4.jsonl"):
        p = cal_dir / name
        if p.is_file():
            for row in read_jsonl(p):
                k = row.get("kind") or row.get("label") or row.get("final_kind")
                if isinstance(k, str) and k in kind_to_nature:
                    row_counts[k] += int(row.get("row_count", 1))
                    tpl_counts[k] += 1
            loaded = True

    for row in existing_arb:
        k = row.get("kind")
        if isinstance(k, str) and k in kind_to_nature:
            row_counts[k] += int(row.get("row_count", 1))
            tpl_counts[k] += 1

    return row_counts, tpl_counts, loaded


def normalize_also(
    raw_also: str | None,
    primary_nature: str,
    kind_to_nature: dict[str, str],
    nature_set: frozenset[str],
) -> str | None:
    if raw_also is None or not raw_also.strip():
        return None
    val = raw_also.strip().lower()
    if val not in nature_set:
        if val in kind_to_nature:
            raise ValueError(
                f"'{raw_also}' is a kind, not a nature. "
                f"Its canonical nature is '{kind_to_nature[val]}'."
            )
        raise ValueError(
            f"Unknown nature '{raw_also}'. "
            f"Valid natures: {', '.join(sorted(nature_set))}"
        )
    if val == "none" or val == primary_nature:
        return None
    return val


def parse_kind_choice(
    raw: str,
    candidates: list[str],
    kind_to_nature: dict[str, str],
) -> tuple[str, str | None]:
    """Parse '<idx|kind>[+<also>]' into (canonical_kind, raw_also_or_none)."""
    parts = raw.split("+", 1)
    head = parts[0].strip()
    inline_also = parts[1].strip() if len(parts) == 2 else None

    if head.isdigit():
        idx = int(head)
        if 1 <= idx <= len(candidates):
            return candidates[idx - 1], inline_also
        raise ValueError(f"Candidate index {idx} out of range (1..{len(candidates)}).")

    if head in kind_to_nature:
        return head, inline_also

    lower_map = {k.lower(): k for k in kind_to_nature}
    if head.lower() in lower_map:
        return lower_map[head.lower()], inline_also

    raise ValueError(f"Unknown kind '{head}'. Type 'l' to list all valid kinds.")


def print_kinds_by_nature(
    kind_to_nature: dict[str, str],
    counts: Counter[str],
    counts_loaded: bool,
    floor: int,
) -> None:
    grouped: dict[str, list[str]] = defaultdict(list)
    for k, nat in kind_to_nature.items():
        grouped[nat].append(k)
    print("\nValid kinds grouped by canonical nature:")
    for nat in sorted(grouped):
        entries = []
        for k in sorted(grouped[nat]):
            if counts_loaded:
                gap = max(0, floor - counts[k])
                tag = f"gap={gap}" if gap > 0 else "ok"
                entries.append(f"{k}({counts[k]},{tag})")
            else:
                entries.append(k)
        print(f"  [{nat}] " + ", ".join(entries))
    print()


def format_model_context(row: dict[str, Any]) -> list[str]:
    lines: list[str] = []
    for key in (
        "nemotron_kind",
        "nemotron_conf",
        "qwen_kind",
        "qwen4_kind",
        "qwen_conf",
        "qwen_top_lp",
        "qwen_also",
        "qwen_rationale",
        "arb_reason",
        "pred_a",
        "pred_b",
        "reason",
    ):
        if row.get(key) not in (None, ""):
            lines.append(f"  {key}: {row[key]}")
    votes = row.get("votes") or row.get("models")
    if isinstance(votes, dict) and votes:
        summary = []
        for m, v in votes.items():
            if isinstance(v, dict):
                k = v.get("kind") or v.get("label") or "?"
                conf = v.get("confidence") or v.get("prob")
                summary.append(f"{m}={k}" + (f"({conf})" if conf is not None else ""))
            else:
                summary.append(f"{m}={v}")
        lines.append("  votes: " + " | ".join(summary))
    return lines


def parse_tiers(spec: str) -> set[int] | None:
    if spec.strip().lower() == "all":
        return None
    tiers: set[int] = set()
    for part in spec.split(","):
        p = part.strip()
        if not p.isdigit():
            raise ValueError(f"Invalid --tiers entry '{p}'. Use e.g. '1', '1,2', or 'all'.")
        tiers.add(int(p))
    return tiers


def parse_args() -> argparse.Namespace:
    default_tax = (
        Path(__file__).resolve().parent
        if (Path(__file__).resolve().parent / "taxonomy.py").is_file()
        else DEFAULT_REPO_TRAINING
    )
    p = argparse.ArgumentParser(
        description="Step interactively through Tier 1 rows in to_arbitrate_ranked.jsonl."
    )
    p.add_argument(
        "--cal-dir",
        type=Path,
        default=DEFAULT_CAL_DIR,
        help="Scratch dir holding matched_counts.json, consensus_v3.jsonl, etc.",
    )
    p.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Input ranked JSONL (default: <cal-dir>/to_arbitrate_ranked.jsonl).",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output arbitrated JSONL (default: <cal-dir>/arbitrated_self.jsonl).",
    )
    p.add_argument(
        "--skip-log",
        type=Path,
        default=None,
        help="Sidecar JSONL for skipped hashes (default: <output_stem>.skipped.jsonl).",
    )
    p.add_argument(
        "--taxonomy-dir",
        type=Path,
        default=default_tax,
        help="Directory containing training/taxonomy.py.",
    )
    p.add_argument(
        "--tiers",
        default="1",
        help="Comma-separated tier numbers to review, or 'all' (default: 1).",
    )
    p.add_argument(
        "--floor",
        type=int,
        default=500,
        help="Per-kind count floor shown for live rare-8 deficit tracking (default: 500).",
    )
    p.add_argument(
        "--reviewer",
        default=os.environ.get("USER", "human"),
        help="Reviewer tag stored in output entries.",
    )
    p.add_argument(
        "--label-source",
        default="human_arbitration",
        help="Value written to label_source (default: human_arbitration).",
    )
    p.add_argument(
        "--no-prompt-also",
        action="store_true",
        help="Skip secondary nature prompt unless passed inline as '<choice>+<nature>'.",
    )
    p.add_argument(
        "--retry-skipped",
        action="store_true",
        help="Include hashes previously recorded in --skip-log.",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Run interactive prompts without writing to disk.",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    input_path = args.input or (args.cal_dir / "to_arbitrate_ranked.jsonl")
    output_path = args.output or (args.cal_dir / "arbitrated_self.jsonl")
    skip_path = args.skip_log or output_path.with_name(f"{output_path.stem}.skipped.jsonl")

    tier_filter = parse_tiers(args.tiers)
    kind_to_nature, nature_set = load_taxonomy(args.taxonomy_dir)

    if not input_path.is_file():
        print(f"ERROR: Input file not found: {input_path}", file=sys.stderr)
        return 1

    all_rows = read_jsonl(input_path)
    existing_arb = read_jsonl(output_path)
    existing_skips = [] if args.retry_skipped else read_jsonl(skip_path)

    done_hashes = {h for r in existing_arb if (h := row_hash(r))}
    skipped_hashes = {h for r in existing_skips if (h := row_hash(r))}
    row_counts, tpl_counts, counts_loaded = load_live_counts(args.cal_dir, existing_arb, kind_to_nature)

    queue: list[dict[str, Any]] = []
    missing_hash = 0
    missing_tier = 0
    for r in all_rows:
        h = row_hash(r)
        if not h:
            missing_hash += 1
            continue
        t = row_tier(r)
        if tier_filter is not None:
            if t is None:
                missing_tier += 1
                continue
            if t not in tier_filter:
                continue
        if h in done_hashes or h in skipped_hashes:
            continue
        queue.append(r)

    print(
        f"Loaded {len(queue)} pending row(s) (tiers={args.tiers}) "
        f"| already arbitrated={len(done_hashes)} | skipped={len(skipped_hashes)}"
        + (" | DRY RUN" if args.dry_run else "")
    )
    if missing_hash:
        print(f"WARN: ignored {missing_hash} row(s) with no template_hash.")
    if missing_tier:
        print(
            f"WARN: ignored {missing_tier} row(s) with no _tier/tier "
            "(pass --tiers all if input is unranked)."
        )
    if not queue:
        print("Nothing left to triage for the selected tier(s).")
        return 0

    print(
        "Commands: 1..N=candidate | <kind> | <1..N|kind>+<also_nature> | "
        "l=list kinds | s=skip | u=undo | q=quit"
    )

    # (action, hash, kind_or_none, row_weight, path, prev_size, existed)
    session_writes: list[tuple[str, str, str | None, int, Path, int, bool]] = []
    session_arb = 0
    session_skip = 0
    idx = 0

    try:
        while idx < len(queue):
            row = queue[idx]
            h = row_hash(row)
            assert h is not None
            cands = extract_candidates(row, kind_to_nature)
            t = row_tier(row)
            src = row.get("source_system") or row.get("source") or row.get("service") or "-"

            print("\n" + "=" * 78)
            print(
                f"[{idx + 1}/{len(queue)}] hash={h} | tier={t if t is not None else '?'} "
                f"| source={src} | saved_this_session={session_arb}"
            )
            print("-" * 78)
            print(row_text(row))
            ctx_lines = format_model_context(row)
            if ctx_lines:
                print("-" * 78)
                for line in ctx_lines:
                    print(line)
            print("-" * 78)
            if cands:
                for ci, ck in enumerate(cands, 1):
                    nat = kind_to_nature[ck]
                    if counts_loaded:
                        gap_tpl = max(0, args.floor - tpl_counts[ck])
                        stat = (
                            f"tpl={tpl_counts[ck]}/rows={row_counts[ck]}, gap_tpl={gap_tpl}"
                            if gap_tpl > 0
                            else f"tpl={tpl_counts[ck]}/rows={row_counts[ck]}, ok"
                        )
                        print(f"  {ci}. {ck:<28} [{nat}] ({stat})")
                    else:
                        print(f"  {ci}. {ck:<28} [{nat}]")
            else:
                print("  (no parsed candidates; type a kind or 'l' to list)")

            while True:
                raw = input("kind (or l/s/u/q)> ").strip()
                if not raw:
                    continue
                low = raw.lower()

                if low == "q":
                    raise KeyboardInterrupt
                if low == "l":
                    print_kinds_by_nature(kind_to_nature, tpl_counts, counts_loaded, args.floor)
                    continue
                if low == "u":
                    if not session_writes:
                        print("  Nothing to undo in this session.")
                        continue
                    action, uh, ukind, urc, upath, prev_sz, existed = session_writes.pop()
                    if not args.dry_run:
                        truncate_undo(upath, prev_sz, existed)
                    if action == "arb":
                        done_hashes.discard(uh)
                        if ukind:
                            tpl_counts[ukind] = max(0, tpl_counts[ukind] - 1)
                            row_counts[ukind] = max(0, row_counts[ukind] - urc)
                        session_arb -= 1
                    else:
                        skipped_hashes.discard(uh)
                        session_skip -= 1
                    idx = max(0, idx - 1)
                    print(f"  Undid last {action} entry ({uh}). Returning to it.")
                    break

                if low == "s":
                    skip_entry = {
                        "template_hash": h,
                        "tier": t,
                        "reason": "skipped_in_triage",
                        "reviewer": args.reviewer,
                        "skipped_at": datetime.now(timezone.utc).isoformat(),
                    }
                    prev_sz, existed = (0, False)
                    if not args.dry_run:
                        prev_sz, existed = append_jsonl_fsync(skip_path, skip_entry)
                    skipped_hashes.add(h)
                    session_writes.append(("skip", h, None, 0, skip_path, prev_sz, existed))
                    session_skip += 1
                    idx += 1
                    print(f"  Skipped {h}" + (" (dry-run)" if args.dry_run else f" -> {skip_path.name}"))
                    break

                try:
                    chosen_kind, inline_also = parse_kind_choice(raw, cands, kind_to_nature)
                except ValueError as exc:
                    print(f"  INVALID: {exc}")
                    continue

                primary_nature = kind_to_nature[chosen_kind]
                also_val: str | None = None
                canceled_back = False

                if inline_also is not None:
                    try:
                        also_val = normalize_also(
                            inline_also, primary_nature, kind_to_nature, nature_set
                        )
                    except ValueError as exc:
                        print(f"  INVALID also: {exc}")
                        continue
                elif not args.no_prompt_also:
                    while True:
                        raw_also = input(
                            f"also nature for {chosen_kind} [{primary_nature}] "
                            "(Enter=none, ?=list, b=back)> "
                        ).strip()
                        if raw_also.lower() == "b":
                            canceled_back = True
                            break
                        if raw_also == "?":
                            print("  Valid natures: " + ", ".join(sorted(nature_set)))
                            continue
                        try:
                            also_val = normalize_also(
                                raw_also, primary_nature, kind_to_nature, nature_set
                            )
                            break
                        except ValueError as exc:
                            print(f"  INVALID also: {exc}")

                if canceled_back:
                    continue

                rc = int(row.get("row_count", 1))
                entry: dict[str, Any] = {
                    "template_hash": h,
                    "kind": chosen_kind,
                    "nature": primary_nature,
                    "also": also_val,
                    "label_source": args.label_source,
                    "reviewer": args.reviewer,
                    "arbitrated_at": datetime.now(timezone.utc).isoformat(),
                    "tier": t,
                    "row_count": rc,
                    "prior_candidates": cands,
                }
                if isinstance(row.get("source_system"), str):
                    entry["source_system"] = row["source_system"]
                elif isinstance(row.get("source"), str):
                    entry["source_system"] = row["source"]
                # Keep unmasked raw_message display-only; persist masked_template (or pre-masked text), never raw_message.
                masked_val = row.get("masked_template")
                if not (isinstance(masked_val, str) and masked_val.strip()):
                    alt_text = row.get("text")
                    masked_val = alt_text if (isinstance(alt_text, str) and alt_text.strip()) else None
                if masked_val is not None:
                    clean_masked = masked_val.rstrip("\n")
                    entry["masked_template"] = clean_masked
                    entry["text"] = clean_masked

                prev_sz, existed = (0, False)
                if not args.dry_run:
                    prev_sz, existed = append_jsonl_fsync(output_path, entry)
                done_hashes.add(h)
                tpl_counts[chosen_kind] += 1
                row_counts[chosen_kind] += rc
                session_writes.append(("arb", h, chosen_kind, rc, output_path, prev_sz, existed))
                session_arb += 1
                idx += 1

                also_msg = f", also={also_val}" if also_val else ""
                tail = (
                    f" | tpl={tpl_counts[chosen_kind]}/rows={row_counts[chosen_kind]}, "
                    f"gap_tpl={max(0, args.floor - tpl_counts[chosen_kind])}"
                    if counts_loaded
                    else ""
                )
                print(
                    f"  Saved: {chosen_kind} [{primary_nature}{also_msg}]{tail}"
                    + (" (dry-run)" if args.dry_run else "")
                )
                break

    except (KeyboardInterrupt, EOFError):
        print("\nStopped cleanly. Resume anytime by re-running the same command.")

    print(
        f"\nSession summary: arbitrated={session_arb} | skipped={session_skip} "
        f"| remaining_in_queue={len(queue) - idx}"
    )
    if not args.dry_run:
        print(f"Output: {output_path} | Skips: {skip_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
