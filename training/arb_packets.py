#!/usr/bin/env python3
"""Export compact split packets for CLI arbitration (claude -p / codex exec) and import verified results."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

TRAINING_DIR = Path(__file__).resolve().parent
REPO_ROOT = TRAINING_DIR.parent
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

import taxonomy  # noqa: E402
from log_preprocessor import LogPreprocessor  # noqa: E402

DEFAULT_WEIGHTS: dict[str, float] = {
    "kimi-k3.2-flash": 1.6,
    "claude-haiku": 1.3,
    "gpt-5.6-luna": 1.3,
    "glm-5.3-flash": 1.0,
    "pplx-decider-v1.3": 0.85,
    "hy4.1-flash": 0.8,
    "qwen4-35b-a3b": 0.7,
    "deepseek-flash": 0.5,
}
DEFAULT_EXCLUDE_ANNOTATORS = frozenset({"gemini-helium"})
DEFAULT_ARBITER_PROMPT_TAG = "kinds-v3:arbiter"

KIND_TO_NATURE: dict[str, str] = dict(taxonomy.KIND_TO_NATURE)
VALID_KINDS: frozenset[str] = frozenset(KIND_TO_NATURE.keys())
VALID_NATURES: frozenset[str] = frozenset(
    getattr(taxonomy, "NATURE_SET", KIND_TO_NATURE.values())
)


def parse_weights(raw: str | None) -> dict[str, float]:
    if not raw:
        return dict(DEFAULT_WEIGHTS)
    weights: dict[str, float] = {}
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"Invalid weight spec '{part}'; expected name=value")
        k, v = part.split("=", 1)
        weights[k.strip()] = float(v.strip())
    return weights


def load_jsonl_tolerant(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                rows.append(obj)
    return rows


def item_hash(row: dict[str, Any]) -> str:
    return str(row.get("template_hash") or row.get("item_hash") or row.get("hash") or "").strip()


def masked_text(row: dict[str, Any]) -> str:
    """Strictly read masked_template first; mask `text`, which may be raw; never fall back to raw_message."""
    val = row.get("masked_template")
    if isinstance(val, str) and val.strip():
        return " ".join(val.split())
    val = row.get("text")
    if isinstance(val, str) and val.strip():
        return " ".join(LogPreprocessor.mask_message(val).split())
    raise ValueError(f"Item {item_hash(row)} missing masked_template/text (refusing raw_message)")


def load_cache_entries(path: Path) -> list[dict[str, Any]]:
    """Replay a panel cache like JsonlCache: the last record of a key wins and a tombstone removes it."""
    entries: dict[tuple[str, str, str], dict[str, Any]] = {}
    for rec in load_jsonl_tolerant(path):
        ann, ih = rec.get("annotator_name"), rec.get("item_hash")
        if not ann or not ih:
            continue
        key = (str(ih), str(ann), str(rec.get("prompt_tag") or ""))
        entries.pop(key, None)
        if not rec.get("tombstone") and (rec.get("result") or {}).get("label"):
            entries[key] = rec
    return list(entries.values())


def load_panel_votes(
    cache_paths: list[Path],
    exclude_annotators: frozenset[str],
    source_prompt_tag: str | None = None,
    arbiter_prompt_tag: str = DEFAULT_ARBITER_PROMPT_TAG,
) -> tuple[dict[str, dict[str, str]], dict[str, str]]:
    """Return (votes_by_item[hash][annotator]=label, arbiter_votes[hash]=label) of one prompt tag.

    Without `source_prompt_tag` the caches must hold votes of a single tag: votes given to different
    prompts never belonged to the same panel.
    """
    records: list[dict[str, Any]] = []
    for path in cache_paths:
        if not path.is_file():
            raise FileNotFoundError(f"Cache file not found: {path}")
        records.extend(load_cache_entries(path))

    def tag_of(rec: dict[str, Any]) -> str:
        return str(rec.get("prompt_tag") or "")

    votes = [
        r for r in records if not r.get("is_arbiter") and str(r["annotator_name"]) not in exclude_annotators
    ]
    if source_prompt_tag is None:
        tags = sorted({tag_of(r) for r in votes})
        if len(tags) > 1:
            raise SystemExit(f"Caches hold votes of several prompt tags {tags}; choose one with --source-prompt-tag")
        source_prompt_tag = tags[0] if tags else ""

    by_item: dict[str, dict[str, str]] = defaultdict(dict)
    for rec in votes:
        if tag_of(rec) == source_prompt_tag:
            by_item[str(rec["item_hash"])][str(rec["annotator_name"])] = str(rec["result"]["label"])

    # Human reviews are stored as arbiter decisions under the tag of the panel itself.
    arbiter_tags = {source_prompt_tag, f"{source_prompt_tag}:arbiter", arbiter_prompt_tag}
    arbiter_votes = {
        str(r["item_hash"]): str(r["result"]["label"])
        for r in records
        if r.get("is_arbiter") and tag_of(r) in arbiter_tags
    }
    return by_item, arbiter_votes


def weighted_decision(
    votes: dict[str, str],
    weights: dict[str, float],
    default_weight: float = 1.0,
) -> tuple[str, float, dict[str, float]]:
    totals: dict[str, float] = defaultdict(float)
    total_w = 0.0
    for ann, lbl in votes.items():
        w = float(weights.get(ann, default_weight))
        totals[lbl] += w
        total_w += w
    if total_w <= 0.0 or not totals:
        return "", 0.0, {}
    top_lbl, top_w = max(totals.items(), key=lambda kv: (kv[1], kv[0]))
    return top_lbl, top_w / total_w, dict(totals)


def normalize_also(raw_also: Any, primary_kind: str) -> str | None:
    if raw_also is None:
        return None
    val = str(raw_also).strip().lower()
    if not val or val in {"none", "null"}:
        return None
    primary_nature = KIND_TO_NATURE[primary_kind]
    if val in VALID_NATURES:
        return None if val == primary_nature else val
    if val in KIND_TO_NATURE:
        mapped = KIND_TO_NATURE[val]
        return None if mapped == primary_nature else mapped
    raise ValueError(f"Invalid secondary/also value '{raw_also}'; expected one of {sorted(VALID_NATURES)} or null")


def render_packet(
    *,
    kinds_md: str,
    items: list[dict[str, Any]],
    blind: bool,
    packet_idx: int,
    packet_total: int,
) -> str:
    valid_kinds_str = ", ".join(sorted(VALID_KINDS))
    valid_natures_str = ", ".join(sorted(VALID_NATURES - {"none"}))
    lines = [
        f"# Alertfold Kind Arbitration Packet {packet_idx}/{packet_total} ({len(items)} items)",
        "",
        "Classify each masked alert template into **one primary `label`** from the exact 22-kind taxonomy below.",
        "",
        "## Output Contract (Strict)",
        f"- Emit **ONLY** valid JSONL — exactly **{len(items)} lines**, one JSON object per item, no markdown prose.",
        '- Schema per line: `{"h":"<item_hash>","label":"<kind>","also":<nature_or_null>,"r":"<short <=10 word reason>"}`',
        f"- Allowed `label` (22 exact values): {valid_kinds_str}",
        f"- Allowed `also` (secondary **nature** only, or `null`; never repeat the primary kind's nature): {valid_natures_str}",
        "- Do NOT invent hashes, skip items, or force ambiguous logs into rare kinds.",
        "- Judge the alert text itself; if votes are shown they indicate where annotators disagreed, not ground truth.",
        "",
        "## Taxonomy Reference",
        kinds_md.strip(),
        "",
        f"## Items ({len(items)})",
    ]
    for idx, it in enumerate(items, start=1):
        base = f"{idx}. `{it['h']}` [{it['source']}] {it['text']}"
        if not blind:
            vote_str = ", ".join(f"{k}:{v}" for k, v in it["vote_counts"])
            base += f" | votes: {vote_str}"
        lines.append(base)
    lines.append("")
    return "\n".join(lines)


def build_instructions(out_dir: Path, packet_files: list[str], out_prefix: str) -> str:
    lines = [
        "# CLI Arbitration Commands",
        "",
        f"Generated {len(packet_files)} packet(s) in `{out_dir}`.",
        "Each packet is self-contained (inline taxonomy, masked templates only, zero `raw_message`).",
        "",
        "## Option A: Claude Code (`claude -p`)",
        "```bash",
        f'OUT="{out_dir}/responses_claude"',
        'mkdir -p "$OUT"',
        f'for f in "{out_dir}"/packet_*.md; do',
        '  base="$(basename "$f" .md)"',
        '  echo "=== Running claude on $base ==="',
        '  claude -p "Follow the instructions in stdin exactly and output ONLY the JSONL lines." < "$f" > "$OUT/${base}.jsonl"',
        "done",
        "```",
        "",
        "## Option B: Codex CLI (`codex exec`)",
        "```bash",
        f'OUT="{out_dir}/responses_codex"',
        'mkdir -p "$OUT"',
        f'for f in "{out_dir}"/packet_*.md; do',
        '  base="$(basename "$f" .md)"',
        '  echo "=== Running codex on $base ==="',
        '  codex exec --skip-git-repo-check -o "$OUT/${base}.jsonl" - < "$f"',
        "done",
        "```",
        "",
        "## Import & Validate Back to `panel_labeler` Cache Format",
        "```bash",
        f"python3 {TRAINING_DIR}/arb_packets.py import \\",
        f'  --manifest "{out_dir}/manifest.json" \\',
        '  --responses "$OUT"/packet_*.jsonl \\',
        f'  --annotator-name "{out_prefix}" \\',
        f'  --out-cache "{REPO_ROOT}/data/labels/v2_panel_cache_{out_prefix}.jsonl" \\',
        f'  --compare-cache "{REPO_ROOT}/data/labels/v2_panel_cache.jsonl"',
        "```",
        "",
    ]
    return "\n".join(lines)


def cmd_export(args: argparse.Namespace) -> int:
    weights = parse_weights(args.weights)
    exclude = frozenset(
        x.strip() for x in (args.exclude_annotators or "").split(",") if x.strip()
    )
    input_rows = load_jsonl_tolerant(Path(args.input))
    if not input_rows:
        raise SystemExit(f"No rows loaded from {args.input}")

    by_item, arbiter_votes = load_panel_votes(
        [Path(p) for p in args.cache], exclude, args.source_prompt_tag, args.prompt_tag
    )
    min_models = args.min_models
    if min_models <= 0:
        counts = Counter(len(v) for v in by_item.values())
        min_models = counts.most_common(1)[0][0] if counts else 1

    split_items: list[dict[str, Any]] = []
    skipped_incomplete = 0
    skipped_cached_arb = 0
    resolved = 0

    for row in input_rows:
        h = item_hash(row)
        if not h:
            continue
        votes = by_item.get(h, {})
        if len(votes) < min_models:
            skipped_incomplete += 1
            continue
        top_lbl, top_ratio, _ = weighted_decision(votes, weights)
        if top_ratio >= args.min_consensus_ratio:
            resolved += 1
            continue
        if args.skip_cached_arbiter and h in arbiter_votes:
            skipped_cached_arb += 1
            continue
        vote_counts = Counter(votes.values()).most_common()
        split_items.append(
            {
                "h": h,
                "source": str(row.get("source") or "unknown"),
                "text": masked_text(row),
                "top_label": top_lbl,
                "top_ratio": round(top_ratio, 4),
                "vote_counts": vote_counts,
                "has_cached_arbiter": h in arbiter_votes,
            }
        )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("packet_*.md"):
        old.unlink()

    kinds_md = Path(args.kinds_md).read_text(encoding="utf-8")
    batch_size = args.batch_size if args.batch_size > 0 else max(1, len(split_items))
    chunks = [split_items[i : i + batch_size] for i in range(0, len(split_items), batch_size)]

    packet_files: list[str] = []
    manifest_items: dict[str, dict[str, Any]] = {}
    for idx, chunk in enumerate(chunks, start=1):
        fname = f"packet_{idx:02d}.md"
        text = render_packet(
            kinds_md=kinds_md,
            items=chunk,
            blind=args.blind,
            packet_idx=idx,
            packet_total=len(chunks),
        )
        (out_dir / fname).write_text(text, encoding="utf-8")
        packet_files.append(fname)
        for it in chunk:
            manifest_items[it["h"]] = {
                "packet": fname,
                "source": it["source"],
                "top_label": it["top_label"],
                "top_ratio": it["top_ratio"],
                "has_cached_arbiter": it["has_cached_arbiter"],
            }

    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "input": str(Path(args.input).resolve()),
        "caches": [str(Path(p).resolve()) for p in args.cache],
        "prompt_tag": args.prompt_tag,
        "min_models": min_models,
        "min_consensus_ratio": args.min_consensus_ratio,
        "blind": args.blind,
        "weights": weights,
        "packet_files": packet_files,
        "item_count": len(split_items),
        "items": manifest_items,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (out_dir / "INSTRUCTIONS.md").write_text(
        build_instructions(out_dir.resolve(), packet_files, "claude-code"),
        encoding="utf-8",
    )

    n_arb_overlap = sum(1 for it in split_items if it["has_cached_arbiter"])
    print(
        f"Exported {len(split_items)} split items into {len(chunks)} packet(s) under {out_dir}"
    )
    print(
        f"  resolved={resolved} | incomplete={skipped_incomplete} | "
        f"skipped_cached_arb={skipped_cached_arb} | overlap_with_cached_arb={n_arb_overlap} | "
        f"min_models={min_models} | thr>={args.min_consensus_ratio:.2f} | blind={args.blind}"
    )
    return 0


def extract_json_objects(text: str) -> list[dict[str, Any]]:
    """Extract JSON objects from raw JSONL or fenced/prose-wrapped CLI output."""
    objs: list[dict[str, Any]] = []
    decoder = json.JSONDecoder()
    pos = 0
    n = len(text)
    while pos < n:
        idx = text.find("{", pos)
        if idx == -1:
            break
        try:
            obj, end = decoder.raw_decode(text, idx)
        except json.JSONDecodeError:
            pos = idx + 1
            continue
        if isinstance(obj, dict):
            objs.append(obj)
        pos = end
    return objs


def cmd_import(args: argparse.Namespace) -> int:
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    expected: dict[str, dict[str, Any]] = manifest["items"]
    prompt_tag = args.prompt_tag or manifest.get("prompt_tag") or DEFAULT_ARBITER_PROMPT_TAG

    parsed: dict[str, dict[str, Any]] = {}
    errors: list[str] = []
    unknown: list[str] = []
    duplicates: list[str] = []

    for resp_path_str in args.responses:
        resp_path = Path(resp_path_str)
        if not resp_path.is_file():
            errors.append(f"Missing response file: {resp_path}")
            continue
        raw_objs = extract_json_objects(resp_path.read_text(encoding="utf-8", errors="ignore"))
        for obj in raw_objs:
            h = str(obj.get("h") or obj.get("item_hash") or obj.get("template_hash") or "").strip()
            if not h:
                errors.append(f"{resp_path.name}: object missing h/item_hash: {obj}")
                continue
            if h not in expected:
                unknown.append(h)
                continue
            lbl = str(obj.get("label") or obj.get("kind") or "").strip()
            if lbl not in VALID_KINDS:
                errors.append(f"{resp_path.name}: invalid label '{lbl}' for {h}")
                continue
            raw_also = obj.get("also") if "also" in obj else obj.get("secondary")
            try:
                also = normalize_also(raw_also, lbl)
            except ValueError as exc:
                errors.append(f"{resp_path.name}: {h}: {exc}")
                continue
            if h in parsed:
                duplicates.append(h)
                first = parsed[h]
                if (first["label"], first["secondary"]) != (lbl, also):
                    errors.append(
                        f"{resp_path.name}: conflicting answers for {h}: "
                        f"{first['label']}/{first['secondary']} and {lbl}/{also}"
                    )
                continue
            rationale = str(obj.get("r") or obj.get("rationale") or "").strip()
            parsed[h] = {
                "label": lbl,
                "secondary": also,
                "rationale": rationale,
            }

    missing = sorted(set(expected) - set(parsed))
    print(
        f"Parsed {len(parsed)}/{len(expected)} items "
        f"(missing={len(missing)}, unknown={len(unknown)}, duplicates={len(duplicates)}, errors={len(errors)})"
    )
    if errors:
        for e in errors[:20]:
            print("  ERROR:", e)
    if unknown:
        print("  UNKNOWN HASHES (first 10):", unknown[:10])
    if missing:
        print("  MISSING HASHES (first 10):", missing[:10])

    if args.strict and (missing or unknown or errors):
        print("Aborting write due to --strict validation failures.")
        return 1

    # Optional comparison against cached arbiter (e.g. gemini-helium) and panel top label
    arb_votes: dict[str, str] = {}
    if args.compare_cache:
        for cp in args.compare_cache:
            for rec in load_cache_entries(Path(cp)):
                if rec.get("is_arbiter"):
                    arb_votes[str(rec["item_hash"])] = str(rec["result"]["label"])

    top_agree = 0
    arb_agree = arb_tot = 0
    other_cnt = 0
    now = datetime.now(timezone.utc).isoformat()
    out_path = Path(args.out_cache)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for h in sorted(parsed):
            entry = parsed[h]
            if entry["label"] == "other":
                other_cnt += 1
            if entry["label"] == expected[h].get("top_label"):
                top_agree += 1
            if h in arb_votes:
                arb_tot += 1
                arb_agree += int(entry["label"] == arb_votes[h])
            rec = {
                "item_hash": h,
                "annotator_name": args.annotator_name,
                "prompt_tag": prompt_tag,
                "is_arbiter": True,
                "result": {
                    "label": entry["label"],
                    "secondary": entry["secondary"],
                    "confidence": None,
                    "probs": None,
                    "rationale": entry["rationale"],
                    "usage": {},
                    "latency_ms": 0.0,
                    "raw_response": None,
                    "winning_annotator": None,
                    "drop_item": False,
                },
                "created_at": now,
                "extra": {
                    "adapter": "cli_arb_packets",
                    "model": args.annotator_name,
                    "cost_usd": 0.0,
                },
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    if parsed:
        print(
            f"Wrote {len(parsed)} entries to {out_path} | "
            f"other={other_cnt} ({100*other_cnt/len(parsed):.1f}%) | "
            f"agree_vs_panel_top={top_agree}/{len(parsed)} ({100*top_agree/len(parsed):.1f}%)"
        )
        if arb_tot:
            print(
                f"  agree_vs_cached_arbiter={arb_agree}/{arb_tot} ({100*arb_agree/arb_tot:.1f}%)"
            )
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    pe = sub.add_parser("export", help="Export unresolved splits to compact CLI packets.")
    pe.add_argument("--input", required=True, help="Input JSONL (e.g. data/labels/v2_mined.jsonl)")
    pe.add_argument("--cache", action="append", required=True, help="Panel cache JSONL (repeatable)")
    pe.add_argument("--out-dir", required=True, help="Directory to write packet_*.md + manifest.json")
    pe.add_argument("--kinds-md", default=str(REPO_ROOT / "data/KINDS.md"))
    pe.add_argument("--prompt-tag", default=DEFAULT_ARBITER_PROMPT_TAG)
    pe.add_argument(
        "--source-prompt-tag",
        default=None,
        help="Prompt tag of the votes to combine; required when the caches hold several",
    )
    pe.add_argument("--weights", default=None, help="Comma-separated name=weight overrides")
    pe.add_argument("--min-consensus-ratio", type=float, default=0.60)
    pe.add_argument("--min-models", type=int, default=0, help="0 = auto (modal annotator count)")
    pe.add_argument("--batch-size", type=int, default=60, help="Items per packet; 0 = single packet")
    pe.add_argument(
        "--exclude-annotators",
        default=",".join(sorted(DEFAULT_EXCLUDE_ANNOTATORS)),
    )
    pe.add_argument("--skip-cached-arbiter", action="store_true")
    pe.add_argument("--blind", action="store_true", help="Omit vote counts from packet lines")
    pe.set_defaults(func=cmd_export)

    pi = sub.add_parser("import", help="Validate CLI JSONL responses into panel_labeler cache format.")
    pi.add_argument("--manifest", required=True)
    pi.add_argument("--responses", nargs="+", required=True)
    pi.add_argument("--annotator-name", required=True, help="e.g. claude-code or codex")
    pi.add_argument("--out-cache", required=True)
    pi.add_argument("--prompt-tag", default=None)
    pi.add_argument("--compare-cache", action="append", default=[])
    pi.add_argument("--strict", action="store_true", help="Fail without writing if any error/missing/unknown")
    pi.set_defaults(func=cmd_import)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
