"""CLI entrypoint for panel-labeler: check, estimate, run, stats."""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from panel_labeler.adapters import build_adapter
from panel_labeler.adapters.base import AnnotatorResult
from panel_labeler.cache import JsonlCache
from panel_labeler.config import LabelerConfig, load_config
from panel_labeler.engine import PanelEngine
from panel_labeler.estimator import DEFAULT_MODELS_CACHE, estimate_panel_cost, load_models_dev


def _load_jsonl(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rows.append(json.loads(line))
            if limit is not None and len(rows) >= limit:
                break
    return rows


def cmd_check(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    sys_prompt = cfg.task.resolved_system_prompt(cfg.config_dir)
    print(f"Config OK: task={cfg.task.name} choices={len(cfg.task.choices)} prompt_tag={cfg.task.prompt_tag} ({len(sys_prompt)} chars)")

    all_ok = True
    names = list(dict.fromkeys([*cfg.panel.annotators, *([cfg.panel.arbiter] if cfg.panel.arbiter else [])]))
    for name in names:
        adapter = build_adapter(name, cfg.annotators[name], cfg.task)
        ok, detail = adapter.check_ready()
        status = "OK" if ok else "FAIL"
        print(f"  [{status}] {name:<20} adapter={cfg.annotators[name].adapter:<14} {detail}")
        all_ok = all_ok and ok

    if args.probe and all_ok:
        print("Running 1-item dry probe...")
        sample_text = args.probe_text
        schema = cfg.task.resolved_schema(include_arbiter_fields=False)

        async def _probe() -> bool:
            ok_all = True
            for name in cfg.panel.annotators:
                adapter = build_adapter(name, cfg.annotators[name], cfg.task)
                try:
                    res = await adapter.label(sys_prompt, f"Text:\n{sample_text}", schema)
                    print(f"  [PROBE OK] {name}: label={res.label} ({res.latency_ms:.0f}ms)")
                except Exception as exc:
                    print(f"  [PROBE FAIL] {name}: {exc}")
                    ok_all = False
            return ok_all

        all_ok = asyncio.run(_probe()) and all_ok
    return 0 if all_ok else 1


def cmd_estimate(args: argparse.Namespace) -> int:
    cfg: LabelerConfig = load_config(args.config)
    items = _load_jsonl(Path(args.input), limit=args.limit)
    texts = [
        str(
            it.get("text")
            or it.get("masked_template")
            or it.get("raw_message")
            or f"{it.get('title', '')}\n{it.get('summary', '')}".strip()
        )
        for it in items
    ]
    catalog = load_models_dev(Path(args.models_cache), refresh=args.refresh)
    rows, grand, sys_tok, avg_user_tok = estimate_panel_cost(
        cfg,
        texts,
        catalog,
        disagree_pct=args.disagree_pct,
        cache_hit_pct=args.cache_hit_pct,
        out_tokens=args.out_tokens,
    )

    print(f"Items: {len(items):,} | avg_user_tok={avg_user_tok:.1f} | sys_prompt_tok={sys_tok:,} | disagree={args.disagree_pct:.1f}%")
    print(f"{'Role / Annotator':<26} {'Pricing ID':<30} {'Calls':>8} {'Total $':>11}")
    print("-" * 80)
    for r in rows:
        cost_str = f"${r.total_usd:>10.4f}" if r.total_usd is not None else f"{'(unpriced)':>11}"
        print(f"{r.role:<26} {r.pricing_id:<30} {r.calls:>8,} {cost_str}")
    print("-" * 80)
    print(f"{'GRAND TOTAL':<26} {'':<30} {'':>8} ${grand:>10.4f}")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    items = _load_jsonl(Path(args.input), limit=args.limit)
    cache = JsonlCache(args.cache)
    engine = PanelEngine(cfg, cache)
    stats = asyncio.run(
        engine.run(
            items,
            out_consensus=Path(args.out_consensus) if args.out_consensus else None,
            out_splits=Path(args.out_splits) if args.out_splits else None,
            progress_every=args.progress_every,
        )
    )
    print(json.dumps(stats, indent=2))
    return 0


def cmd_stats(args: argparse.Namespace) -> int:
    cache = JsonlCache(args.cache)
    entries = cache.all_entries()
    if not entries:
        print(f"No cache entries in {args.cache}")
        return 0

    by_ann: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_item: dict[str, dict[str, str]] = defaultdict(dict)
    for rec in entries:
        ann = str(rec["annotator_name"])
        by_ann[ann].append(rec)
        if not rec.get("is_arbiter"):
            by_item[str(rec["item_hash"])][ann] = str(rec["result"]["label"])

    print(f"Cache: {args.cache} | entries={len(entries):,} | corrupt_skipped={cache.skipped_corrupt}")
    print("\n=== Per-Annotator Summary ===")
    for ann in sorted(by_ann):
        recs = by_ann[ann]
        lats = sorted(float(r["result"].get("latency_ms", 0.0)) for r in recs)
        p50 = lats[len(lats) // 2] if lats else 0.0
        p95 = lats[min(len(lats) - 1, int(len(lats) * 0.95))] if lats else 0.0
        top_labels = Counter(str(r["result"]["label"]) for r in recs).most_common(5)
        print(f"  {ann:<22} n={len(recs):>6,} | p50={p50:>6.0f}ms p95={p95:>6.0f}ms | top={top_labels}")

    anns = sorted({ann for m in by_item.values() for ann in m})
    if len(anns) >= 2:
        print("\n=== Pairwise Agreement Matrix ===")
        header = f"{'':<20}" + "".join(f"{a[:12]:>13}" for a in anns)
        print(header)
        for a in anns:
            row = f"{a[:19]:<20}"
            for b in anns:
                shared = [(m[a], m[b]) for m in by_item.values() if a in m and b in m]
                if not shared:
                    row += f"{'-':>13}"
                else:
                    pct = 100.0 * sum(1 for x, y in shared if x == y) / len(shared)
                    row += f"{pct:>12.1f}%"
            print(row)
    return 0


_REASON_PRIORITY = {
    "tie": 0,
    "priority_choice_split": 1,
    "below_consensus_ratio": 2,
}


def _sort_splits(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(
        rows,
        key=lambda r: (
            _REASON_PRIORITY.get(str(r.get("reason", "")), 9),
            -len(r.get("vote_counts") or {}),
            str(r.get("item_hash", "")),
        ),
    )


def _format_proposals_summary(proposals: dict[str, Any]) -> str:
    parts = []
    for name, p in sorted((proposals or {}).items()):
        lbl = p.get("label", "?")
        rat = str(p.get("rationale", "")).replace("\n", " ")[:120]
        parts.append(f"{name}={lbl} ({rat})" if rat else f"{name}={lbl}")
    return " | ".join(parts)


def cmd_export_review(args: argparse.Namespace) -> int:
    splits = _load_jsonl(Path(args.splits))
    if args.priority_only:
        splits = [r for r in splits if r.get("reason") in ("tie", "priority_choice_split")]
    splits = _sort_splits(splits)
    if args.max_items is not None:
        splits = splits[: args.max_items]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    fields = [
        "item_hash",
        "reason",
        "vote_counts",
        "text",
        "proposals_summary",
        "suggested_label",
        "human_label",
        "human_secondary",
        "notes",
    ]
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in splits:
            arb = r.get("arbiter") or {}
            vc = r.get("vote_counts") or {}
            suggested = arb.get("label") or (max(vc.items(), key=lambda kv: kv[1])[0] if vc else "")
            writer.writerow(
                {
                    "item_hash": r.get("item_hash", ""),
                    "reason": r.get("reason", ""),
                    "vote_counts": json.dumps(vc, sort_keys=True),
                    "text": r.get("text", ""),
                    "proposals_summary": _format_proposals_summary(r.get("proposals") or {}),
                    "suggested_label": suggested,
                    "human_label": "",
                    "human_secondary": "",
                    "notes": "",
                }
            )
    tmp.replace(out_path)
    print(f"Exported {len(splits):,} review rows -> {out_path}")
    return 0


def cmd_import_review(args: argparse.Namespace) -> int:
    cfg = load_config(args.config) if args.config else None
    allowed = set(cfg.task.choices) if cfg else None
    prompt_tag = args.prompt_tag or (cfg.task.prompt_tag if cfg else "human")
    cache = JsonlCache(args.cache)

    imported = 0
    skipped_empty = 0
    invalid = 0
    with Path(args.csv).open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            label = (row.get("human_label") or "").strip()
            if not label:
                skipped_empty += 1
                continue
            if allowed is not None and label not in allowed:
                print(f"WARN: invalid label {label!r} for {row.get('item_hash')}; skipping", file=sys.stderr)
                invalid += 1
                continue
            sec = (row.get("human_secondary") or "").strip() or None
            if sec and cfg and cfg.task.secondary_choices and sec not in cfg.task.secondary_choices:
                print(f"WARN: ignoring unknown secondary {sec!r} for {row.get('item_hash')}", file=sys.stderr)
                sec = None
            item_h = (row.get("item_hash") or "").strip()
            if not item_h:
                invalid += 1
                continue
            res = AnnotatorResult(
                label=label,
                secondary=sec,
                confidence="high",
                rationale=(row.get("notes") or "human review").strip(),
            )
            cache.put(item_h, args.reviewer, prompt_tag, res, is_arbiter=True)
            imported += 1

    print(f"Imported {imported:,} human labels into {args.cache} (empty={skipped_empty:,}, invalid={invalid:,})")
    return 1 if (invalid and not imported) else 0


def cmd_review(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    cache = JsonlCache(args.cache)
    prompt_tag = args.prompt_tag or cfg.task.prompt_tag
    splits = _sort_splits(_load_jsonl(Path(args.splits)))
    pending = [r for r in splits if not cache.has(str(r.get("item_hash", "")), args.reviewer, prompt_tag)]
    if not pending:
        print("All split items already reviewed.")
        return 0

    choices = cfg.task.choices
    print(f"Reviewing {len(pending):,} pending split(s) as '{args.reviewer}' (tag={prompt_tag}). Enter=accept suggested, s=skip, q=quit.")
    saved = 0
    for idx, r in enumerate(pending, start=1):
        ih = str(r.get("item_hash", ""))
        vc = r.get("vote_counts") or {}
        arb = r.get("arbiter") or {}
        suggested = str(arb.get("label") or (max(vc.items(), key=lambda kv: kv[1])[0] if vc else ""))
        print(f"\n[{idx}/{len(pending)}] {ih} | reason={r.get('reason')} | votes={vc}")
        print(f"Text: {r.get('text', '')}")
        for name, p in sorted((r.get("proposals") or {}).items()):
            print(f"  - {name}: {p.get('label')} ({str(p.get('rationale', ''))[:140]})")
        print("Choices: " + ", ".join(f"{i}:{c}" for i, c in enumerate(choices)))

        raw = input(f"Label [Enter={suggested}, index/name, s=skip, q=quit]: ").strip()
        if raw.lower() == "q":
            break
        if raw.lower() == "s":
            continue
        if raw == "":
            chosen = suggested
        elif raw.isdigit() and 0 <= int(raw) < len(choices):
            chosen = choices[int(raw)]
        elif raw in choices:
            chosen = raw
        else:
            print(f"  Unknown choice {raw!r}; skipped.")
            continue
        cache.put(
            ih,
            args.reviewer,
            prompt_tag,
            AnnotatorResult(label=chosen, confidence="high", rationale="interactive human review"),
            is_arbiter=True,
        )
        saved += 1

    print(f"Saved {saved:,} review decision(s) to {args.cache}.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="panel-labeler", description="Multi-model consensus labeling CLI.")
    sub = p.add_subparsers(dest="command", required=True)

    pc = sub.add_parser("check", help="Validate config and check adapter readiness.")
    pc.add_argument("--config", required=True)
    pc.add_argument("--probe", action="store_true")
    pc.add_argument("--probe-text", default="Service api-gateway returned HTTP 503 for 2 minutes.")
    pc.set_defaults(func=cmd_check)

    pe = sub.add_parser("estimate", help="Estimate labeling cost using models.dev/api.json.")
    pe.add_argument("--config", required=True)
    pe.add_argument("--input", required=True)
    pe.add_argument("--limit", type=int, default=None)
    pe.add_argument("--disagree-pct", type=float, default=15.0)
    pe.add_argument("--cache-hit-pct", type=float, default=90.0)
    pe.add_argument("--out-tokens", type=int, default=120)
    pe.add_argument("--models-cache", default=str(DEFAULT_MODELS_CACHE))
    pe.add_argument("--refresh", action="store_true")
    pe.set_defaults(func=cmd_estimate)

    pr = sub.add_parser("run", help="Run panel labeling with cache resume and arbitration.")
    pr.add_argument("--config", required=True)
    pr.add_argument("--input", required=True)
    pr.add_argument("--cache", required=True)
    pr.add_argument("--out-consensus", default=None)
    pr.add_argument("--out-splits", default=None)
    pr.add_argument("--limit", type=int, default=None)
    pr.add_argument("--progress-every", type=int, default=50)
    pr.set_defaults(func=cmd_run)

    ps = sub.add_parser("stats", help="Summarize cache agreement matrix, labels, and latency.")
    ps.add_argument("--cache", required=True)
    ps.set_defaults(func=cmd_stats)

    px = sub.add_parser("export-review", help="Export prioritized split items to CSV for human review.")
    px.add_argument("--splits", required=True)
    px.add_argument("--out", required=True)
    px.add_argument("--max-items", type=int, default=None)
    px.add_argument("--priority-only", action="store_true")
    px.set_defaults(func=cmd_export_review)

    pi = sub.add_parser("import-review", help="Import reviewed CSV labels back into the append-only cache.")
    pi.add_argument("--csv", required=True)
    pi.add_argument("--cache", required=True)
    pi.add_argument("--config", default=None)
    pi.add_argument("--reviewer", default="human")
    pi.add_argument("--prompt-tag", default=None)
    pi.set_defaults(func=cmd_import_review)

    pv = sub.add_parser("review", help="Interactively review pending splits and persist each decision.")
    pv.add_argument("--config", required=True)
    pv.add_argument("--splits", required=True)
    pv.add_argument("--cache", required=True)
    pv.add_argument("--reviewer", default="human")
    pv.add_argument("--prompt-tag", default=None)
    pv.set_defaults(func=cmd_review)

    return p


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    sys.exit(args.func(args))


if __name__ == "__main__":
    main()
