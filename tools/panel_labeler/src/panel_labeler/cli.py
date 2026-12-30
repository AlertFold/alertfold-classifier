"""CLI entrypoint for panel-labeler: check, estimate, run, stats."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from panel_labeler.adapters import build_adapter
from panel_labeler.cache import JsonlCache, resolve_item_hash
from panel_labeler.config import LabelerConfig, apply_panel_overrides, load_config
from panel_labeler.engine import PanelEngine
from panel_labeler.estimator import DEFAULT_MODELS_CACHE, estimate_panel_cost, load_models_dev
from panel_labeler.review import (
    build_review_queue,
    export_review_csv,
    import_review_csv,
    run_interactive_review,
)
from panel_labeler.sample import sample_jsonl, summarize_actual_usage_and_cost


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
    apply_panel_overrides(cfg, annotators=args.annotators, arbiter=args.arbiter)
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
    apply_panel_overrides(cfg, annotators=args.annotators, arbiter=args.arbiter)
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
    apply_panel_overrides(cfg, annotators=args.annotators, arbiter=args.arbiter)
    items = _load_jsonl(Path(args.input), limit=args.limit)
    cache = JsonlCache(args.cache)
    engine = PanelEngine(cfg, cache)
    stats = asyncio.run(
        engine.run(
            items,
            out_consensus=Path(args.out_consensus) if args.out_consensus else None,
            out_splits=Path(args.out_splits) if args.out_splits else None,
            out_all=Path(args.out_all) if args.out_all else None,
            progress_every=args.progress_every,
        )
    )
    print(json.dumps(stats, indent=2))
    if engine.stopped:
        print("Interrupted: run again with the same cache to finish.", file=sys.stderr)
        return 130
    if stats["errors"] > args.max_errors:
        print(
            f"{stats['errors']} annotation call(s) failed (--max-errors {args.max_errors}). "
            "Successful ones are cached: run again to retry only the failures.",
            file=sys.stderr,
        )
        return 1
    return 0


def cmd_stats(args: argparse.Namespace) -> None:
    cache = JsonlCache(args.cache)
    entries = cache.all_entries()
    if not entries:
        print(f"No cache entries in {args.cache}")
        return

    by_ann: dict[str, list[dict[str, Any]]] = defaultdict(list)
    # Votes are only comparable under the same prompt.
    by_item: dict[tuple[str, str], dict[str, str]] = defaultdict(dict)
    for rec in entries:
        ann = str(rec["annotator_name"])
        by_ann[ann].append(rec)
        if not rec.get("is_arbiter"):
            by_item[(str(rec["item_hash"]), str(rec["prompt_tag"]))][ann] = str(rec["result"]["label"])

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


def cmd_export_review(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    apply_panel_overrides(cfg, annotators=args.annotators, arbiter=args.arbiter)
    items = _load_jsonl(Path(args.input), limit=args.limit)
    cache = JsonlCache(args.cache)
    queue = build_review_queue(
        cfg, items, cache, filter_mode=args.filter, audit_pct=args.audit_pct
    )
    n = export_review_csv(queue, Path(args.out), max_items=args.max_items)
    print(f"Exported {n:,} review rows -> {args.out} (filter={args.filter}, audit_pct={args.audit_pct})")
    return 0


def cmd_import_review(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    cache = JsonlCache(args.cache)
    stats = import_review_csv(cfg, Path(args.csv), cache, reviewer=args.reviewer)
    print(
        f"Imported {stats['imported']:,} human labels into {args.cache} "
        f"(empty={stats['empty']:,}, invalid={stats['invalid']:,})"
    )
    return 1 if (stats["invalid"] and not stats["imported"]) else 0


def cmd_review(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    apply_panel_overrides(cfg, annotators=args.annotators, arbiter=args.arbiter)
    items = _load_jsonl(Path(args.input), limit=args.limit)
    cache = JsonlCache(args.cache)
    queue = build_review_queue(
        cfg, items, cache, filter_mode=args.filter, audit_pct=args.audit_pct
    )
    run_interactive_review(cfg, queue, cache, reviewer=args.reviewer)
    return 0


def cmd_sample(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    apply_panel_overrides(cfg, annotators=args.annotators, arbiter=args.arbiter)

    out_dir = (
        Path(args.out_dir)
        if args.out_dir
        else Path.home() / ".cache/panel-labeler" / f"sample_{args.size}"
    )
    sample_path = out_dir / "sample.jsonl"
    cache_path = out_dir / "cache.jsonl"
    cons_path = out_dir / "consensus.jsonl"
    splits_path = out_dir / "splits.jsonl"

    if args.refresh_cache and cache_path.exists():
        cache_path.unlink()

    items = sample_jsonl(
        Path(args.input),
        sample_path,
        size=args.size,
        seed=args.seed,
        stratify_field=args.stratify_field,
    )
    print(f"Sampled {len(items):,} rows (seed={args.seed}, stratify={args.stratify_field or 'none'}) -> {sample_path}")

    catalog = load_models_dev(Path(args.models_cache), refresh=args.refresh)
    est_rows, est_grand, sys_tok, avg_user_tok = estimate_panel_cost(
        cfg,
        [str(it["text"]) for it in items],
        catalog,
        disagree_pct=args.disagree_pct,
        cache_hit_pct=args.cache_hit_pct,
        out_tokens=args.out_tokens,
    )
    print(f"Projected cost for {len(items):,} items (sys={sys_tok:,} tok, avg_user={avg_user_tok:.1f} tok, disagree={args.disagree_pct:.1f}%): ${est_grand:.4f}")
    if args.dry_estimate:
        for r in est_rows:
            cs = f"${r.total_usd:.4f}" if r.total_usd is not None else "(unpriced)"
            print(f"  {r.role:<26} {r.pricing_id:<42} calls={r.calls:>4} est={cs}")
        return 0

    # Filter out annotators that fail local pre-flight if --skip-unready is set; otherwise report clearly.
    ready_names: list[str] = []
    for name in cfg.panel.annotators:
        ok, detail = build_adapter(name, cfg.annotators[name], cfg.task).check_ready()
        if ok:
            ready_names.append(name)
            print(f"  [READY] {name:<26} {detail}")
        else:
            print(f"  [SKIP/NOT READY] {name:<17} {detail}")
    if cfg.panel.arbiter:
        ok_a, det_a = build_adapter(cfg.panel.arbiter, cfg.annotators[cfg.panel.arbiter], cfg.task).check_ready()
        print(f"  [{'READY' if ok_a else 'SKIP/NOT READY'}] {cfg.panel.arbiter:<26} (arbiter) {det_a}")
        if not ok_a:
            cfg.panel.arbiter = None
    if not ready_names:
        print("No ready annotators found (set API keys or run with --dry-estimate).")
        return 1
    cfg.panel.annotators = ready_names

    cache = JsonlCache(cache_path)
    engine = PanelEngine(cfg, cache)
    run_stats = asyncio.run(
        engine.run(items, out_consensus=cons_path, out_splits=splits_path, progress_every=max(1, len(items) // 4))
    )
    print("\n=== Run Summary ===")
    print(json.dumps(run_stats, indent=2))

    # Print real measured token, reasoning-token, latency, and USD cost table.
    usage_rows, actual_grand = summarize_actual_usage_and_cost(
        cfg, cache, catalog, item_hashes={resolve_item_hash(it) for it in items}
    )
    print("\n=== Measured Tokens, Reasoning & Cost ===")
    print(f"{'Annotator':<26} {'N':>4} {'Avg In':>8} {'Avg Cache':>9} {'Avg Out':>8} {'Avg Reas':>9} {'Avg ms':>8} {'Actual $':>10}")
    print("-" * 92)
    for r in usage_rows:
        usd_s = f"${r['usd']:.5f}" if r["usd"] is not None else "(unpriced)"
        flag = " !THINK" if r["thinking_leak"] else ""
        print(
            f"{r['annotator']:<26} {r['n']:>4} {r['avg_in']:>8.1f} {r['avg_cached']:>9.1f} "
            f"{r['avg_out']:>8.1f} {r['avg_reas']:>9.1f} {r['avg_ms']:>8.0f} {usd_s:>10}{flag}"
        )
    print("-" * 92)
    print(f"{'MEASURED TOTAL':<26} {'':>4} {'':>8} {'':>9} {'':>8} {'':>9} {'':>8} ${actual_grand:>9.5f}")
    print(f"Artifacts: {out_dir}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="panel-labeler", description="Multi-model consensus labeling CLI.")
    sub = p.add_subparsers(dest="command", required=True)

    pc = sub.add_parser("check", help="Validate config and check adapter readiness.")
    pc.add_argument("--config", required=True)
    pc.add_argument("--annotators", default=None, help="Comma-separated annotators or OpenRouter org/model[@provider] specs.")
    pc.add_argument("--arbiter", default=None, help="Override arbiter name, org/model[@provider], or 'none'.")
    pc.add_argument("--probe", action="store_true")
    pc.add_argument("--probe-text", default="Service api-gateway returned HTTP 503 for 2 minutes.")
    pc.set_defaults(func=cmd_check)

    pe = sub.add_parser("estimate", help="Estimate labeling cost using models.dev/api.json.")
    pe.add_argument("--config", required=True)
    pe.add_argument("--input", required=True)
    pe.add_argument("--annotators", default=None, help="Comma-separated subset of annotators from config.")
    pe.add_argument("--arbiter", default=None, help="Override arbiter name (or 'none').")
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
    pr.add_argument("--annotators", default=None, help="Comma-separated subset of annotators from config.")
    pr.add_argument("--arbiter", default=None, help="Override arbiter name (or 'none').")
    pr.add_argument("--out-consensus", default=None)
    pr.add_argument("--out-splits", default=None)
    pr.add_argument("--out-all", default=None, help="Write per-item joined snapshot with every annotator proposal + arbiter.")
    pr.add_argument("--limit", type=int, default=None)
    pr.add_argument("--progress-every", type=int, default=50)
    pr.add_argument("--max-errors", type=int, default=0, help="Failed annotation calls to tolerate before exiting with 1.")
    pr.set_defaults(func=cmd_run)

    ps = sub.add_parser("stats", help="Summarize cache agreement matrix, labels, and latency.")
    ps.add_argument("--cache", required=True)
    ps.set_defaults(func=cmd_stats)

    px = sub.add_parser("export-review", help="Export prioritized review queue to CSV.")
    px.add_argument("--config", required=True)
    px.add_argument("--input", required=True)
    px.add_argument("--cache", required=True)
    px.add_argument("--out", required=True)
    px.add_argument("--annotators", default=None, help="Panel used for `run`, when it was overridden there.")
    px.add_argument("--arbiter", default=None, help="Override arbiter name (or 'none').")
    px.add_argument("--filter", choices=["splits", "priority", "low-confidence", "all"], default="all")
    px.add_argument("--audit-pct", type=float, default=0.0)
    px.add_argument("--max-items", type=int, default=None)
    px.add_argument("--limit", type=int, default=None)
    px.set_defaults(func=cmd_export_review)

    pi = sub.add_parser("import-review", help="Import validated CSV human labels into the cache.")
    pi.add_argument("--config", required=True)
    pi.add_argument("--csv", required=True)
    pi.add_argument("--cache", required=True)
    pi.add_argument("--reviewer", default="human")
    pi.set_defaults(func=cmd_import_review)

    pv = sub.add_parser("review", help="Keyboard-driven terminal review queue with undo.")
    pv.add_argument("--config", required=True)
    pv.add_argument("--input", required=True)
    pv.add_argument("--cache", required=True)
    pv.add_argument("--annotators", default=None, help="Panel used for `run`, when it was overridden there.")
    pv.add_argument("--arbiter", default=None, help="Override arbiter name (or 'none').")
    pv.add_argument("--filter", choices=["splits", "priority", "low-confidence", "all"], default="all")
    pv.add_argument("--audit-pct", type=float, default=0.0)
    pv.add_argument("--reviewer", default="human")
    pv.add_argument("--limit", type=int, default=None)
    pv.set_defaults(func=cmd_review)

    psm = sub.add_parser("sample", help="Sample N rows, run panel subset, and report real token/reasoning/cost stats.")
    psm.add_argument("--config", required=True)
    psm.add_argument("--input", required=True)
    psm.add_argument("--size", type=int, default=20)
    psm.add_argument("--seed", type=int, default=42)
    psm.add_argument("--stratify-field", default=None)
    psm.add_argument("--annotators", default=None, help="Comma-separated subset of annotators from config.")
    psm.add_argument("--arbiter", default=None, help="Override arbiter name (or 'none').")
    psm.add_argument("--out-dir", default=None)
    psm.add_argument("--refresh-cache", action="store_true")
    psm.add_argument("--dry-estimate", action="store_true")
    psm.add_argument("--disagree-pct", type=float, default=15.0)
    psm.add_argument("--cache-hit-pct", type=float, default=90.0)
    psm.add_argument("--out-tokens", type=int, default=120)
    psm.add_argument("--models-cache", default=str(DEFAULT_MODELS_CACHE))
    psm.add_argument("--refresh", action="store_true")
    psm.set_defaults(func=cmd_sample)

    return p


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    sys.exit(args.func(args) or 0)


if __name__ == "__main__":
    main()
