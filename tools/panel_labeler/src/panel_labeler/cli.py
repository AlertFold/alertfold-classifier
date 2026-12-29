"""CLI entrypoint for panel-labeler: check, estimate, run, stats."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from panel_labeler.adapters import build_adapter
from panel_labeler.cache import JsonlCache
from panel_labeler.config import LabelerConfig, load_config
from panel_labeler.engine import PanelEngine

MODELS_DEV_URL = "https://models.dev/api.json"
DEFAULT_MODELS_CACHE = Path("/tmp/models_dev_api.json")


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


def _load_models_dev(cache_path: Path = DEFAULT_MODELS_CACHE, refresh: bool = False) -> dict[str, Any]:
    fresh = (
        cache_path.exists()
        and not refresh
        and (time.time() - cache_path.stat().st_mtime) < 86400
    )
    if fresh:
        return json.loads(cache_path.read_text(encoding="utf-8"))
    req = urllib.request.Request(MODELS_DEV_URL, headers={"User-Agent": "panel-labeler/0.1"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        raw = resp.read().decode("utf-8")
    tmp = cache_path.with_suffix(cache_path.suffix + ".tmp")
    tmp.write_text(raw, encoding="utf-8")
    tmp.replace(cache_path)
    return json.loads(raw)


def _lookup_price(catalog: dict[str, Any], key: str) -> tuple[float, float, float | None] | None:
    if "/" not in key:
        return None
    provider, model_id = key.split("/", 1)
    mdata = ((catalog.get(provider) or {}).get("models") or {}).get(model_id)
    if not isinstance(mdata, dict):
        return None
    cost = mdata.get("cost")
    if not isinstance(cost, dict):
        return None
    if isinstance(cost.get("text"), dict):
        in_blk = cost["text"].get("input") or {}
        out_blk = cost["text"].get("output") or {}
        ip = in_blk.get("price")
        op = out_blk.get("price")
        cp = (in_blk.get("cache") or {}).get("read")
    else:
        ip = cost.get("input")
        op = cost.get("output")
        cp = cost.get("cache_read")
    if not isinstance(ip, (int, float)) or not isinstance(op, (int, float)):
        return None
    return float(ip), float(op), float(cp) if isinstance(cp, (int, float)) else None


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
    sys_prompt = cfg.task.resolved_system_prompt(cfg.config_dir)
    sys_tok = max(1, math.ceil(len(sys_prompt) / 4.0))
    texts = [str(it.get("text") or it.get("masked_template") or it.get("raw_message") or "") for it in items]
    avg_user_tok = sum(max(1, math.ceil(len(t) / 4.0)) for t in texts) / max(len(texts), 1)
    catalog = _load_models_dev(Path(args.models_cache), refresh=args.refresh)

    print(f"Items: {len(items):,} | avg_user_tok={avg_user_tok:.1f} | sys_prompt_tok={sys_tok:,} | disagree={args.disagree_pct:.1f}%")
    print(f"{'Role / Annotator':<24} {'Pricing ID':<32} {'Calls':>8} {'Total $':>10}")
    print("-" * 78)
    grand = 0.0
    names = [*cfg.panel.annotators]
    if cfg.panel.arbiter:
        names.append(cfg.panel.arbiter)

    for idx, name in enumerate(names):
        is_arb = cfg.panel.arbiter == name and idx >= len(cfg.panel.annotators)
        acfg = cfg.annotators[name]
        calls = int(round(len(items) * (args.disagree_pct / 100.0))) if is_arb else len(items)
        pid = acfg.pricing_id or acfg.model
        price = _lookup_price(catalog, pid)
        if price is None:
            print(f"{name:<24} {pid:<32} {calls:>8,} {'(unpriced)':>10}")
            continue
        in_p, out_p, cr_p = price
        hit = (args.cache_hit_pct / 100.0) if cr_p is not None else 0.0
        cached_in = calls * sys_tok * hit
        uncached_in = calls * (sys_tok * (1.0 - hit) + avg_user_tok + (250.0 if is_arb else 20.0))
        out_tok = calls * (args.out_tokens + (40 if is_arb else 0))
        cost = (uncached_in * in_p + cached_in * (cr_p or 0.0) + out_tok * out_p) / 1_000_000.0
        grand += cost
        tag = f"{name} (arb)" if is_arb else name
        print(f"{tag:<24} {pid:<32} {calls:>8,} ${cost:>9.4f}")
    print("-" * 78)
    print(f"{'GRAND TOTAL':<24} {'':<32} {'':>8} ${grand:>9.4f}")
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

    return p


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    sys.exit(args.func(args))


if __name__ == "__main__":
    main()
