#!/usr/bin/env python3
"""Standalone interactive labeling cost estimator using live models.dev pricing (stdlib-only).

Fetches https://models.dev/api.json (cached under ~/.cache/alertfold-classifier for 24h), measures
actual dataset counts and system-prompt length from this repository, and computes a per-model
USD cost breakdown across Annotator A, Annotator B, Frontier Arbiter, and optional Synthesis.
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from log_preprocessor import LogPreprocessor
from paths import safe_path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DEV_URL = "https://models.dev/api.json"
DEFAULT_CACHE_PATH = Path.home() / ".cache/alertfold-classifier/models_dev_api.json"
CACHE_TTL_SECS = 24 * 3600

LOCAL_FREE_KEY = "local/free"
DEFAULT_TEXTS_CANDIDATES = (
    ROOT / "raw-wt/data/texts.jsonl",
    ROOT / "data/texts.jsonl",
)


@dataclass(frozen=True)
class ModelPricing:
    key: str  # provider/model_id
    provider: str
    model_id: str
    display_name: str
    input_per_m: float
    output_per_m: float
    cache_read_per_m: float | None = None
    reasoning_per_m: float | None = None


LOCAL_FREE = ModelPricing(
    key=LOCAL_FREE_KEY,
    provider="local",
    model_id="free",
    display_name="Local / Free ($0.00)",
    input_per_m=0.0,
    output_per_m=0.0,
    cache_read_per_m=0.0,
)


@dataclass(frozen=True)
class DatasetStats:
    texts_path: Path
    total_rows: int
    matched_rows: int
    unmatched_rows: int
    unique_total: int
    unique_unmatched: int
    avg_alert_tokens: float
    avg_unmatched_tokens: float
    token_method: str
    system_prompt_tokens: int
    system_prompt_chars: int
    prompt_tag: str


@dataclass(frozen=True)
class RoleEstimate:
    role: str
    model: ModelPricing
    calls: int
    uncached_input_tokens: int
    cached_input_tokens: int
    output_tokens: int
    input_cost: float
    cache_cost: float
    output_cost: float

    @property
    def total_cost(self) -> float:
        return self.input_cost + self.cache_cost + self.output_cost


# ---------------------------------------------------------------------------
# 1. Token Estimation (Tokenizer if installed, otherwise chars / 4)
# ---------------------------------------------------------------------------
def _make_token_counter() -> tuple[Any, str]:
    try:
        import tiktoken  # type: ignore[import-not-found]

        enc = tiktoken.get_encoding("cl100k_base")
        return (lambda text: len(enc.encode(text))), "tiktoken:cl100k_base"
    except Exception:
        pass
    return (lambda text: max(1, math.ceil(len(text) / 4.0)) if text else 0), "chars/4"


# ---------------------------------------------------------------------------
# 2. Safe models.dev/api.json Fetch & Parsing
# ---------------------------------------------------------------------------
def load_models_dev(cache_path: Path = DEFAULT_CACHE_PATH, refresh: bool = False) -> dict[str, Any]:
    fresh = (
        cache_path.exists()
        and not refresh
        and (time.time() - cache_path.stat().st_mtime) < CACHE_TTL_SECS
    )
    if fresh:
        return json.loads(cache_path.read_text(encoding="utf-8"))

    req = urllib.request.Request(
        MODELS_DEV_URL,
        headers={"User-Agent": "alertfold-labeling-cost-estimator/1.0"},
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read().decode("utf-8")
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.with_suffix(cache_path.suffix + ".tmp")
        tmp.write_text(raw, encoding="utf-8")
        tmp.replace(cache_path)
        return json.loads(raw)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        if cache_path.exists():
            print(f"WARN: fetch failed ({exc}); using stale cache {cache_path}", file=sys.stderr)
            return json.loads(cache_path.read_text(encoding="utf-8"))
        raise SystemExit(f"Failed to fetch {MODELS_DEV_URL} and no cache at {cache_path}: {exc}") from exc


def _to_price(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)):
        fval = float(val)
        return fval if math.isfinite(fval) and fval >= 0.0 else None
    return None


def parse_model_cost(cost: Any) -> tuple[float, float, float | None, float | None] | None:
    """Parse flat `cost.{input,output,cache_read,reasoning}` or nested `cost.text.{...}`.

    Returns None when required input or output price is missing (never defaults to $0.00).
    """
    if not isinstance(cost, dict):
        return None

    # Nested schema: cost.text.{input.price, input.cache.read, output.price}
    text_block = cost.get("text")
    if isinstance(text_block, dict):
        in_blk = text_block.get("input")
        out_blk = text_block.get("output")
        in_price = _to_price(in_blk.get("price")) if isinstance(in_blk, dict) else _to_price(in_blk)
        out_price = _to_price(out_blk.get("price")) if isinstance(out_blk, dict) else _to_price(out_blk)
        cache_read = None
        if isinstance(in_blk, dict) and isinstance(in_blk.get("cache"), dict):
            cache_read = _to_price(in_blk["cache"].get("read"))
        reasoning = _to_price(out_blk.get("reasoning")) if isinstance(out_blk, dict) else None
        if in_price is None or out_price is None:
            return None
        return in_price, out_price, cache_read, reasoning

    # Flat schema: cost.{input, output, cache_read, reasoning}
    in_price = _to_price(cost.get("input"))
    out_price = _to_price(cost.get("output"))
    if in_price is None or out_price is None:
        return None
    cache_read = _to_price(cost.get("cache_read"))
    reasoning = _to_price(cost.get("reasoning"))
    return in_price, out_price, cache_read, reasoning


def parse_catalog(raw: dict[str, Any]) -> tuple[list[ModelPricing], int]:
    priced: list[ModelPricing] = []
    skipped_unpriced = 0
    if not isinstance(raw, dict):
        return priced, skipped_unpriced

    for provider_id, pdata in sorted(raw.items()):
        if not isinstance(pdata, dict):
            continue
        models = pdata.get("models")
        if not isinstance(models, dict):
            continue
        for model_id, mdata in sorted(models.items()):
            if not isinstance(mdata, dict):
                skipped_unpriced += 1
                continue
            parsed = parse_model_cost(mdata.get("cost"))
            if parsed is None:
                skipped_unpriced += 1
                continue
            in_p, out_p, cr_p, rs_p = parsed
            name = str(mdata.get("name") or model_id)
            priced.append(
                ModelPricing(
                    key=f"{provider_id}/{model_id}",
                    provider=provider_id,
                    model_id=model_id,
                    display_name=name,
                    input_per_m=in_p,
                    output_per_m=out_p,
                    cache_read_per_m=cr_p,
                    reasoning_per_m=rs_p,
                )
            )
    return priced, skipped_unpriced


# ---------------------------------------------------------------------------
# 3. Exact System Prompt & Dataset Measurement (stdlib-only)
# ---------------------------------------------------------------------------
def _read_prompt_tag() -> str:
    toml_path = ROOT / "pipeline.toml"
    if not toml_path.exists():
        return "kinds-v3"
    try:
        import tomllib

        data = tomllib.loads(toml_path.read_text(encoding="utf-8"))
        return str(data.get("encoder", {}).get("prompt_tag", "kinds-v3"))
    except Exception:
        return "kinds-v3"


def _extract_prompt_tightenings_stdlib() -> str:
    rl_path = ROOT / "training/run_labeling.py"
    if not rl_path.exists():
        return ""
    tree = ast.parse(rl_path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "PROMPT_TIGHTENINGS":
                    val = ast.literal_eval(node.value)
                    return str(val)
    return ""


def get_system_prompt() -> tuple[str, str]:
    prompt_tag = _read_prompt_tag()
    guide_path = ROOT / "data/KINDS.md"
    guide = guide_path.read_text(encoding="utf-8") if guide_path.exists() else ""

    # Prefer calling build_system_prompt() directly if run_labeling imports cleanly.
    sys_dir = str(ROOT / "training")
    if sys_dir not in sys.path:
        sys.path.insert(0, sys_dir)
    try:
        import run_labeling  # type: ignore[import-not-found]

        return run_labeling.build_system_prompt(guide), str(getattr(run_labeling, "PROMPT_TAG", prompt_tag))
    except Exception:
        pass

    # Pure-stdlib fallback matching run_labeling.build_system_prompt() verbatim.
    tightenings = _extract_prompt_tightenings_stdlib()
    prompt = (
        "You are a senior SRE labeling normalized alerts and logs for AlertFold.\n"
        "Label strictly from what the text says happened; source, severity, and query are not used.\n\n"
        f"{guide.strip()}\n\n"
        "### Extra Tie-Breaking Rules (v3)\n"
        f"{tightenings}\n\n"
        "Output ONLY valid JSON matching the provided schema. Keep rationale concise."
    )
    return prompt, prompt_tag


def resolve_texts_path(override: str | None) -> Path:
    if override:
        p = Path(override).expanduser()
        if not p.exists():
            raise SystemExit(f"texts file not found: {p}")
        return p
    for cand in DEFAULT_TEXTS_CANDIDATES:
        if cand.exists():
            return cand
    raise SystemExit("No texts.jsonl found; pass --texts /path/to/texts.jsonl")


def measure_dataset(texts_path: Path) -> DatasetStats:
    count_tok, method = _make_token_counter()
    sys_prompt, prompt_tag = get_system_prompt()
    sys_tok = count_tok(sys_prompt)

    sys_dir = str(ROOT / "training")
    if sys_dir not in sys.path:
        sys.path.insert(0, sys_dir)
    try:
        import rough  # type: ignore[import-not-found]

        rough_fn = rough.kind
    except Exception:
        rough_fn = None

    total_rows = 0
    matched_rows = 0
    unmatched_rows = 0
    seen_all: set[str] = set()
    seen_unmatched: set[str] = set()
    tok_all_sum = 0
    tok_unmatched_sum = 0

    with texts_path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            total_rows += 1
            title = str(row.get("title", "")).strip()
            summary = str(row.get("summary", "")).strip()
            raw = f"{title}\n{summary}".strip()
            # As adapt_texts.py does: one template, one label.
            norm = LogPreprocessor.mask_message(raw)
            ntok = count_tok(raw)

            if norm and norm not in seen_all:
                seen_all.add(norm)
                tok_all_sum += ntok

            is_matched = False
            if rough_fn is not None:
                k, _ = rough_fn(row)
                is_matched = k != "?"
            if is_matched:
                matched_rows += 1
            else:
                unmatched_rows += 1
                if norm and norm not in seen_unmatched:
                    seen_unmatched.add(norm)
                    tok_unmatched_sum += ntok

    avg_all = tok_all_sum / max(len(seen_all), 1)
    avg_unm = tok_unmatched_sum / max(len(seen_unmatched), 1) if seen_unmatched else avg_all

    return DatasetStats(
        texts_path=texts_path,
        total_rows=total_rows,
        matched_rows=matched_rows,
        unmatched_rows=unmatched_rows,
        unique_total=len(seen_all),
        unique_unmatched=len(seen_unmatched),
        avg_alert_tokens=avg_all,
        avg_unmatched_tokens=avg_unm,
        token_method=method,
        system_prompt_tokens=sys_tok,
        system_prompt_chars=len(sys_prompt),
        prompt_tag=prompt_tag,
    )


# ---------------------------------------------------------------------------
# 4. Cost Calculation & Formatting
# ---------------------------------------------------------------------------
def compute_role_cost(
    role: str,
    model: ModelPricing,
    calls: int,
    sys_prompt_tokens: int,
    per_call_user_tokens: float,
    per_call_output_tokens: float,
    cache_hit_pct: float,
) -> RoleEstimate:
    if calls <= 0:
        return RoleEstimate(role, model, 0, 0, 0, 0, 0.0, 0.0, 0.0)

    can_cache = model.cache_read_per_m is not None
    effective_hit = (cache_hit_pct / 100.0) if can_cache else 0.0
    cached_in = int(round(calls * sys_prompt_tokens * effective_hit))
    uncached_sys = calls * sys_prompt_tokens - cached_in
    uncached_user = int(round(calls * per_call_user_tokens))
    uncached_in = uncached_sys + uncached_user
    out_tok = int(round(calls * per_call_output_tokens))

    in_cost = (uncached_in / 1_000_000.0) * model.input_per_m
    cache_rate = model.cache_read_per_m if model.cache_read_per_m is not None else 0.0
    cache_cost = (cached_in / 1_000_000.0) * cache_rate
    out_cost = (out_tok / 1_000_000.0) * model.output_per_m
    return RoleEstimate(role, model, calls, uncached_in, cached_in, out_tok, in_cost, cache_cost, out_cost)


def fmt_int(n: int) -> str:
    return f"{n:,}"


def fmt_usd(val: float) -> str:
    if val >= 1.0:
        return f"${val:,.2f}"
    return f"${val:.4f}"


def print_breakdown(
    estimates: list[RoleEstimate],
    stats: DatasetStats,
    scope_label: str,
    disagree_pct: float,
    cache_hit_pct: float,
    out_tokens: int,
) -> None:
    print()
    print(f"=== Labeling Cost Estimate ({scope_label}) ===")
    print(
        f"Dataset: {stats.texts_path.name} | total={stats.total_rows:,} "
        f"(matched={stats.matched_rows:,}, unmatched={stats.unmatched_rows:,}) | "
        f"prompt={stats.prompt_tag} ({stats.system_prompt_tokens:,} tok, {stats.system_prompt_chars:,} chars) | "
        f"tok={stats.token_method}"
    )
    print(f"Settings: disagree={disagree_pct:.1f}% | cache_hit={cache_hit_pct:.0f}% | avg_out={out_tokens} tok")
    print()

    headers = (
        "Role",
        "provider/model_id",
        "Calls",
        "Uncached In",
        "Cached In",
        "Output",
        "Input $",
        "Cache $",
        "Output $",
        "Total $",
    )
    rows: list[tuple[str, ...]] = []
    for e in estimates:
        rows.append(
            (
                e.role,
                e.model.key[:34],
                fmt_int(e.calls),
                fmt_int(e.uncached_input_tokens),
                fmt_int(e.cached_input_tokens),
                fmt_int(e.output_tokens),
                fmt_usd(e.input_cost),
                fmt_usd(e.cache_cost),
                fmt_usd(e.output_cost),
                fmt_usd(e.total_cost),
            )
        )

    gt = (
        "GRAND TOTAL",
        "",
        fmt_int(sum(e.calls for e in estimates)),
        fmt_int(sum(e.uncached_input_tokens for e in estimates)),
        fmt_int(sum(e.cached_input_tokens for e in estimates)),
        fmt_int(sum(e.output_tokens for e in estimates)),
        fmt_usd(sum(e.input_cost for e in estimates)),
        fmt_usd(sum(e.cache_cost for e in estimates)),
        fmt_usd(sum(e.output_cost for e in estimates)),
        fmt_usd(sum(e.total_cost for e in estimates)),
    )

    all_rows = [headers] + rows + [gt]
    widths = [max(len(r[i]) for r in all_rows) for i in range(len(headers))]

    def _fmt_row(r: tuple[str, ...]) -> str:
        parts = []
        for i, cell in enumerate(r):
            parts.append(cell.ljust(widths[i]) if i < 2 else cell.rjust(widths[i]))
        return " | ".join(parts)

    sep = "-+-".join("-" * w for w in widths)
    print(_fmt_row(headers))
    print(sep)
    for r in rows:
        print(_fmt_row(r))
    print(sep)
    print(_fmt_row(gt))
    print()


# ---------------------------------------------------------------------------
# 5. Model Lookup & Interactive Picker
# ---------------------------------------------------------------------------
def search_models(catalog: list[ModelPricing], query: str, limit: int = 20) -> list[ModelPricing]:
    q = query.strip().lower()
    if not q:
        preferred = ("openai/", "anthropic/", "google/", "deepseek/", "qwen/", "mistral/")
        ranked = [m for m in catalog if m.key.startswith(preferred)]
        return (ranked or catalog)[:limit]
    terms = q.split()
    hits = [
        m
        for m in catalog
        if all(t in m.key.lower() or t in m.display_name.lower() for t in terms)
    ]
    hits.sort(key=lambda m: (m.input_per_m + m.output_per_m, m.key))
    return hits[:limit]


def find_model_by_key(catalog: list[ModelPricing], key: str) -> ModelPricing:
    norm = key.strip().lower()
    if norm in ("local", "free", "local/free", "none", "skip"):
        return LOCAL_FREE
    for m in catalog:
        if m.key.lower() == norm:
            return m
    hits = search_models(catalog, key, limit=5)
    hint = ", ".join(h.key for h in hits) if hits else "none"
    raise SystemExit(f"Priced model not found: {key!r} (closest matches: {hint})")


def pick_model_interactive(
    role: str,
    catalog: list[ModelPricing],
    current: ModelPricing | None = None,
    allow_skip: bool = False,
) -> ModelPricing:
    hint = f" [Enter = keep {current.key}]" if current else " [Enter = Local/Free ($0.00)]"
    if allow_skip and current is None:
        hint = " [Enter = skip / Local ($0.00)]"

    while True:
        query = input(f"\nSearch model for {role} (e.g. 'anthropic sonnet', 'openai mini', 'local'){hint}: ").strip()
        if not query:
            return current or LOCAL_FREE
        if query.lower() in ("local", "free", "local/free", "0", "skip", "none"):
            return LOCAL_FREE

        hits = search_models(catalog, query, limit=20)
        print(f"  [0] {LOCAL_FREE.display_name} ({LOCAL_FREE.key})")
        for idx, m in enumerate(hits, start=1):
            cr = f" cache=${m.cache_read_per_m:g}" if m.cache_read_per_m is not None else " cache=n/a"
            print(f"  [{idx}] {m.key:<38} in=${m.input_per_m:g}/M  out=${m.output_per_m:g}/M{cr}")
        if not hits:
            print("  No priced matches found. Try another filter or choose [0] Local / Free.")
            continue

        choice = input(f"Select [0-{len(hits)}] (or Enter to search again): ").strip()
        if not choice:
            continue
        if choice.isdigit():
            num = int(choice)
            if num == 0:
                return LOCAL_FREE
            if 1 <= num <= len(hits):
                return hits[num - 1]
        print("  Invalid choice.")


def _prompt_float(label: str, default: float, lo: float = 0.0, hi: float = 100.0) -> float:
    raw = input(f"{label} [{default:g}]: ").strip()
    if not raw:
        return default
    try:
        val = float(raw)
        if lo <= val <= hi:
            return val
    except ValueError:
        pass
    print(f"  Invalid value; keeping {default:g}.")
    return default


def _prompt_int(label: str, default: int, lo: int = 0) -> int:
    raw = input(f"{label} [{default}]: ").strip()
    if not raw:
        return default
    try:
        val = int(raw.replace(",", ""))
        if val >= lo:
            return val
    except ValueError:
        pass
    print(f"  Invalid value; keeping {default}.")
    return default


def compute_all_estimates(
    stats: DatasetStats,
    n_templates: int,
    avg_alert_tokens: float,
    model_a: ModelPricing,
    model_b: ModelPricing,
    arbiter: ModelPricing,
    synth: ModelPricing,
    disagree_pct: float,
    cache_hit_pct: float,
    out_tokens: int,
    synth_calls: int,
    synth_in_tokens: int,
    synth_out_tokens: int,
) -> list[RoleEstimate]:
    # render_decision_user sends the template and 2 examples, and ~20 tokens around them.
    ann_user_tokens = avg_alert_tokens * 3.0 + 20.0
    arb_calls = int(round(n_templates * (disagree_pct / 100.0)))
    arb_user_tokens = ann_user_tokens + 250.0
    arb_out_tokens = max(out_tokens, 160)

    return [
        compute_role_cost("Annotator A", model_a, n_templates, stats.system_prompt_tokens, ann_user_tokens, out_tokens, cache_hit_pct),
        compute_role_cost("Annotator B", model_b, n_templates, stats.system_prompt_tokens, ann_user_tokens, out_tokens, cache_hit_pct),
        compute_role_cost("Frontier Arbiter", arbiter, arb_calls, stats.system_prompt_tokens, arb_user_tokens, arb_out_tokens, cache_hit_pct),
        compute_role_cost("Pair/Backfill Synth", synth, synth_calls, 0, float(synth_in_tokens), float(synth_out_tokens), 0.0),
    ]


def main() -> None:
    p = argparse.ArgumentParser(description="Interactive labeling cost estimator using models.dev/api.json.")
    p.add_argument("--texts", default=None, help="Path to texts.jsonl (auto-detects raw-wt/data/texts.jsonl).")
    p.add_argument("--cache", default=str(DEFAULT_CACHE_PATH), help="models.dev JSON cache path.")
    p.add_argument("--refresh", action="store_true", help="Force re-fetch of models.dev/api.json.")
    p.add_argument("--scope", choices=["full", "unmatched", "custom"], default=None)
    p.add_argument("--count", type=int, default=None, help="Custom template count when --scope=custom.")
    p.add_argument("--model-a", default=None, help="provider/model_id or 'local' for Annotator A.")
    p.add_argument("--model-b", default=None, help="provider/model_id or 'local' for Annotator B.")
    p.add_argument("--arbiter", default=None, help="provider/model_id or 'local' for Frontier Arbiter.")
    p.add_argument("--synth", default=None, help="provider/model_id or 'local' for Pair/Backfill Synthesizer.")
    p.add_argument("--disagree-pct", type=float, default=15.0)
    p.add_argument("--cache-hit-pct", type=float, default=90.0)
    p.add_argument("--out-tokens", type=int, default=120)
    p.add_argument("--synth-calls", type=int, default=0, help="Total pair + backfill synthesis calls.")
    p.add_argument("--synth-in-tokens", type=int, default=650)
    p.add_argument("--synth-out-tokens", type=int, default=450)
    p.add_argument("--no-interactive", action="store_true")
    p.add_argument("--compare", action="store_true", help="Print a preset comparison across common arbiter models.")
    args = p.parse_args()

    texts_path = resolve_texts_path(args.texts)
    stats = measure_dataset(texts_path)
    raw_catalog = load_models_dev(safe_path(args.cache), refresh=args.refresh)
    catalog, skipped_unpriced = parse_catalog(raw_catalog)

    print(
        f"Loaded {len(catalog):,} priced models from models.dev "
        f"(skipped {skipped_unpriced:,} unpriced entries). Cache: {args.cache}"
    )
    print(
        f"Scanned {stats.texts_path}: total={stats.total_rows:,}, matched={stats.matched_rows:,}, "
        f"unmatched={stats.unmatched_rows:,}, unique_all={stats.unique_total:,}, "
        f"unique_unmatched={stats.unique_unmatched:,}"
    )
    print(
        f"Avg alert tokens: all={stats.avg_alert_tokens:.1f}, unmatched={stats.avg_unmatched_tokens:.1f} "
        f"({stats.token_method}) | System prompt ({stats.prompt_tag}): {stats.system_prompt_tokens:,} tok "
        f"({stats.system_prompt_chars:,} chars)"
    )

    interactive = (not args.no_interactive) and sys.stdin.isatty() and (
        args.model_a is None or args.model_b is None or args.arbiter is None
    )

    # Resolve scope
    scope = args.scope or ("full" if not interactive else "")
    if interactive and not scope:
        print("\nSelect dataset scope:")
        print(f"  [1] Full dataset unique templates ({stats.unique_total:,})")
        print(f"  [2] Unmatched-only unique templates ({stats.unique_unmatched:,})")
        print("  [3] Custom template count")
        sc = input("Scope [1]: ").strip()
        scope = {"2": "unmatched", "3": "custom"}.get(sc, "full")

    if scope == "unmatched":
        n_templates = stats.unique_unmatched
        avg_alert_tokens = stats.avg_unmatched_tokens
        scope_label = f"unmatched-only ({n_templates:,} templates)"
    elif scope == "custom":
        if args.count is None and not interactive:
            raise SystemExit("--scope custom needs --count when it can't ask")
        n_templates = args.count if args.count is not None else _prompt_int("Custom template count", stats.unique_unmatched, lo=1)
        avg_alert_tokens = stats.avg_alert_tokens
        scope_label = f"custom ({n_templates:,} templates)"
    else:
        n_templates = stats.unique_total
        avg_alert_tokens = stats.avg_alert_tokens
        scope_label = f"full dataset ({n_templates:,} templates)"

    disagree_pct = args.disagree_pct
    cache_hit_pct = args.cache_hit_pct
    out_tokens = args.out_tokens
    synth_calls = args.synth_calls
    synth_in_tokens = args.synth_in_tokens
    synth_out_tokens = args.synth_out_tokens

    if interactive:
        model_a = find_model_by_key(catalog, args.model_a) if args.model_a else pick_model_interactive("Annotator A", catalog)
        model_b = find_model_by_key(catalog, args.model_b) if args.model_b else pick_model_interactive("Annotator B", catalog)
        arbiter = find_model_by_key(catalog, args.arbiter) if args.arbiter else pick_model_interactive("Frontier Arbiter", catalog)
        if args.synth:
            synth = find_model_by_key(catalog, args.synth)
        else:
            synth_calls = _prompt_int("Optional pair/backfill synthesis calls (0 to skip)", synth_calls, lo=0)
            synth = pick_model_interactive("Pair / Backfill Synthesizer", catalog, allow_skip=True) if synth_calls > 0 else LOCAL_FREE
        disagree_pct = _prompt_float("Disagreement % routed to Arbiter", disagree_pct, 0.0, 100.0)
        cache_hit_pct = _prompt_float("System prompt cache hit %", cache_hit_pct, 0.0, 100.0)
        out_tokens = _prompt_int("Avg output tokens per annotator call", out_tokens, lo=1)
    else:
        model_a = find_model_by_key(catalog, args.model_a or LOCAL_FREE_KEY)
        model_b = find_model_by_key(catalog, args.model_b or LOCAL_FREE_KEY)
        arbiter = find_model_by_key(catalog, args.arbiter or LOCAL_FREE_KEY)
        synth = find_model_by_key(catalog, args.synth or LOCAL_FREE_KEY)

    while True:
        estimates = compute_all_estimates(
            stats, n_templates, avg_alert_tokens,
            model_a, model_b, arbiter, synth,
            disagree_pct, cache_hit_pct, out_tokens,
            synth_calls, synth_in_tokens, synth_out_tokens,
        )
        print_breakdown(estimates, stats, scope_label, disagree_pct, cache_hit_pct, out_tokens)

        if args.compare:
            print("=== Quick Arbiter Comparison (keeping A, B, and Synth fixed) ===")
            candidates = []
            for key in ("openai/gpt-4o-mini", "openai/gpt-4o", "anthropic/claude-haiku-4-5", "anthropic/claude-sonnet-5-6", "google/gemini-2.5-flash"):
                if any(m.key == key for m in catalog):
                    candidates.append(find_model_by_key(catalog, key))
            for cand in candidates:
                c_est = compute_all_estimates(
                    stats, n_templates, avg_alert_tokens,
                    model_a, model_b, cand, synth,
                    disagree_pct, cache_hit_pct, out_tokens,
                    synth_calls, synth_in_tokens, synth_out_tokens,
                )
                arb_e = c_est[2]
                gt = sum(e.total_cost for e in c_est)
                print(f"  {cand.key:<34}  arbiter={fmt_usd(arb_e.total_cost):>9}  grand_total={fmt_usd(gt):>9}")
            print()

        if not interactive:
            break

        action = input(
            "Swap a setting? [a]=Annotator A  [b]=Annotator B  [r]=Arbiter  [s]=Synth  "
            "[d]=Disagree%  [c]=Cache%  [q]=Quit [q]: "
        ).strip().lower()
        if action in ("", "q", "quit", "exit"):
            break
        elif action == "a":
            model_a = pick_model_interactive("Annotator A", catalog, current=model_a)
        elif action == "b":
            model_b = pick_model_interactive("Annotator B", catalog, current=model_b)
        elif action == "r":
            arbiter = pick_model_interactive("Frontier Arbiter", catalog, current=arbiter)
        elif action == "s":
            synth_calls = _prompt_int("Pair/backfill synthesis calls (0 to skip)", synth_calls, lo=0)
            synth = pick_model_interactive("Pair / Backfill Synthesizer", catalog, current=synth, allow_skip=True) if synth_calls > 0 else LOCAL_FREE
        elif action == "d":
            disagree_pct = _prompt_float("Disagreement % routed to Arbiter", disagree_pct, 0.0, 100.0)
        elif action == "c":
            cache_hit_pct = _prompt_float("System prompt cache hit %", cache_hit_pct, 0.0, 100.0)


if __name__ == "__main__":
    main()
