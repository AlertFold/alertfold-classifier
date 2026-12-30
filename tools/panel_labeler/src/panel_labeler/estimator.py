"""Live models.dev/api.json cost estimator (flat & nested cost schemas, cache_read, local/free)."""

from __future__ import annotations

import json
import math
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from panel_labeler.config import LabelerConfig

MODELS_DEV_URL = "https://models.dev/api.json"
DEFAULT_MODELS_CACHE = Path.home() / ".cache/panel-labeler/models_dev_api.json"
CACHE_TTL_SECS = 86400


@dataclass(frozen=True)
class ModelCost:
    input_per_m: float
    output_per_m: float
    cache_read_per_m: float | None = None


@dataclass(frozen=True)
class EstimateRow:
    role: str
    pricing_id: str
    calls: int
    uncached_input_tokens: int
    cached_input_tokens: int
    output_tokens: int
    total_usd: float | None  # None when unpriced (never silently treated as $0.00)


def load_models_dev(cache_path: Path = DEFAULT_MODELS_CACHE, refresh: bool = False) -> dict[str, Any]:
    fresh = (
        cache_path.exists()
        and not refresh
        and (time.time() - cache_path.stat().st_mtime) < CACHE_TTL_SECS
    )
    if fresh:
        return json.loads(cache_path.read_text(encoding="utf-8"))
    req = urllib.request.Request(MODELS_DEV_URL, headers={"User-Agent": "panel-labeler/0.1"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        raw = resp.read().decode("utf-8")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(cache_path.suffix + ".tmp")
    tmp.write_text(raw, encoding="utf-8")
    tmp.replace(cache_path)
    return json.loads(raw)


def _to_price(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)) and math.isfinite(float(val)) and float(val) >= 0.0:
        return float(val)
    return None


def parse_cost_entry(cost: Any) -> ModelCost | None:
    """Parse flat or nested `cost.text` schema. Returns None when input/output price is missing."""
    if not isinstance(cost, dict):
        return None
    if isinstance(cost.get("text"), dict):
        in_blk = cost["text"].get("input")
        out_blk = cost["text"].get("output")
        ip = _to_price(in_blk.get("price")) if isinstance(in_blk, dict) else _to_price(in_blk)
        op = _to_price(out_blk.get("price")) if isinstance(out_blk, dict) else _to_price(out_blk)
        cp = (
            _to_price(in_blk["cache"].get("read"))
            if isinstance(in_blk, dict) and isinstance(in_blk.get("cache"), dict)
            else None
        )
    else:
        ip = _to_price(cost.get("input"))
        op = _to_price(cost.get("output"))
        cp = _to_price(cost.get("cache_read"))
    if ip is None or op is None:
        return None
    return ModelCost(input_per_m=ip, output_per_m=op, cache_read_per_m=cp)


def lookup_price(catalog: dict[str, Any], pricing_id: str) -> ModelCost | None:
    norm = pricing_id.strip().lower()
    if norm in ("local", "free", "local/free"):
        return ModelCost(input_per_m=0.0, output_per_m=0.0, cache_read_per_m=0.0)
    if "/" not in pricing_id:
        return None
    provider, model_id = pricing_id.split("/", 1)
    mdata = ((catalog.get(provider) or {}).get("models") or {}).get(model_id)
    if not isinstance(mdata, dict):
        return None
    return parse_cost_entry(mdata.get("cost"))


def estimate_panel_cost(
    cfg: LabelerConfig,
    texts: list[str],
    catalog: dict[str, Any],
    *,
    disagree_pct: float = 15.0,
    cache_hit_pct: float = 90.0,
    out_tokens: int = 120,
) -> tuple[list[EstimateRow], float, int, float]:
    sys_prompt = cfg.task.resolved_system_prompt(cfg.config_dir)
    sys_tok = max(1, math.ceil(len(sys_prompt) / 4.0))
    avg_user_tok = sum(max(1, math.ceil(len(t) / 4.0)) for t in texts) / max(len(texts), 1)

    rows: list[EstimateRow] = []
    grand = 0.0
    entries: list[tuple[str, bool]] = [(n, False) for n in cfg.panel.annotators]
    if cfg.panel.arbiter:
        entries.append((cfg.panel.arbiter, True))

    for name, is_arb in entries:
        acfg = cfg.annotators[name]
        calls = int(round(len(texts) * (disagree_pct / 100.0))) if is_arb else len(texts)
        pid = acfg.pricing_id or acfg.model
        price = lookup_price(catalog, pid)
        role = f"{name} (arb)" if is_arb else name
        if price is None:
            rows.append(EstimateRow(role, pid, calls, 0, 0, 0, None))
            continue

        hit = (cache_hit_pct / 100.0) if price.cache_read_per_m is not None else 0.0
        cached_in = int(round(calls * sys_tok * hit))
        uncached_in = int(round(calls * (sys_tok * (1.0 - hit) + avg_user_tok + (250.0 if is_arb else 20.0))))
        out_tok = int(round(calls * (out_tokens + (40 if is_arb else 0))))
        usd = (
            uncached_in * price.input_per_m
            + cached_in * (price.cache_read_per_m or 0.0)
            + out_tok * price.output_per_m
        ) / 1_000_000.0
        grand += usd
        rows.append(EstimateRow(role, pid, calls, uncached_in, cached_in, out_tok, usd))

    return rows, grand, sys_tok, avg_user_tok
