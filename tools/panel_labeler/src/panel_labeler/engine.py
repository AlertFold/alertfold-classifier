"""Resilient async execution engine with per-annotator concurrency, RPM limiting, retries, and SIGINT/SIGTERM."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import random
import signal
import sys
import time
from pathlib import Path
from typing import Any

from panel_labeler.adapters import BaseAdapter, build_adapter
from panel_labeler.adapters.base import AdapterError, AnnotatorResult
from panel_labeler.aggregator import AggregationOutcome, aggregate_votes, format_arbiter_prompt
from panel_labeler.cache import JsonlCache, resolve_item_hash, resolve_item_text
from panel_labeler.config import LabelerConfig


async def _sleep_unless_stopped(stop: asyncio.Event, delay: float) -> None:
    with contextlib.suppress(asyncio.TimeoutError):
        await asyncio.wait_for(stop.wait(), timeout=delay)


def request_fingerprint(system_prompt: str, user_prompt: str, schema: dict[str, Any], model: str) -> str:
    """Identify what was asked: a cached answer is only valid for the same request."""
    payload = json.dumps([system_prompt, user_prompt, schema, model], ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


def render_user(cfg: LabelerConfig, item: dict[str, Any]) -> str:
    text = resolve_item_text(item)
    return cfg.task.user_template.format(text=text, **{k: v for k, v in item.items() if k != "text"})


def cached_proposals(
    cfg: LabelerConfig, item: dict[str, Any], item_hash: str, cache: JsonlCache
) -> dict[str, AnnotatorResult]:
    """The panel's cached answers to the request this item makes now.

    As in the engine, entries from before fingerprints existed count too.
    """
    system_prompt = cfg.task.resolved_system_prompt(cfg.config_dir)
    schema = cfg.task.resolved_schema(include_arbiter_fields=False)
    user_prompt = render_user(cfg, item)
    proposals: dict[str, AnnotatorResult] = {}
    for name in cfg.panel.annotators:
        rec = cache.get_record(item_hash, name, cfg.task.prompt_tag)
        if rec is None:
            continue
        asked = request_fingerprint(system_prompt, user_prompt, schema, cfg.annotators[name].model)
        if rec.get("fingerprint") in (None, asked):
            proposals[name] = AnnotatorResult.model_validate(rec["result"])
    return proposals


class _RateLimiter:
    """Simple async min-interval RPM limiter."""

    def __init__(self, rpm: float | None) -> None:
        self._interval = (60.0 / rpm) if (rpm and rpm > 0) else 0.0
        self._lock = asyncio.Lock()
        self._next_at = 0.0

    async def acquire(self, stop: asyncio.Event) -> bool:
        """Wait for the next slot; False when `stop` was set first."""
        if self._interval <= 0.0:
            return not stop.is_set()
        async with self._lock:
            now = time.monotonic()
            if now < self._next_at:
                await _sleep_unless_stopped(stop, self._next_at - now)
                now = time.monotonic()
            if stop.is_set():
                return False
            self._next_at = now + self._interval
            return True


class PanelEngine:
    def __init__(
        self,
        cfg: LabelerConfig,
        cache: JsonlCache,
        *,
        adapters: dict[str, BaseAdapter] | None = None,
    ) -> None:
        self.cfg = cfg
        self.cache = cache
        self.system_prompt = cfg.task.resolved_system_prompt(cfg.config_dir)
        self.label_schema = cfg.task.resolved_schema(include_arbiter_fields=False)
        self.arbiter_schema = cfg.task.resolved_schema(include_arbiter_fields=True)
        self.arbiter_tag = cfg.arbiter_tag

        needed = list(dict.fromkeys([*cfg.panel.annotators, *([cfg.panel.arbiter] if cfg.panel.arbiter else [])]))
        self.adapters: dict[str, BaseAdapter] = adapters or {
            name: build_adapter(name, cfg.annotators[name], cfg.task) for name in needed
        }
        self._sems = {name: asyncio.Semaphore(cfg.annotators[name].parallel) for name in needed}
        self._limiters = {name: _RateLimiter(cfg.annotators[name].rpm_limit) for name in needed}
        self._stop = asyncio.Event()
        self._in_flight: dict[tuple[str, str, str], asyncio.Lock] = {}
        self.stats: dict[str, int] = {
            "items": 0,
            "api_calls": 0,
            "cache_hits": 0,
            "cache_stale": 0,
            "errors": 0,
            "consensus": 0,
            "arbitrated": 0,
            "splits_unresolved": 0,
            "dropped": 0,
        }

    def request_stop(self) -> None:
        self._stop.set()

    @property
    def stopped(self) -> bool:
        return self._stop.is_set()

    def _render_user(self, item: dict[str, Any]) -> str:
        return render_user(self.cfg, item)

    def _cached(
        self, item_hash: str, name: str, prompt_tag: str, fingerprint: str, proposers: list[str]
    ) -> AnnotatorResult | None:
        """Return the cached answer to this same request.

        Entries written before fingerprints existed are kept, so an old cache is not bought again.
        The exception is an arbitration older than a proposal it should have judged.
        """
        rec = self.cache.get_record(item_hash, name, prompt_tag)
        if rec is None:
            return None
        stored = rec.get("fingerprint")
        if stored is None:
            proposals = (self.cache.get_record(item_hash, p, self.cfg.task.prompt_tag) for p in proposers)
            newest = max((str(p.get("created_at", "")) for p in proposals if p is not None), default="")
            valid = str(rec.get("created_at", "")) >= newest
        else:
            valid = stored == fingerprint
        return AnnotatorResult.model_validate(rec["result"]) if valid else None

    async def _call_one(
        self,
        name: str,
        item_hash: str,
        user_prompt: str,
        *,
        is_arbiter: bool = False,
        proposers: list[str] | None = None,
    ) -> AnnotatorResult | None:
        prompt_tag = self.arbiter_tag if is_arbiter else self.cfg.task.prompt_tag
        schema = self.arbiter_schema if is_arbiter else self.label_schema
        fingerprint = request_fingerprint(
            self.system_prompt, user_prompt, schema, self.cfg.annotators[name].model
        )
        # Identical items wait for each other here, so only the first one is paid for.
        async with self._in_flight.setdefault((item_hash, name, prompt_tag), asyncio.Lock()):
            cached = self._cached(item_hash, name, prompt_tag, fingerprint, proposers or [])
            if cached is not None:
                self.stats["cache_hits"] += 1
                return cached
            if self.stopped:
                return None
            if self.cache.has(item_hash, name, prompt_tag):
                self.stats["cache_stale"] += 1
            return await self._request(
                name, item_hash, user_prompt, schema, prompt_tag, fingerprint, is_arbiter=is_arbiter
            )

    async def _request(
        self,
        name: str,
        item_hash: str,
        user_prompt: str,
        schema: dict[str, Any],
        prompt_tag: str,
        fingerprint: str,
        *,
        is_arbiter: bool,
    ) -> AnnotatorResult | None:
        adapter = self.adapters[name]
        acfg = self.cfg.annotators[name]
        sem = self._sems[name]
        limiter = self._limiters[name]

        async with sem:
            last_err: Exception | None = None
            for attempt in range(acfg.retries + 1):
                if not await limiter.acquire(self._stop):
                    return None
                self.stats["api_calls"] += 1
                try:
                    res = await adapter.label(
                        self.system_prompt, user_prompt, schema, is_arbiter=is_arbiter
                    )
                    raw = res.raw_response if isinstance(res.raw_response, dict) else {}
                    raw_usage = raw.get("usage") if isinstance(raw.get("usage"), dict) else {}
                    cost_usd = raw_usage.get("cost")
                    meta_extra: dict[str, Any] = {
                        "adapter": acfg.adapter,
                        "model": acfg.model,
                    }
                    if raw.get("model"):
                        meta_extra["model_served"] = str(raw["model"])
                    if raw.get("provider"):
                        meta_extra["provider_served"] = str(raw["provider"])
                    if acfg.extra_body.get("provider"):
                        meta_extra["provider_pin"] = acfg.extra_body["provider"]
                    if isinstance(cost_usd, (int, float)):
                        meta_extra["cost_usd"] = float(cost_usd)
                    self.cache.put(
                        item_hash,
                        name,
                        prompt_tag,
                        res,
                        is_arbiter=is_arbiter,
                        extra=meta_extra,
                        fingerprint=fingerprint,
                    )
                    return res
                except AdapterError as exc:
                    last_err = exc
                    if not exc.retryable or attempt >= acfg.retries:
                        break
                    delay = min(30.0, (2.0**attempt) + random.uniform(0.0, 0.5))
                    await _sleep_unless_stopped(self._stop, delay)
                except Exception as exc:
                    last_err = exc
                    if attempt >= acfg.retries:
                        break
                    delay = min(30.0, (2.0**attempt) + random.uniform(0.0, 0.5))
                    await _sleep_unless_stopped(self._stop, delay)

            self.stats["errors"] += 1
            print(f"WARN: [{name}] failed on {item_hash}: {last_err}", file=sys.stderr)
            return None

    async def process_item(self, item: dict[str, Any]) -> tuple[dict[str, Any], AggregationOutcome, AnnotatorResult | None]:
        raw_text = resolve_item_text(item)
        i_hash = resolve_item_hash(item)
        user_prompt = self._render_user(item)

        names = self.cfg.panel.annotators
        raw_results = await asyncio.gather(
            *(self._call_one(n, i_hash, user_prompt, is_arbiter=False) for n in names)
        )
        proposals = {n: r for n, r in zip(names, raw_results) if r is not None}
        weights = {n: self.cfg.annotators[n].weight for n in names}

        human_pair = self.cache.get_human(i_hash, self.cfg.task.prompt_tag)
        human_override = human_pair[1] if human_pair is not None else None
        outcome = aggregate_votes(
            proposals,
            weights,
            self.cfg.task.choices,
            self.cfg.panel,
            human_override=human_override,
        )
        arb_res: AnnotatorResult | None = None

        if outcome.needs_arbiter and self.cfg.panel.arbiter and not self.stopped:
            arb_prompt = format_arbiter_prompt(user_prompt, proposals)
            arb_res = await self._call_one(
                self.cfg.panel.arbiter, i_hash, arb_prompt, is_arbiter=True, proposers=list(proposals)
            )

        return (
            {"item_hash": i_hash, "text": raw_text, **{k: v for k, v in item.items() if k not in ("text", "item_hash")}},
            outcome,
            arb_res,
        )

    async def run(
        self,
        items: list[dict[str, Any]],
        *,
        out_consensus: Path | None = None,
        out_splits: Path | None = None,
        out_all: Path | None = None,
        progress_every: int = 50,
    ) -> dict[str, int]:
        loop = asyncio.get_running_loop()
        prev_handlers: dict[int, Any] = {}
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                prev_handlers[sig] = signal.getsignal(sig)
                loop.add_signal_handler(sig, self.request_stop)
            except (NotImplementedError, RuntimeError):
                pass

        consensus_rows: list[dict[str, Any]] = []
        split_rows: list[dict[str, Any]] = []
        all_rows: list[dict[str, Any]] = []
        t0 = time.monotonic()

        try:
            # Schedule items concurrently; per-annotator semaphores enforce exact concurrency caps.
            tasks = [asyncio.create_task(self.process_item(it)) for it in items]
            done = 0
            for fut in asyncio.as_completed(tasks):
                meta, outcome, arb_res = await fut
                done += 1
                self.stats["items"] += 1

                proposals_compact = {
                    k: v.model_dump(exclude={"raw_response"})
                    for k, v in outcome.proposals.items()
                }
                arb_compact = arb_res.model_dump(exclude={"raw_response"}) if arb_res is not None else None
                final_label = outcome.winning_label
                final_secondary = outcome.secondary
                final_source = outcome.reason

                if outcome.status == "consensus" and outcome.winning_label is not None:
                    self.stats["consensus"] += 1
                    consensus_rows.append(
                        {
                            **meta,
                            "label": outcome.winning_label,
                            "secondary": outcome.secondary,
                            "soft_probs": outcome.soft_probs,
                            "consensus_ratio": outcome.consensus_ratio,
                            "vote_counts": outcome.vote_counts,
                            "label_source": outcome.reason,
                        }
                    )
                elif arb_res is not None:
                    self.stats["arbitrated"] += 1
                    final_label = None if arb_res.drop_item else arb_res.label
                    final_secondary = None if arb_res.drop_item else arb_res.secondary
                    final_source = "dropped" if arb_res.drop_item else f"arbiter:{self.cfg.panel.arbiter}"
                    if arb_res.drop_item:
                        self.stats["dropped"] += 1
                    else:
                        consensus_rows.append(
                            {
                                **meta,
                                "label": arb_res.label,
                                "secondary": arb_res.secondary,
                                # A training target, as with human reviews: not the rejected label.
                                "soft_probs": {arb_res.label: 1.0},
                                "consensus_ratio": outcome.consensus_ratio,
                                "vote_counts": outcome.vote_counts,
                                "winning_annotator": arb_res.winning_annotator,
                                "label_source": final_source,
                            }
                        )
                    split_rows.append(
                        {
                            **meta,
                            "reason": outcome.reason,
                            "vote_counts": outcome.vote_counts,
                            "proposals": proposals_compact,
                            "arbiter": arb_compact,
                        }
                    )
                else:
                    self.stats["splits_unresolved"] += 1
                    final_source = "unresolved_split"
                    split_rows.append(
                        {
                            **meta,
                            "reason": outcome.reason,
                            "vote_counts": outcome.vote_counts,
                            "proposals": proposals_compact,
                            "arbiter": None,
                        }
                    )

                if out_all is not None:
                    all_rows.append(
                        {
                            **meta,
                            "label": final_label,
                            "secondary": final_secondary,
                            "label_source": final_source,
                            "status": outcome.status,
                            "consensus_ratio": outcome.consensus_ratio,
                            "vote_counts": outcome.vote_counts,
                            "weighted_votes": outcome.weighted_votes,
                            "soft_probs": outcome.soft_probs,
                            "proposals": proposals_compact,
                            "arbiter": arb_compact,
                        }
                    )

                if progress_every and (done % progress_every == 0 or done == len(items)):
                    rate = done / max(time.monotonic() - t0, 1e-6)
                    print(
                        f"Progress: {done}/{len(items)} | {rate:.2f}/s | "
                        f"consensus={self.stats['consensus']} arb={self.stats['arbitrated']} "
                        f"err={self.stats['errors']} cache_hits={self.stats['cache_hits']}",
                        flush=True,
                    )
                if self.stopped:
                    for pending in tasks:
                        if not pending.done():
                            pending.cancel()
                    # Let cancelled calls clean up (the CLI adapter stops its subprocess).
                    await asyncio.gather(*tasks, return_exceptions=True)
                    break
        finally:
            for sig in prev_handlers:
                try:
                    loop.remove_signal_handler(sig)
                except (NotImplementedError, RuntimeError):
                    pass

            if out_consensus is not None:
                _atomic_write_jsonl(out_consensus, consensus_rows)
            if out_splits is not None:
                _atomic_write_jsonl(out_splits, split_rows)
            if out_all is not None:
                _atomic_write_jsonl(out_all, all_rows)

        return dict(self.stats)


def _atomic_write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)
