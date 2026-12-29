"""Resilient async execution engine with per-annotator concurrency, RPM limiting, retries, and SIGINT/SIGTERM."""

from __future__ import annotations

import asyncio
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
from panel_labeler.cache import JsonlCache, compute_item_hash
from panel_labeler.config import LabelerConfig


class _RateLimiter:
    """Simple async min-interval RPM limiter."""

    def __init__(self, rpm: float | None) -> None:
        self._interval = (60.0 / rpm) if (rpm and rpm > 0) else 0.0
        self._lock = asyncio.Lock()
        self._next_at = 0.0

    async def acquire(self) -> None:
        if self._interval <= 0.0:
            return
        async with self._lock:
            now = time.monotonic()
            if now < self._next_at:
                await asyncio.sleep(self._next_at - now)
                now = time.monotonic()
            self._next_at = now + self._interval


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
        self.arbiter_tag = cfg.panel.arbiter_prompt_tag or f"{cfg.task.prompt_tag}:arbiter"

        needed = list(dict.fromkeys([*cfg.panel.annotators, *([cfg.panel.arbiter] if cfg.panel.arbiter else [])]))
        self.adapters: dict[str, BaseAdapter] = adapters or {
            name: build_adapter(name, cfg.annotators[name], cfg.task) for name in needed
        }
        self._sems = {name: asyncio.Semaphore(cfg.annotators[name].parallel) for name in needed}
        self._limiters = {name: _RateLimiter(cfg.annotators[name].rpm_limit) for name in needed}
        self._stop = False
        self.stats: dict[str, int] = {
            "items": 0,
            "api_calls": 0,
            "cache_hits": 0,
            "errors": 0,
            "consensus": 0,
            "arbitrated": 0,
            "splits_unresolved": 0,
            "dropped": 0,
        }

    def request_stop(self) -> None:
        self._stop = True

    def _render_user(self, item: dict[str, Any]) -> str:
        text = str(item.get("text") or item.get("masked_template") or item.get("raw_message") or "")
        return self.cfg.task.user_template.format(text=text, **{k: v for k, v in item.items() if k != "text"})

    async def _call_one(
        self,
        name: str,
        item_hash: str,
        user_prompt: str,
        *,
        is_arbiter: bool = False,
    ) -> AnnotatorResult | None:
        prompt_tag = self.arbiter_tag if is_arbiter else self.cfg.task.prompt_tag
        cached = self.cache.get(item_hash, name, prompt_tag)
        if cached is not None:
            self.stats["cache_hits"] += 1
            return cached

        if self._stop:
            return None

        adapter = self.adapters[name]
        acfg = self.cfg.annotators[name]
        schema = self.arbiter_schema if is_arbiter else self.label_schema
        sem = self._sems[name]
        limiter = self._limiters[name]

        async with sem:
            last_err: Exception | None = None
            for attempt in range(acfg.retries + 1):
                if self._stop:
                    return None
                await limiter.acquire()
                self.stats["api_calls"] += 1
                try:
                    res = await adapter.label(
                        self.system_prompt, user_prompt, schema, is_arbiter=is_arbiter
                    )
                    self.cache.put(item_hash, name, prompt_tag, res, is_arbiter=is_arbiter)
                    return res
                except AdapterError as exc:
                    last_err = exc
                    if not exc.retryable or attempt >= acfg.retries:
                        break
                    delay = min(30.0, (2.0**attempt) + random.uniform(0.0, 0.5))
                    await asyncio.sleep(delay)
                except Exception as exc:
                    last_err = exc
                    if attempt >= acfg.retries:
                        break
                    delay = min(30.0, (2.0**attempt) + random.uniform(0.0, 0.5))
                    await asyncio.sleep(delay)

            self.stats["errors"] += 1
            print(f"WARN: [{name}] failed on {item_hash}: {last_err}", file=sys.stderr)
            return None

    async def process_item(self, item: dict[str, Any]) -> tuple[dict[str, Any], AggregationOutcome, AnnotatorResult | None]:
        raw_text = str(item.get("text") or item.get("masked_template") or item.get("raw_message") or "")
        i_hash = str(item.get("item_hash") or item.get("template_hash") or compute_item_hash(raw_text))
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

        if outcome.needs_arbiter and self.cfg.panel.arbiter and not self._stop:
            arb_prompt = format_arbiter_prompt(user_prompt, proposals)
            arb_res = await self._call_one(self.cfg.panel.arbiter, i_hash, arb_prompt, is_arbiter=True)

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
        t0 = time.monotonic()

        try:
            # Schedule items concurrently; per-annotator semaphores enforce exact concurrency caps.
            tasks = [asyncio.create_task(self.process_item(it)) for it in items]
            done = 0
            for fut in asyncio.as_completed(tasks):
                meta, outcome, arb_res = await fut
                done += 1
                self.stats["items"] += 1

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
                            "source": outcome.reason,
                        }
                    )
                elif arb_res is not None:
                    self.stats["arbitrated"] += 1
                    if arb_res.drop_item:
                        self.stats["dropped"] += 1
                    else:
                        consensus_rows.append(
                            {
                                **meta,
                                "label": arb_res.label,
                                "secondary": arb_res.secondary,
                                "soft_probs": outcome.soft_probs,
                                "consensus_ratio": outcome.consensus_ratio,
                                "vote_counts": outcome.vote_counts,
                                "winning_annotator": arb_res.winning_annotator,
                                "source": f"arbiter:{self.cfg.panel.arbiter}",
                            }
                        )
                    split_rows.append(
                        {
                            **meta,
                            "reason": outcome.reason,
                            "vote_counts": outcome.vote_counts,
                            "proposals": {k: v.model_dump(exclude={"raw_response"}) for k, v in outcome.proposals.items()},
                            "arbiter": arb_res.model_dump(exclude={"raw_response"}),
                        }
                    )
                else:
                    self.stats["splits_unresolved"] += 1
                    split_rows.append(
                        {
                            **meta,
                            "reason": outcome.reason,
                            "vote_counts": outcome.vote_counts,
                            "proposals": {k: v.model_dump(exclude={"raw_response"}) for k, v in outcome.proposals.items()},
                            "arbiter": None,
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
                if self._stop:
                    for pending in tasks:
                        if not pending.done():
                            pending.cancel()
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

        return dict(self.stats)


def _atomic_write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)
