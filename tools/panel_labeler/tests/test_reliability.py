"""Regressions: cache identity and durability, shutdown, subprocess cleanup and exit status."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from panel_labeler.adapters import build_adapter, cli_tool
from panel_labeler.adapters.base import (
    AdapterError,
    AnnotatorResult,
    BaseAdapter,
    extract_choice_logprobs,
    parse_label_json,
    strip_fenced_json,
)
from panel_labeler.aggregator import aggregate_votes
from panel_labeler.cache import JsonlCache
from panel_labeler.cli import main as cli_main
from panel_labeler.config import AnnotatorConfig, LabelerConfig, PanelConfig, TaskConfig
from panel_labeler.engine import PanelEngine
from panel_labeler.review import build_review_queue
from panel_labeler.sample import summarize_actual_usage_and_cost

LOCAL = "http://127.0.0.1:1"


class _Fake(BaseAdapter):
    def __init__(self, name: str, cfg: LabelerConfig, answer: str | None) -> None:
        super().__init__(name, cfg.annotators[name], cfg.task)
        self.answer = answer
        self.prompts: list[str] = []

    async def label(self, system_prompt: str, user_prompt: str, schema: dict[str, Any], *, is_arbiter: bool = False) -> AnnotatorResult:
        self.prompts.append(user_prompt)
        await asyncio.sleep(0.01)
        if self.answer is None:
            raise AdapterError("no answer")
        return AnnotatorResult(label=self.answer)


def _setup(answers: dict[str, str | None], *, arbiter: str | None = None, **annotator: Any) -> tuple[LabelerConfig, dict[str, _Fake]]:
    cfg = LabelerConfig(
        task=TaskConfig(choices=["A", "B", "C"], prompt_tag="t"),
        annotators={n: AnnotatorConfig(adapter="decider", model=n, base_url=LOCAL, retries=0, **annotator) for n in answers},
        panel=PanelConfig(annotators=[n for n in answers if n != arbiter], arbiter=arbiter),
    )
    return cfg, {n: _Fake(n, cfg, a) for n, a in answers.items()}


def _run(cfg: LabelerConfig, fakes: dict[str, _Fake], path: Path, items: list[dict[str, Any]]) -> dict[str, int]:
    engine = PanelEngine(cfg, JsonlCache(path), adapters=dict(fakes))
    return asyncio.run(engine.run(items, progress_every=0))


def _strip_fingerprints(path: Path) -> None:
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for row in rows:
        row.pop("fingerprint", None)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


@pytest.mark.parametrize("legacy", [False, True])
def test_arbitration_is_asked_again_when_a_proposal_arrives_late(tmp_path: Path, legacy: bool) -> None:
    path, items = tmp_path / "c.jsonl", [{"text": "x"}]
    cfg, fakes = _setup({"a": "A", "b": "B", "c": None, "arb": "A"}, arbiter="arb")
    assert _run(cfg, fakes, path, items)["errors"] == 1
    if legacy:
        _strip_fingerprints(path)

    fakes["c"].answer = "C"
    stats = _run(cfg, fakes, path, items)
    assert len(fakes["arb"].prompts) == 2 and "[c]" in fakes["arb"].prompts[1]
    assert (len(fakes["a"].prompts), stats["cache_hits"], stats["cache_stale"]) == (1, 2, 1)


def test_cache_without_fingerprints_is_reused(tmp_path: Path) -> None:
    path, items = tmp_path / "c.jsonl", [{"text": "x"}]
    cfg, fakes = _setup({"a": "A", "b": "B", "arb": "A"}, arbiter="arb")
    _run(cfg, fakes, path, items)
    _strip_fingerprints(path)
    stats = _run(cfg, fakes, path, items)
    assert stats["api_calls"] == 0 and stats["cache_hits"] == 3


def test_changed_prompt_is_asked_again(tmp_path: Path) -> None:
    path = tmp_path / "c.jsonl"
    cfg, fakes = _setup({"a": "A"})
    cfg.task.user_template = "{source}: {text}"
    _run(cfg, fakes, path, [{"text": "x", "source": "one"}])
    assert _run(cfg, fakes, path, [{"text": "x", "source": "two"}])["api_calls"] == 1


def test_identical_items_share_one_request(tmp_path: Path) -> None:
    cfg, fakes = _setup({"a": "A"})
    stats = _run(cfg, fakes, tmp_path / "c.jsonl", [{"text": "x"}, {"text": "x"}])
    assert stats["api_calls"] == 1 and stats["cache_hits"] == 1


def test_stop_interrupts_the_rate_limit_wait(tmp_path: Path) -> None:
    cfg, fakes = _setup({"a": "A"}, rpm_limit=0.1)

    async def scenario() -> None:
        engine = PanelEngine(cfg, JsonlCache(tmp_path / "c.jsonl"), adapters=dict(fakes))
        first = await engine._call_one("a", "h1", "x")
        waiting = asyncio.create_task(engine._call_one("a", "h2", "y"))
        await asyncio.sleep(0.05)
        engine.request_stop()
        assert first is not None and await asyncio.wait_for(waiting, 2) is None

    asyncio.run(scenario())
    assert len(fakes["a"].prompts) == 1


@pytest.mark.parametrize("tail", ['{"item_hash": "bro', None])
def test_append_after_unterminated_tail(tmp_path: Path, tail: str | None) -> None:
    path = tmp_path / "c.jsonl"
    cache = JsonlCache(path)
    cache.put("h1", "a", "t", AnnotatorResult(label="A"))
    # Either a cut record, or a complete one that only lost its newline.
    path.write_text(path.read_text() + tail if tail else path.read_text().rstrip("\n"))
    cache.put("h2", "a", "t", AnnotatorResult(label="B"))
    assert {r["item_hash"] for r in JsonlCache(path).all_entries()} == {"h1", "h2"}

    path.write_text(path.read_text() + '{"cut')
    cache.delete("h2", "a", "t")
    assert {r["item_hash"] for r in JsonlCache(path).all_entries()} == {"h1"}


def test_human_index_follows_undo_and_reload(tmp_path: Path) -> None:
    path = tmp_path / "c.jsonl"
    cache = JsonlCache(path)
    cache.put("h", "human:x", "t", AnnotatorResult(label="A"))
    cache.put("h", "human:y", "t", AnnotatorResult(label="B"))
    for c in (cache, JsonlCache(path)):
        found = c.get_human("h", "t")
        assert found is not None and found[0] == "human:y"
    cache.delete("h", "human:y", "t")
    for c in (cache, JsonlCache(path)):
        found = c.get_human("h", "t")
        assert found is not None and found[0] == "human:x"


def test_disabled_human_override_without_votes() -> None:
    panel = PanelConfig(annotators=["a"], human_overrides=False)
    out = aggregate_votes({}, {}, ["A", "B"], panel, human_override=AnnotatorResult(label="A"))
    assert out.status == "no_votes"


def test_response_parsing() -> None:
    assert strip_fenced_json('```json\n[1]  \n```') == "[1]"
    assert parse_label_json('{"label":"A","drop_item":"false"}', ["A", "B"]).drop_item is False
    assert parse_label_json('{"label":"A","drop_item":true}', ["A", "B"]).drop_item is True
    with pytest.raises(AdapterError, match="drop_item"):
        parse_label_json('{"label":"A","drop_item":"maybe"}', ["A", "B"])

    top = [{"token": "no", "logprob": -0.1}, {"token": "down", "logprob": -2.0}, {"token": "", "logprob": -1.0}]
    content = [{"token": '{"label":"'}, {"token": "no", "top_logprobs": top}]
    probs = extract_choice_logprobs(content, ["no-data", "down"])
    assert probs is not None and probs["no-data"] > probs["down"] > 0


@pytest.mark.parametrize("cancel", [False, True])
async def test_cli_stops_descendants(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cancel: bool) -> None:
    monkeypatch.setattr(cli_tool, "KILL_GRACE_S", 1.0)
    pid_file = tmp_path / "pid"
    script = tmp_path / "wrapper.py"
    script.write_text(
        "import subprocess, sys, pathlib\n"
        "p = subprocess.Popen(['sleep', '60'])\n"
        "pathlib.Path(sys.argv[1]).write_text(str(p.pid))\n"
        "p.wait()\n"
    )
    cfg = AnnotatorConfig(adapter="cli", model="m", cmd=[sys.executable, str(script), str(pid_file)], timeout_s=60 if cancel else 1.5)
    task = TaskConfig(choices=["A", "B"])
    call = asyncio.create_task(build_adapter("w", cfg, task).label("s", "u", {}))
    start = time.monotonic()
    while not (pid_file.exists() and pid_file.read_text()):
        assert time.monotonic() - start < 10
        await asyncio.sleep(0.02)
    child = int(pid_file.read_text())
    if cancel:
        call.cancel()
    with pytest.raises(asyncio.CancelledError if cancel else AdapterError):
        await asyncio.wait_for(call, 10)
    for _ in range(100):
        try:
            os.kill(child, 0)
        except ProcessLookupError:
            return
        await asyncio.sleep(0.02)
    pytest.fail("the descendant is still alive")


def test_sample_usage_counts_only_this_sample(tmp_path: Path) -> None:
    cfg, _ = _setup({"a": "A"})
    cfg.annotators["a"].pricing_id = "p/m"
    cache = JsonlCache(tmp_path / "c.jsonl")
    res = AnnotatorResult(label="A", usage={"prompt_tokens": 2000, "cached_tokens": 1500})
    for item, name, tag in (("h1", "a", "t"), ("h2", "a", "t"), ("h1", "a", "old"), ("h1", "gone", "t")):
        cache.put(item, name, tag, res)

    def cost(**price: float) -> float:
        catalog = {"p": {"models": {"m": {"cost": {"input": 1.0, "output": 1.0, **price}}}}}
        rows, total = summarize_actual_usage_and_cost(cfg, cache, catalog, item_hashes={"h1"})
        assert [(r["annotator"], r["n"]) for r in rows] == [("a", 1)]
        return total

    assert cost() == pytest.approx(0.002)
    assert cost(cache_read=0.0) == pytest.approx(0.0005)


def _cli(*argv: str) -> int:
    with pytest.raises(SystemExit) as exc:
        cli_main(list(argv))
    return exc.value.code


def test_cli_exit_status_review_panel_and_stats(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    config, items, path = tmp_path / "c.toml", tmp_path / "i.jsonl", tmp_path / "cache.jsonl"
    config.write_text(
        '[task]\nchoices = ["A", "B"]\nprompt_tag = "v2"\n[panel]\nannotators = ["a"]\n'
        + "".join(f'[annotators.{n}]\nadapter = "decider"\nmodel = "{n}"\nbase_url = "{LOCAL}"\nretries = 0\n' for n in "abc")
    )
    items.write_text('{"item_hash": "h", "text": "x"}\n')
    common = ("--config", str(config), "--input", str(items), "--cache", str(path))
    assert _cli("run", *common) == 1
    assert _cli("run", *common, "--max-errors", "1") == 0

    cache = JsonlCache(path)
    for name, tag, label in (("b", "v1", "A"), ("c", "v1", "A"), ("b", "v2", "B"), ("c", "v2", "B"), ("a", "v1", "A")):
        cache.put("h", name, tag, AnnotatorResult(label=label))
    cache.put("h", "c", "v2", AnnotatorResult(label="A"))
    out = tmp_path / "r.csv"
    export = ("export-review", *common, "--out", str(out), "--filter", "splits")
    assert _cli(*export) == 0 and len(out.read_text().splitlines()) == 1
    assert _cli(*export, "--annotators", "b,c") == 0 and len(out.read_text().splitlines()) == 2
    monkeypatch.setenv("PANEL_ANNOTATORS", "b,c")
    assert _cli(*export) == 0 and len(out.read_text().splitlines()) == 2

    capsys.readouterr()
    assert _cli("stats", "--cache", str(path)) == 0
    matrix = capsys.readouterr().out.split("Matrix ===")[1]
    # b and c agree under v1 and differ under v2.
    assert "50.0%" in matrix


def test_review_queue_leaves_out_answers_to_an_older_prompt(tmp_path: Path) -> None:
    path, items = tmp_path / "c.jsonl", [{"text": "x"}]
    cfg, fakes = _setup({"a": "A", "b": "A"})
    _run(cfg, fakes, path, items)
    cfg.task.user_template = "New wording: {text}"
    fakes["a"].answer, fakes["b"].answer = "B", None
    _run(cfg, fakes, path, items)
    assert build_review_queue(cfg, items, JsonlCache(path), filter_mode="splits") == []
    _strip_fingerprints(path)
    assert len(build_review_queue(cfg, items, JsonlCache(path), filter_mode="splits")) == 1


def test_arbitrated_rows_teach_the_arbiters_label_and_keep_their_source(tmp_path: Path) -> None:
    cfg, fakes = _setup({"a": "A", "b": "B", "arb": "A"}, arbiter="arb")
    out = tmp_path / "out.jsonl"
    engine = PanelEngine(cfg, JsonlCache(tmp_path / "c.jsonl"), adapters=dict(fakes))
    items = [{"title": "Disk full", "summary": "on db1", "source": "zabbix"}, {"title": "Other"}]
    asyncio.run(engine.run(items, out_consensus=out, progress_every=0))
    rows = {r["text"]: r for r in map(json.loads, out.read_text().splitlines())}
    assert set(rows) == {"Disk full\non db1", "Other"}
    row = rows["Disk full\non db1"]
    assert (row["soft_probs"], row["source"], row["label_source"]) == ({"A": 1.0}, "zabbix", "arbiter:arb")


def test_the_secondary_label_needs_most_voters_of_the_winner() -> None:
    cfg, _ = _setup({n: "A" for n in "abcd"})

    def secondary(*votes: tuple[str, str | None]) -> str | None:
        results = {n: AnnotatorResult(label=lbl, secondary=sec) for n, (lbl, sec) in zip("abcd", votes)}
        return aggregate_votes(results, {}, cfg.task.choices, cfg.panel).secondary

    assert secondary(("A", None), ("A", None), ("A", None), ("B", "C")) is None
    assert secondary(("A", "C"), ("A", None), ("A", None), ("B", None)) is None
    assert secondary(("A", "C"), ("A", "C"), ("A", None), ("B", None)) == "C"
