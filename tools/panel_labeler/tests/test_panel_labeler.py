from __future__ import annotations

import json
import os
import stat
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest

from panel_labeler.adapters import build_adapter
from panel_labeler.adapters.base import AnnotatorResult
from panel_labeler.adapters.cli_tool import parse_cli_stdout
from panel_labeler.adapters.gemini_native import to_gemini_schema
from panel_labeler.aggregator import aggregate_votes, blend_soft_probs
from panel_labeler.cache import JsonlCache, compute_item_hash, import_run_labeling_cache
from panel_labeler.cli import main as cli_main
from panel_labeler.config import AnnotatorConfig, LabelerConfig, PanelConfig, TaskConfig, load_config
from panel_labeler.engine import PanelEngine
from panel_labeler.estimator import estimate_panel_cost, parse_cost_entry


class _MockServer:
    """Thread-backed local HTTP server recording incoming requests."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                parent.requests.append({"path": self.path, "headers": dict(self.headers), "body": body})

                if self.path.endswith("/chat/completions"):
                    payload = {
                        "choices": [
                            {
                                "message": {
                                    "content": json.dumps(
                                        {
                                            "rationale": "Service returned 503.",
                                            "label": "outage",
                                            "confidence": "high",
                                        }
                                    )
                                },
                                "logprobs": {
                                    "content": [
                                        {"token": '{"rationale":"x","label":"', "top_logprobs": []},
                                        {
                                            "token": "outage",
                                            "top_logprobs": [
                                                {"token": "outage", "logprob": -0.2},
                                                {"token": "degradation", "logprob": -1.7},
                                            ],
                                        },
                                    ]
                                },
                            }
                        ],
                        "usage": {"prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70},
                    }
                elif ":generateContent" in self.path:
                    payload = {
                        "candidates": [
                            {
                                "content": {
                                    "parts": [
                                        {
                                            "text": json.dumps(
                                                {
                                                    "rationale": "Latency spike observed.",
                                                    "label": "degradation",
                                                    "confidence": "medium",
                                                }
                                            )
                                        }
                                    ]
                                }
                            }
                        ],
                        "usageMetadata": {"promptTokenCount": 40, "candidatesTokenCount": 15, "totalTokenCount": 55},
                    }
                elif self.path.endswith("/v1/systemone"):
                    payload = {
                        "answers": {
                            "label": {
                                "probabilities": {"outage": 0.75, "degradation": 0.20, "security": 0.05}
                            }
                        },
                        "usage": {"prompt_tokens": 30, "completion_tokens": 5, "total_tokens": 35},
                    }
                else:
                    self.send_response(404)
                    self.end_headers()
                    return

                raw = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        self.server = HTTPServer(("127.0.0.1", 0), _Handler)
        self.base_url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def mock_http() -> _MockServer:
    srv = _MockServer()
    try:
        yield srv
    finally:
        srv.close()


def _task() -> TaskConfig:
    return TaskConfig(
        name="incidents",
        choices=["outage", "degradation", "security"],
        prompt_tag="t1",
        choice_descriptions={"outage": "down", "degradation": "slow", "security": "attack"},
    )


def _write_fake_cli(tmp_path: Path, name: str, script: str) -> Path:
    p = tmp_path / name
    p.write_text(f"#!{sys.executable}\n{script}\n", encoding="utf-8")
    p.chmod(p.stat().st_mode | stat.S_IEXEC)
    return p


async def test_openai_compat_headers_extra_body_and_logprobs(mock_http: _MockServer, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_OR_KEY", "sk-test-123")
    task = _task()
    cfg = AnnotatorConfig(
        adapter="openai_compat",
        model="deepseek/deepseek-chat",
        base_url=f"{mock_http.base_url}/v1",
        api_key_env="TEST_OR_KEY",
        logprobs=True,
        headers={"HTTP-Referer": "https://example.test", "X-Title": "panel"},
        extra_body={"thinking": {"type": "disabled"}},
    )
    res = await build_adapter("or", cfg, task).label("sys", "user", task.resolved_schema())
    assert res.label == "outage"
    assert res.probs is not None and res.probs["outage"] > res.probs["degradation"]
    assert abs(sum(res.probs.values()) - 1.0) < 1e-4
    assert res.usage["prompt_tokens"] == 50

    req = mock_http.requests[-1]
    assert req["headers"]["HTTP-Referer"] == "https://example.test"
    assert req["headers"]["X-Title"] == "panel"
    assert req["headers"]["Authorization"] == "Bearer sk-test-123"
    assert req["body"]["thinking"] == {"type": "disabled"}
    assert req["body"]["logprobs"] is True


async def test_gemini_native_key_and_schema(mock_http: _MockServer, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_GEM_KEY", "gem-key-xyz")
    task = _task()
    g_schema = to_gemini_schema(task.resolved_schema())
    assert g_schema["type"] == "OBJECT"
    assert "additionalProperties" not in g_schema

    cfg = AnnotatorConfig(
        adapter="gemini_native",
        model="gemini-2.5-flash",
        base_url=mock_http.base_url,
        api_key_env="TEST_GEM_KEY",
    )
    res = await build_adapter("gem", cfg, task).label("sys", "user", task.resolved_schema())
    assert res.label == "degradation"
    assert res.usage["prompt_tokens"] == 40

    req = mock_http.requests[-1]
    assert req["path"] == "/v1beta/models/gemini-2.5-flash:generateContent"
    assert req["headers"]["x-goog-api-key"] == "gem-key-xyz"
    assert req["body"]["generationConfig"]["responseMimeType"] == "application/json"


async def test_decider_calibrated_probs(mock_http: _MockServer) -> None:
    task = _task()
    cfg = AnnotatorConfig(
        adapter="decider",
        model="perplexity-decider-v1.3",
        base_url=mock_http.base_url,
        endpoint_path="/v1/systemone",
    )
    res = await build_adapter("dec", cfg, task).label("sys", "user", task.resolved_schema())
    assert res.label == "outage"
    assert res.confidence == "medium"
    assert res.probs == {"outage": 0.75, "degradation": 0.2, "security": 0.05}


async def test_cli_adapter_presets_and_parsers(tmp_path: Path) -> None:
    task = _task()

    # 1. Claude structured_output & is_error handling
    txt, usage = parse_cli_stdout(
        json.dumps({"is_error": False, "result": "ignored", "structured_output": {"rationale": "ok", "label": "security", "confidence": "high"}, "usage": {"input_tokens": 12, "output_tokens": 8}}),
        "json_field",
        json_field="result",
        preset="claude",
    )
    assert json.loads(txt)["label"] == "security"
    assert usage == {"prompt_tokens": 12, "completion_tokens": 8}

    with pytest.raises(Exception, match="is_error=true"):
        parse_cli_stdout(json.dumps({"is_error": True, "result": "rate limited"}), "json_field", preset="claude")

    # 2. OpenCode JSONL events parser
    events = "\n".join([
        json.dumps({"type": "step_start", "part": {"type": "step"}}),
        json.dumps({"type": "text", "part": {"text": '{"rationale":"r","label":"outage","confidence":"high"}'}}),
    ])
    oc_txt, _ = parse_cli_stdout(events, "jsonl_events", preset="opencode")
    assert json.loads(oc_txt)["label"] == "outage"

    # 3. End-to-end mock CLI subprocess (positional prompt + fenced JSON + unset_env)
    fake_cli = _write_fake_cli(
        tmp_path,
        "fake_cli.py",
        """
import json, os, sys
assert "SHOULD_UNSET" not in os.environ
prompt = sys.argv[1]
assert "Text:" in prompt
print("```json\\n" + json.dumps({"rationale": "from cli", "label": "security", "confidence": "high"}) + "\\n```")
""",
    )
    os.environ["SHOULD_UNSET"] = "secret"
    try:
        cfg = AnnotatorConfig(
            adapter="cli",
            model="fake-cli",
            cmd=[str(fake_cli), "{prompt}"],
            stdin_mode=False,
            parser="fenced_json",
            unset_env=["SHOULD_UNSET"],
        )
        res = await build_adapter("cli_a", cfg, task).label("sys", "Text:\nSSH brute force", task.resolved_schema())
        assert res.label == "security"
        assert res.rationale == "from cli"
    finally:
        os.environ.pop("SHOULD_UNSET", None)


def test_five_annotator_voting_and_soft_prob_blending() -> None:
    choices = ["outage", "degradation", "security"]
    panel = PanelConfig(
        annotators=["a", "b", "c", "d", "e"],
        arbiter="arb",
        min_consensus_ratio=0.8,
        arbitrate_splits=True,
        priority_choices=["security"],
    )
    weights = {k: 1.0 for k in panel.annotators}

    def _r(lbl: str, probs: dict[str, float] | None = None) -> AnnotatorResult:
        return AnnotatorResult(label=lbl, probs=probs, rationale="r")

    # 5/5 unanimous -> consensus, no arbiter
    o5 = aggregate_votes({k: _r("outage") for k in panel.annotators}, weights, choices, panel)
    assert o5.status == "consensus" and o5.winning_label == "outage" and not o5.needs_arbiter and o5.consensus_ratio == 1.0

    # 4/5 -> 0.8 meets min_consensus_ratio -> consensus, no arbiter
    v4 = {"a": _r("outage"), "b": _r("outage"), "c": _r("outage"), "d": _r("outage"), "e": _r("degradation")}
    o4 = aggregate_votes(v4, weights, choices, panel)
    assert o4.status == "consensus" and o4.winning_label == "outage" and not o4.needs_arbiter and o4.consensus_ratio == 0.8

    # 3/2 -> 0.6 < 0.8 -> split -> routed to arbiter when arbitrate_3_2=True
    v32 = {"a": _r("outage"), "b": _r("outage"), "c": _r("outage"), "d": _r("degradation"), "e": _r("degradation")}
    o32 = aggregate_votes(v32, weights, choices, panel)
    assert o32.status == "split" and o32.needs_arbiter and o32.reason == "below_consensus_ratio"

    # 3/2 with arbitrate_3_2=False -> consensus with minority captured as `secondary`
    panel_no_32 = panel.model_copy(update={"arbitrate_3_2": False})
    o32_ok = aggregate_votes(v32, weights, choices, panel_no_32)
    assert o32_ok.status == "consensus" and not o32_ok.needs_arbiter
    assert o32_ok.winning_label == "outage" and o32_ok.secondary == "degradation"

    # 2-2-1 tie -> split -> routed to arbiter (touches priority choice `security` too)
    v221 = {"a": _r("outage"), "b": _r("outage"), "c": _r("degradation"), "d": _r("degradation"), "e": _r("security")}
    o221 = aggregate_votes(v221, weights, choices, panel)
    assert o221.status == "split" and o221.needs_arbiter and o221.reason == "tie"

    # 4/5 touching priority_choice `security` -> MUST arbitrate even at 0.8
    vp = {"a": _r("outage"), "b": _r("outage"), "c": _r("outage"), "d": _r("outage"), "e": _r("security")}
    op = aggregate_votes(vp, weights, choices, panel)
    assert op.status == "split" and op.needs_arbiter and op.reason == "priority_choice_split"

    # Soft prob blending mixes calibrated probs + one-hot votes cleanly
    blended = blend_soft_probs(
        {"a": _r("outage", {"outage": 0.6, "degradation": 0.4, "security": 0.0}), "b": _r("degradation")},
        {"a": 2.0, "b": 1.0},
        choices,
    )
    assert abs(sum(blended.values()) - 1.0) < 1e-4
    # Expected: outage=(2*0.6)/3=0.4, degradation=(2*0.4 + 1*1.0)/3=0.6
    assert abs(blended["outage"] - 0.4) < 1e-4
    assert abs(blended["degradation"] - 0.6) < 1e-4


async def test_cache_resume_when_adding_new_annotator(tmp_path: Path, mock_http: _MockServer) -> None:
    cache_path = tmp_path / "cache.jsonl"
    # Inject a corrupted partial tail line to prove recovery works too.
    cache_path.write_text('{"item_hash":"broken\n', encoding="utf-8")
    cache = JsonlCache(cache_path)
    assert cache.skipped_corrupt == 1

    task = _task()
    items = [{"text": "api-1 down"}, {"text": "api-2 down"}]

    cfg2 = LabelerConfig(
        task=task,
        annotators={
            "a": AnnotatorConfig(adapter="decider", model="m1", base_url=mock_http.base_url),
            "b": AnnotatorConfig(adapter="openai_compat", model="m2", base_url=f"{mock_http.base_url}/v1", logprobs=True),
        },
        panel=PanelConfig(annotators=["a", "b"], min_consensus_ratio=0.8),
    )
    s1 = await PanelEngine(cfg2, cache).run(items, progress_every=0)
    assert s1["api_calls"] == 4 and s1["cache_hits"] == 0 and s1["consensus"] == 2

    # Add a third annotator `c`: `a` and `b` MUST be served from cache (only 2 new API calls!).
    cfg3 = LabelerConfig(
        task=task,
        annotators={
            "a": AnnotatorConfig(adapter="decider", model="m1", base_url=mock_http.base_url),
            "b": AnnotatorConfig(adapter="openai_compat", model="m2", base_url=f"{mock_http.base_url}/v1", logprobs=True),
            "c": AnnotatorConfig(adapter="gemini_native", model="gemini-2.5-flash", base_url=mock_http.base_url),
        },
        panel=PanelConfig(annotators=["a", "b", "c"], min_consensus_ratio=0.6),
    )
    s2 = await PanelEngine(cfg3, JsonlCache(cache_path)).run(items, progress_every=0)
    assert s2["cache_hits"] == 4
    assert s2["api_calls"] == 2
    assert len(JsonlCache(cache_path)) == 6
    assert compute_item_hash("api-1  down") == compute_item_hash("api-1 down")


def test_alertfold_profile_loads_and_stats_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    profile = Path(__file__).resolve().parents[3] / "configs/panel_alertfold_v3.toml"
    cfg = load_config(profile)
    assert len(cfg.task.choices) == 22
    assert len(cfg.panel.annotators) == 8
    assert cfg.task.prompt_tag == "kinds-v3"
    assert "misconfiguration, end-of-support, hardware, and errors are never other." in cfg.task.resolved_system_prompt(cfg.config_dir)

    # Verify import helper for legacy run_labeling.py cache JSONL rows
    legacy_path = tmp_path / "legacy_cache.jsonl"
    legacy_path.write_text(
        json.dumps(
            {
                "template_hash": "h99",
                "prompt_tag": "kinds-v3",
                "model_id": "nemotron-decision",
                "soft_probs": {"down": 0.9, "errors": 0.1},
                "parsed": {"kind": "down", "also": "degradation", "confidence": "high", "rationale": "ok"},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    imported_cache = JsonlCache(tmp_path / "imported.jsonl")
    assert import_run_labeling_cache(legacy_path, imported_cache, name_map={"nemotron-decision": "perplexity-decider-v1.3"}) == 1
    got = imported_cache.get("h99", "perplexity-decider-v1.3", "kinds-v3")
    assert got is not None and got.label == "down" and got.secondary == "degradation"

    # Verify estimator handles flat, nested, missing (None), and local/free
    assert parse_cost_entry({"input": 1.0, "output": 5.0, "cache_read": 0.1}) is not None
    assert parse_cost_entry({"text": {"input": {"price": 2.0, "cache": {"read": 0.2}}, "output": {"price": 8.0}}}) is not None
    assert parse_cost_entry({"input": 1.0}) is None
    assert parse_cost_entry(None) is None
    est_rows, grand, _, _ = estimate_panel_cost(
        cfg,
        ["api-1 down"],
        {"openrouter": {"models": {"deepseek/deepseek-v4.1-flash-1214": {"cost": {"input": 0.015, "output": 0.06, "cache_read": 0.0003}}}}},
    )
    assert grand > 0.0 and any(r.total_usd == 0.0 for r in est_rows)

    cache_path = tmp_path / "stats_cache.jsonl"
    c = JsonlCache(cache_path)
    c.put("h1", "a", "v1", AnnotatorResult(label="outage", latency_ms=10.0))
    c.put("h1", "b", "v1", AnnotatorResult(label="outage", latency_ms=25.0))
    with pytest.raises(SystemExit) as exc:
        cli_main(["stats", "--cache", str(cache_path)])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "100.0%" in out
    assert "Pairwise Agreement Matrix" in out


def test_human_override_and_review_queue_roundtrip(tmp_path: Path) -> None:
    import csv
    from panel_labeler.review import build_review_queue

    task = TaskConfig(
        name="incidents",
        choices=["down", "errors", "slow", "other"],
        secondary_choices=["outage", "degradation", "none"],
        prompt_tag="t1",
    )
    panel = PanelConfig(
        annotators=["a", "b"],
        arbiter="arb",
        min_consensus_ratio=0.8,
        arbitrate_splits=True,
        human_overrides=True,
        priority_choices=["other"],
    )
    cfg = LabelerConfig(
        task=task,
        annotators={
            "a": AnnotatorConfig(adapter="decider", model="m1", base_url="http://127.0.0.1:1"),
            "b": AnnotatorConfig(adapter="decider", model="m2", base_url="http://127.0.0.1:1"),
            "arb": AnnotatorConfig(adapter="decider", model="m3", base_url="http://127.0.0.1:1"),
        },
        panel=panel,
    )

    # 1. Human override precedence in aggregator: skips arbiter & replaces the soft target the reviewer rejected
    model_votes = {
        "a": AnnotatorResult(label="down", probs={"down": 0.6, "errors": 0.4}, rationale="r1"),
        "b": AnnotatorResult(label="errors", probs={"down": 0.2, "errors": 0.8}, rationale="r2"),
    }
    ho = AnnotatorResult(label="slow", secondary="degradation", confidence="high", rationale="expert")
    out_h = aggregate_votes(model_votes, {"a": 1.0, "b": 1.0}, task.choices, panel, human_override=ho)
    assert out_h.status == "consensus" and out_h.reason == "human"
    assert out_h.winning_label == "slow" and out_h.secondary == "degradation"
    assert not out_h.needs_arbiter
    assert out_h.soft_probs == {"slow": 1.0}
    assert out_h.proposals["a"].probs == {"down": 0.6, "errors": 0.4}

    # 2. Review queue prioritization + --audit-pct + skip already human-reviewed items
    items = [
        {"item_hash": "agreed_hi", "text": "clean outage"},
        {"item_hash": "agreed_hi2", "text": "clean outage 2"},
        {"item_hash": "agreed_lo", "text": "ambiguous outage"},
        {"item_hash": "prio_split", "text": "weird other alert"},
        {"item_hash": "tie_split", "text": "down vs errors"},
        {"item_hash": "already_done", "text": "reviewed item"},
    ]
    cache_path = tmp_path / "hitl_cache.jsonl"
    cache = JsonlCache(cache_path)
    # agreed_hi & agreed_hi2: high confidence unanimous
    for ih in ("agreed_hi", "agreed_hi2"):
        cache.put(ih, "a", "t1", AnnotatorResult(label="down", probs={"down": 0.99, "errors": 0.01}))
        cache.put(ih, "b", "t1", AnnotatorResult(label="down", probs={"down": 0.98, "errors": 0.02}))
    # agreed_lo: unanimous label but high entropy / low margin
    cache.put("agreed_lo", "a", "t1", AnnotatorResult(label="errors", probs={"errors": 0.52, "slow": 0.48}))
    cache.put("agreed_lo", "b", "t1", AnnotatorResult(label="errors", probs={"errors": 0.55, "slow": 0.45}))
    # prio_split: touches priority_choice `other`
    cache.put("prio_split", "a", "t1", AnnotatorResult(label="other", probs={"other": 0.6, "errors": 0.4}))
    cache.put("prio_split", "b", "t1", AnnotatorResult(label="errors", probs={"errors": 0.7, "other": 0.3}))
    # tie_split: unresolved tie
    cache.put("tie_split", "a", "t1", AnnotatorResult(label="down", probs={"down": 0.55, "errors": 0.45}))
    cache.put("tie_split", "b", "t1", AnnotatorResult(label="errors", probs={"errors": 0.55, "down": 0.45}))
    # already_done: split, but already human-reviewed -> MUST be skipped
    cache.put("already_done", "a", "t1", AnnotatorResult(label="down"))
    cache.put("already_done", "b", "t1", AnnotatorResult(label="errors"))
    cache.put("already_done", "human:alice", "t1", AnnotatorResult(label="down"), is_arbiter=True)

    q_all = build_review_queue(cfg, items, cache, filter_mode="all", audit_pct=50.0, seed=1)
    ids = [r.item_hash for r in q_all]
    assert "already_done" not in ids
    assert ids[:3] == ["tie_split", "prio_split", "agreed_lo"]
    assert len(ids) == 4  # 1 of 2 agreed_hi audited at 50%

    # 3. Export CSV -> edit -> Import CSV (validates choices & secondary_choices, appends human:<reviewer>)
    items_path = tmp_path / "items.jsonl"
    items_path.write_text("".join(json.dumps(it) + "\n" for it in items), encoding="utf-8")
    cfg_path = tmp_path / "cfg.toml"
    cfg_path.write_text(
        """
[task]
name = "incidents"
choices = ["down", "errors", "slow", "other"]
secondary_choices = ["outage", "degradation", "none"]
prompt_tag = "t1"

[panel]
annotators = ["a", "b"]
arbiter = "arb"
priority_choices = ["other"]

[annotators.a]
adapter = "decider"
model = "m1"
base_url = "http://127.0.0.1:1"

[annotators.b]
adapter = "decider"
model = "m2"
base_url = "http://127.0.0.1:1"

[annotators.arb]
adapter = "decider"
model = "m3"
base_url = "http://127.0.0.1:1"
""",
        encoding="utf-8",
    )

    csv_path = tmp_path / "review.csv"
    with pytest.raises(SystemExit) as exc:
        cli_main(
            [
                "export-review",
                "--config", str(cfg_path),
                "--input", str(items_path),
                "--cache", str(cache_path),
                "--out", str(csv_path),
                "--filter", "all",
                "--audit-pct", "50",
            ]
        )
    assert exc.value.code == 0

    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
    assert [r["item_hash"] for r in rows[:3]] == ["tie_split", "prio_split", "agreed_lo"]
    rows[0]["human_label"] = "down"
    rows[0]["human_secondary"] = "outage"
    rows[0]["notes"] = "confirmed"
    rows[1]["human_label"] = "bogus-label"  # invalid primary -> rejected
    rows[2]["human_label"] = "errors"
    rows[2]["human_secondary"] = "bogus-sec"  # invalid secondary -> rejected

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    with pytest.raises(SystemExit) as exc2:
        cli_main(
            [
                "import-review",
                "--config", str(cfg_path),
                "--csv", str(csv_path),
                "--cache", str(cache_path),
                "--reviewer", "bob",
            ]
        )
    assert exc2.value.code == 0

    reloaded = JsonlCache(cache_path)
    hp = reloaded.get_human("tie_split", "t1")
    assert hp is not None and hp[0] == "human:bob" and hp[1].label == "down" and hp[1].secondary == "outage"
    assert reloaded.get_human("prio_split", "t1") is None
    assert reloaded.get_human("agreed_lo", "t1") is None

    # 4. Append-only tombstone undo works cleanly across reloads
    reloaded.delete("tie_split", "human:bob", "t1")
    assert JsonlCache(cache_path).get_human("tie_split", "t1") is None


def test_sample_runner_and_reasoning_leak_detection(tmp_path: Path) -> None:
    from panel_labeler.sample import sample_jsonl, summarize_actual_usage_and_cost

    src = tmp_path / "texts.jsonl"
    src.write_text(
        "\n".join(
            json.dumps({"id": i, "source": f"s{i % 3}", "title": f"Alert {i}", "summary": "details"})
            for i in range(12)
        )
        + "\n",
        encoding="utf-8",
    )
    out = tmp_path / "sample.jsonl"
    picked = sample_jsonl(src, out, size=6, seed=42, stratify_field="source")
    assert len(picked) == 6
    assert {r["source"] for r in picked} == {"s0", "s1", "s2"}
    assert all(r["text"].startswith("Alert ") for r in picked)

    cfg = LabelerConfig(
        task=_task(),
        annotators={
            "ds": AnnotatorConfig(adapter="openai_compat", model="ds", pricing_id="openrouter/deepseek/deepseek-v4.1-flash-1214"),
        },
        panel=PanelConfig(annotators=["ds"]),
    )
    cache = JsonlCache(tmp_path / "c.jsonl")
    cache.put(
        "h1",
        "ds",
        "t1",
        AnnotatorResult(
            label="outage",
            latency_ms=420.0,
            usage={"prompt_tokens": 2000, "cached_tokens": 1500, "completion_tokens": 100, "reasoning_tokens": 0},
        ),
    )
    cache.put(
        "h2",
        "ds",
        "t1",
        AnnotatorResult(
            label="outage",
            latency_ms=900.0,
            usage={"prompt_tokens": 2000, "cached_tokens": 0, "completion_tokens": 800, "reasoning_tokens": 600},
        ),
    )
    catalog = {
        "openrouter": {
            "models": {
                "deepseek/deepseek-v4.1-flash-1214": {
                    "cost": {"input": 0.015, "output": 0.06, "cache_read": 0.0003}
                }
            }
        }
    }
    rows, grand = summarize_actual_usage_and_cost(cfg, cache, catalog)
    assert len(rows) == 1
    assert rows[0]["avg_reas"] == 300.0
    assert rows[0]["thinking_leak"] is True
    assert grand > 0.0


def test_run_and_estimate_annotators_subset_and_validation(
    tmp_path: Path, mock_http: _MockServer, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg_path = tmp_path / "subset.toml"
    # Note: `unused` points at an unreachable port — if it were called, the test would fail!
    cfg_path.write_text(
        f"""
[task]
name = "incidents"
choices = ["outage", "degradation", "security"]
prompt_tag = "t1"

[panel]
annotators = ["a", "b", "c", "unused"]
arbiter = "arb"
min_consensus_ratio = 0.8
arbitrate_splits = true

[annotators.a]
adapter = "decider"
model = "m-a"
base_url = "{mock_http.base_url}"
endpoint_path = "/v1/systemone"
pricing_id = "p/cheap"

[annotators.b]
adapter = "decider"
model = "m-b"
base_url = "{mock_http.base_url}"
endpoint_path = "/v1/systemone"
pricing_id = "p/cheap"

[annotators.c]
adapter = "gemini_native"
model = "gemini-2.5-flash"
base_url = "{mock_http.base_url}"
pricing_id = "p/cheap"

[annotators.unused]
adapter = "decider"
model = "m-unused"
base_url = "http://127.0.0.1:1"
pricing_id = "p/expensive"

[annotators.arb]
adapter = "decider"
model = "m-arb"
base_url = "{mock_http.base_url}"
endpoint_path = "/v1/systemone"
pricing_id = "local/free"
""",
        encoding="utf-8",
    )
    items_path = tmp_path / "items.jsonl"
    items_path.write_text(json.dumps({"text": "service returned 503"}) + "\n", encoding="utf-8")
    cache_path = tmp_path / "subset_cache.jsonl"
    cons_path = tmp_path / "cons.jsonl"
    splits_path = tmp_path / "splits.jsonl"

    # 1. Invalid annotator name & empty list fail fast with available names
    with pytest.raises(SystemExit) as bad_exc:
        cli_main(["run", "--config", str(cfg_path), "--input", str(items_path), "--cache", str(cache_path), "--annotators", "a,bogus"])
    assert "bogus" in str(bad_exc.value) and "unused" in str(bad_exc.value)

    with pytest.raises(SystemExit) as empty_exc:
        cli_main(["estimate", "--config", str(cfg_path), "--input", str(items_path), "--annotators", " , "])
    assert "empty" in str(empty_exc.value).lower()

    # 2. 3-annotator run calls ONLY a, b, c (+ arb on 2-1 split), never `unused`
    with pytest.raises(SystemExit) as run_exc:
        cli_main(
            [
                "run",
                "--config", str(cfg_path),
                "--input", str(items_path),
                "--cache", str(cache_path),
                "--annotators", "a,b,c",
                "--out-consensus", str(cons_path),
                "--out-splits", str(splits_path),
            ]
        )
    assert run_exc.value.code == 0
    seen_anns = {r["annotator_name"] for r in JsonlCache(cache_path).all_entries()}
    assert seen_anns == {"a", "b", "c", "arb"}
    # a=outage, b=outage, c=degradation -> 2-1 (< 0.8) -> routed to `arb`!
    cons_rows = [json.loads(ln) for ln in cons_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(cons_rows) == 1 and cons_rows[0]["label_source"] == "arbiter:arb"

    # Verify --arbiter none disables arbitration cleanly on 3-annotator subset
    cache_no_arb = tmp_path / "no_arb_cache.jsonl"
    splits_no_arb = tmp_path / "splits_no_arb.jsonl"
    all_no_arb = tmp_path / "all_no_arb.jsonl"
    with pytest.raises(SystemExit) as na_exc:
        cli_main(
            [
                "run",
                "--config", str(cfg_path),
                "--input", str(items_path),
                "--cache", str(cache_no_arb),
                "--annotators", "a,b,c",
                "--arbiter", "none",
                "--out-splits", str(splits_no_arb),
                "--out-all", str(all_no_arb),
            ]
        )
    assert na_exc.value.code == 0
    cache_entries = JsonlCache(cache_no_arb).all_entries()
    assert {r["annotator_name"] for r in cache_entries} == {"a", "b", "c"}
    assert all("extra" in r and "model" in r["extra"] and "adapter" in r["extra"] for r in cache_entries)
    all_rows = [json.loads(line) for line in all_no_arb.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(all_rows) == 1
    assert set(all_rows[0]["proposals"]) == {"a", "b", "c"}
    assert "weighted_votes" in all_rows[0] and "soft_probs" in all_rows[0]

    # Verify 3-annotator aggregator outcomes directly (3-0 consensus, 2-1 split, 1-1-1 tie)
    panel3 = PanelConfig(annotators=["a", "b", "c"], arbiter="arb", min_consensus_ratio=0.8, arbitrate_splits=True)
    w3 = {"a": 1.0, "b": 1.0, "c": 1.0}
    ch = ["outage", "degradation", "security"]
    o30 = aggregate_votes({k: AnnotatorResult(label="outage") for k in ("a", "b", "c")}, w3, ch, panel3)
    assert o30.status == "consensus" and not o30.needs_arbiter and o30.consensus_ratio == 1.0
    o21 = aggregate_votes({"a": AnnotatorResult(label="outage"), "b": AnnotatorResult(label="outage"), "c": AnnotatorResult(label="degradation")}, w3, ch, panel3)
    assert o21.status == "split" and o21.needs_arbiter and o21.reason == "below_consensus_ratio"
    o111 = aggregate_votes({"a": AnnotatorResult(label="outage"), "b": AnnotatorResult(label="degradation"), "c": AnnotatorResult(label="security")}, w3, ch, panel3)
    assert o111.status == "split" and o111.needs_arbiter and o111.reason == "tie"

    # 3. `estimate --annotators a,b,c` excludes `unused` ($100/M) from projected USD cost
    models_json = tmp_path / "models.json"
    models_json.write_text(
        json.dumps(
            {
                "p": {
                    "models": {
                        "cheap": {"cost": {"input": 1.0, "output": 1.0}},
                        "expensive": {"cost": {"input": 100.0, "output": 100.0}},
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    capsys.readouterr()
    with pytest.raises(SystemExit) as est_exc:
        cli_main(
            [
                "estimate",
                "--config", str(cfg_path),
                "--input", str(items_path),
                "--annotators", "a,b,c",
                "--models-cache", str(models_json),
            ]
        )
    assert est_exc.value.code == 0
    out_est = capsys.readouterr().out
    assert "unused" not in out_est
    assert "p/expensive" not in out_est
    assert "p/cheap" in out_est

    # Without --annotators, `unused` IS included and costs much more
    with pytest.raises(SystemExit) as est_full:
        cli_main(
            [
                "estimate",
                "--config", str(cfg_path),
                "--input", str(items_path),
                "--models-cache", str(models_json),
            ]
        )
    assert est_full.value.code == 0
    out_full = capsys.readouterr().out
    assert "unused" in out_full and "p/expensive" in out_full


def test_env_var_dynamic_models_and_provider_pin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from panel_labeler.config import apply_panel_overrides, load_config

    cfg_path = tmp_path / "panel.toml"
    cfg_path.write_text(
        """
[task]
name = "t"
choices = ["a", "b"]
system_prompt = "pick"
prompt_tag = "v1"

[panel]
annotators = ["base"]
arbiter = "base"

[annotators.base]
adapter = "openai_compat"
model = "deepseek/deepseek-v4.1-flash-1214"
base_url = "https://openrouter.ai/api/v1"
api_key_env = "OPENROUTER_API_KEY"
extra_body = { reasoning = { enabled = false } }
""",
        encoding="utf-8",
    )

    monkeypatch.setenv(
        "PANEL_ANNOTATORS",
        "base@baidu,moonshotai/kimi-k3.2-flash,deepseek/deepseek-v4.1-flash-1214@baidu",
    )
    monkeypatch.setenv("PANEL_ARBITER", "google/gemini-helium")

    cfg = apply_panel_overrides(load_config(cfg_path))
    assert cfg.panel.annotators == [
        "base@baidu",
        "moonshotai/kimi-k3.2-flash",
        "deepseek/deepseek-v4.1-flash-1214@baidu",
    ]
    assert cfg.panel.arbiter == "google/gemini-helium"

    # Cloned TOML entry preserves existing extra_body and pins provider strictly
    assert cfg.annotators["base@baidu"].extra_body["reasoning"] == {"enabled": False}
    assert cfg.annotators["base@baidu"].extra_body["provider"] == {"only": ["baidu"], "allow_fallbacks": False}
    assert "provider" not in cfg.annotators["base"].extra_body  # original unmutated

    # Dynamic OpenRouter entries route through OpenRouter with exact model + optional provider pin
    kimi = cfg.annotators["moonshotai/kimi-k3.2-flash"]
    assert kimi.model == "moonshotai/kimi-k3.2-flash"
    assert kimi.base_url == "https://openrouter.ai/api/v1"
    assert kimi.api_key_env == "OPENROUTER_API_KEY"
    assert kimi.extra_body == {}

    ds = cfg.annotators["deepseek/deepseek-v4.1-flash-1214@baidu"]
    assert ds.model == "deepseek/deepseek-v4.1-flash-1214"
    assert ds.extra_body == {"provider": {"only": ["baidu"], "allow_fallbacks": False}}

    # Bare unknown name still fails fast
    monkeypatch.setenv("PANEL_ANNOTATORS", "nonexistent-name")
    with pytest.raises(SystemExit):
        apply_panel_overrides(load_config(cfg_path))
