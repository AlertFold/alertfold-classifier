"""Regression tests for the path guard, the caches, the splitter and the pair builder (CPU-only)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import audit_splits as aus
import build_format_pairs as bfp
import build_v1_templates as bvt
import estimate_labeling_cost as elc
import eval_onnx_harness as harness
import run_labeling as rl
import split_dataset as sd
import synthesize_pairs as sp
import only_to_test
from log_preprocessor import LogPreprocessor, template_hash
from paths import ROOT, append_jsonl, safe_path

WORDS = ["alpha", "bravo", "delta", "echo", "golf", "hotel", "india", "kilo", "lima", "mike"]


class TestPaths(unittest.TestCase):
    def test_only_known_folders(self) -> None:
        self.assertEqual(safe_path(Path(ROOT) / "data/x.jsonl"), Path(ROOT) / "data/x.jsonl")
        for outside in ("/etc/passwd", Path(ROOT) / "../x", ROOT + "-other/x"):
            with self.assertRaises(ValueError):
                safe_path(outside)

    def test_append_after_a_cut_line(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "new/cache.jsonl"
            append_jsonl(path, {"n": 1})
            with path.open("a") as f:
                f.write('{"n": 2')
            append_jsonl(path, {"n": 3})
            self.assertEqual(path.read_text().splitlines(), ['{"n": 1}', '{"n": 2', '{"n": 3}'])


class TestSplitter(unittest.TestCase):
    def test_fresh_split_honors_train_pins(self) -> None:
        rows = [{"raw_message": f"{w} failed", "split_pin": "train"} for w in WORDS]
        self.assertEqual({k: len(v) for k, v in sd.split_templates(rows).items()}, {"train": 10, "val": 0, "test": 0})
        with self.assertRaises(ValueError):
            sd.split_templates([dict(rows[0], service="web")], holdout_services={"web"})

    def test_pairs_follow_the_incident_of_a_template(self) -> None:
        t2s, i2s = {"known": "test"}, {"inc-golf": "test"}
        pairs = {"issue_pairs": [
            {"a": "disk full", "b": "write error", "score": 0.75, "incident_id": "inc-golf"},
            {"a": "node lost", "b": "pod gone", "score": 0.75, "incident_id": "inc-new"},
        ]}
        sd.route_pair_endpoints(pairs, t2s, i2s, val_ratio=0.0, test_ratio=0.0)
        out = sd.split_and_cap_pairs(pairs["issue_pairs"], t2s, incident_to_split=i2s)
        self.assertEqual([len(out[s]) for s in ("train", "val", "test")], [1, 0, 1])
        self.assertEqual(out["test"][0]["incident_id"], "inc-golf")

    def test_marked_synthetic_pairs_only_train(self) -> None:
        pairs = {"dedup_pairs": [
            {"a": f"{w} down", "b": f"{w} up", "score": 0.9, "incident_id": f"inc-{w}", "is_synthetic": True} for w in WORDS
        ]}
        routed = sd.route_pair_endpoints(pairs, {}, {}, val_ratio=0.3, test_ratio=0.3, pin_synthetic_to_train=True)
        self.assertEqual(routed, {"train": 20})

    def test_conflicting_locks_never_leak(self) -> None:
        t2s, i2s = {"x": "train", "y": "test"}, {}
        pairs = [
            {"a": "x", "b": "new", "template_hash_a": "x", "template_hash_b": "n", "score": 0.75, "incident_id": "i"},
            {"a": "y", "b": "new", "template_hash_a": "y", "template_hash_b": "n", "score": 0.75, "incident_id": "i"},
        ]
        sd.route_pair_endpoints({"issue_pairs": pairs}, t2s, i2s, val_ratio=0.1, test_ratio=0.1)
        out = sd.split_and_cap_pairs(pairs, t2s, incident_to_split=i2s)
        sd.assert_zero_pair_leakage({s: [] for s in out}, {"issue_pairs": out})
        self.assertEqual([len(out[s]) for s in ("train", "val", "test")], [1, 0, 0])

    def test_audit_sees_the_same_template_as_the_splitter(self) -> None:
        text = "job 1234 failed on 10.0.0.5"
        expected = template_hash(LogPreprocessor().mask_message(text))
        self.assertEqual(aus.extract_template_hash({"text": text})[0], expected)
        self.assertEqual(aus.extract_pair_hashes({"a": "job 99 failed on 10.0.0.9", "b": {"raw_message": text}})[0], [expected] * 2)

    def test_new_template_of_a_frozen_eval_incident_is_skipped(self) -> None:
        def row(text: str, inc: str) -> dict:
            return {"raw_message": text, "kind": "errors", "nature": "degradation", "incident_id": inc}

        with tempfile.TemporaryDirectory() as tmp:
            for name, text in (("train", "alpha"), ("val", "bravo"), ("test", "delta")):
                sd._write_jsonl(Path(tmp) / f"{name}_templates.jsonl", [row(text, f"inc-{name}")])
            new = row("echo", "inc-val")
            for allow, size in ((False, 1), (True, 2)):
                splits, _, summary = sd.apply_frozen_splits([new], {}, Path(tmp), allow_eval_updates=allow)
                self.assertEqual((len(splits["val"]), len(splits["train"])), (size, 1))
                self.assertEqual(summary["eval_additions_skipped"], int(not allow))


class TestPairs(unittest.TestCase):
    def test_no_pair_is_both_related_and_unrelated(self) -> None:
        dedup, _, _ = bfp.build_pairs(bfp.DEFAULT_FORMATS_PATH)
        pp = LogPreprocessor()
        scores: dict[frozenset[str], set[float]] = {}
        for pair in dedup:
            key = frozenset(pp.mask_message(pair[side]) for side in ("a", "b"))
            scores.setdefault(key, set()).add(pair["score"])
        self.assertEqual([k for k, v in scores.items() if 0.0 in v and len(v) > 1], [])

    def _pool(self, seeds: list[dict], cache: Path, answers: dict[str, int]) -> list[dict]:
        def ask(_url, _model, _system, prompt, _schema, _name, cls, validate, *_a, **_k):
            parsed = cls.model_validate({"items": [{"raw_message": f"{w} failed", "source_hint": "cron"} for w in WORDS[: answers[prompt]]]})
            validate(parsed)
            return parsed, {}

        with mock.patch.object(sp, "_call_structured_chat", ask):
            recs, _ = sp._run_pool(
                seeds, prompt_tag="t", model_cfg={"model": "m"}, url="", headers={}, system_prompt="", schema={},
                schema_name="", validator_cls=sp.BackfillBatch, post_validator=lambda b: None, cache_path=cache,
                parallel=1, temperature=0.0, retries=1,
            )
        return recs

    def test_backfill_batches_are_complete_and_in_seed_order(self) -> None:
        seeds = [{"seed_id": s, "prompt": s, "source_system": "x", "seed_formats": [], "expected_items": 2} for s in "abc"]
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "c.jsonl"
            append_jsonl(cache, {"seed_id": "a", "prompt_tag": "t", "model_id": "m", "parsed": {"items": []}})
            append_jsonl(cache, {"seed_id": "c", "prompt_tag": "t", "model_id": "m", "parsed": {"items": [{}, {}]}})
            recs = self._pool(seeds, cache, {"a": 2, "b": 1})
            self.assertEqual([r["seed_id"] for r in recs], ["a", "c"])
            recs = self._pool(seeds, cache, {"b": 3})
            self.assertEqual([r["seed_id"] for r in recs], ["a", "b", "c"])


class TestLabeling(unittest.TestCase):
    def test_arbitration_is_about_its_proposals(self) -> None:
        a, b, c = ({"kind": k} for k in ("down", "errors", "slow"))
        rid = rl.arbitration_id("alert", a, b, ["m1", "m2"])
        self.assertTrue(rl.answers_arbitration({"request_id": rid}, rid))
        self.assertFalse(rl.answers_arbitration({"request_id": rid}, rl.arbitration_id("alert", a, c, ["m1", "m2"])))
        self.assertFalse(rl.answers_arbitration({"winner_model_id": "m1"}, rid))
        self.assertFalse(rl.answers_arbitration(None, rid))

    def test_two_labelers_with_one_model_are_refused(self) -> None:
        with self.assertRaisesRegex(SystemExit, "Both labelers"):
            rl.run_consensus_pipeline([], {"model": "m"}, {"model": "m"}, {"model": "x"}, Path("unused.jsonl"))

    def test_fences_and_guide(self) -> None:
        for text in ('```json\n{"a": 1}\n```', '{"a": 1}', 'Sure:\n```\n{"a": 1}\n``` \n'):
            self.assertEqual(json.loads(rl.strip_markdown_fences(text)), {"a": 1})
        self.assertEqual(len(rl.parse_kinds_guide()[1]), 22)

    def test_pipeline_repeats_from_its_cache(self) -> None:
        rl._dry_run_check()


class TestCostEstimate(unittest.TestCase):
    def test_counts_templates_as_the_pipeline_does(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            texts = Path(tmp) / "texts.jsonl"
            for ip in ("10.0.0.1", "10.0.0.2"):
                append_jsonl(texts, {"title": f"Host {ip} is down", "summary": "", "source": "x"})
            self.assertEqual(elc.measure_dataset(texts).unique_total, 1)


class TestHumanLabels(unittest.TestCase):
    def test_reviews_of_earlier_runs_stay(self) -> None:
        def review(name: str, th: str, label: str, at: str) -> dict:
            return {"annotator_name": name, "item_hash": th, "created_at": at, "result": {"label": label, "secondary": None}}

        with tempfile.TemporaryDirectory() as tmp:
            existing, cache = Path(tmp) / "t.jsonl", Path(tmp) / "c.jsonl"
            for th in "abc":
                append_jsonl(existing, {"template_hash": th, "raw_message": f"text {th}", "kind": "errors", "soft_probs": {"errors": 1.0}, "source_system": "x"})
            append_jsonl(cache, review("human:one", "a", "slow", "1"))
            append_jsonl(cache, review("human:two", "a", "down", "2"))
            append_jsonl(cache, review("human", "b", "down", "1"))
            append_jsonl(cache, {"annotator_name": "human", "item_hash": "b", "tombstone": True})
            append_jsonl(cache, review("model", "c", "down", "1"))
            rows, stats = bvt.merge_templates(existing_paths=[existing], human_cache_path=cache)
        kinds = {r["template_hash"]: (r["kind"], r["soft_probs"]) for r in rows}
        self.assertEqual(kinds, {"a": ("down", {"down": 1.0}), "b": ("errors", {"errors": 1.0}), "c": ("errors", {"errors": 1.0})})
        self.assertEqual((stats["human_labels"], rows[0]["nature"]), (1, "outage"))


class TestThresholds(unittest.TestCase):
    def test_mostly_positive_pairs_do_not_lower_the_threshold(self) -> None:
        y = np.array([1] * 8 + [0] * 2)
        cos = np.array([0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.3, 0.2, 0.6, 0.5])
        self.assertAlmostEqual(harness.threshold_for_precision(y, cos, 0.95), 0.7)
        self.assertGreater(harness.threshold_for_precision(y, -cos, 0.95), -0.5)


class TestOnlyToTest(unittest.TestCase):
    def test_no_split_keeps_what_is_only_to_test(self) -> None:
        held = json.loads((Path(ROOT) / "data/heldout.jsonl").read_text(encoding="utf-8").splitlines()[0])
        rows = [
            {"raw_message": "disk alpha is full", "source_system": "ours"},
            {"raw_message": "service bravo is down", "source_system": "Cloud-Incident-Reports"},
            {"raw_message": f"{held['title']}\n{held['summary']}", "source_system": "ours"},
        ]
        pairs = [
            {"a": "disk alpha is full", "b": "disk delta is full"},
            {"a": "disk alpha is full", "b": "service bravo is down"},
            {"a": {"raw_message": rows[2]["raw_message"]}, "b": "disk delta is full"},
        ]
        splits, by_key, left_out = only_to_test.leave_out({"train": rows, "val": [], "test": []}, {"dedup_pairs": {"train": pairs}})
        self.assertEqual(splits["train"], rows[:1])
        self.assertEqual(by_key["dedup_pairs"]["train"], pairs[:1])
        self.assertEqual(left_out, {"templates": 2, "dedup_pairs": 2})

    def test_frozen_splits_do_not_bring_it_back(self) -> None:
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            frozen, out = Path(tmp) / "v1", Path(tmp) / "v2"
            frozen.mkdir()
            for i, split in enumerate(("train", "val", "test")):
                rows = [
                    {"raw_message": f"{WORDS[i]} is full", "kind": "capacity", "source_system": "ours"},
                    {"raw_message": f"{WORDS[i + 3]} is down", "kind": "down", "source_system": "cloud-incident-reports"},
                ]
                (frozen / f"{split}_templates.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            new = Path(tmp) / "new.jsonl"
            new.write_text("")
            argv = ["split_dataset.py", "--templates", str(new), "--freeze-splits-from", str(frozen), "--out-dir", str(out)]
            with mock.patch.object(sys, "argv", argv):
                sd.main()
            for split in ("train", "val", "test"):
                kept = [json.loads(line) for line in (out / f"{split}_templates.jsonl").read_text().splitlines()]
                self.assertEqual([r["source_system"] for r in kept], ["ours"])
            self.assertTrue(any("only to test" in f for f in aus.audit_splits(frozen, 8, 0, False)[1]["failures"]))
            self.assertFalse(any("only to test" in f for f in aus.audit_splits(out, 8, 0, False)[1]["failures"]))

    def test_keyword_labels_do_not_count_as_checked(self) -> None:
        rows = [{"label_source": "matched"}, {"label_source": "human:leon"}, {"kind": "down"}]
        self.assertEqual([r for r in rows if harness.is_checked(r)], rows[1:])


class TestStageRunners(unittest.TestCase):
    def test_a_failed_rerun_is_not_resumed_as_done(self) -> None:
        for script in ("run_stage1.sh", "run_stage2.sh"):
            text = (Path(ROOT) / "scripts" / script).read_text(encoding="utf-8")
            block = text[text.index("    if [[ -f \"$STATE_FILE\" ]]; then\n      done_before") :].split("    exec_step")[0]
            for before, after in (("11", "8"), ("9", "8"), ("8", "8"), ("5", "5")):
                with self.subTest(script=script, before=before), tempfile.TemporaryDirectory() as tmp:
                    state = Path(tmp) / "state"
                    state.write_text(before + "\n")
                    subprocess.run(["bash", "-euc", block], env={"STATE_FILE": str(state), "step": "9", "PATH": "/usr/bin:/bin"}, check=True)
                    self.assertEqual(state.read_text().strip(), after)


if __name__ == "__main__":
    sys.exit(unittest.main())
