"""Offline unit tests for the data-independent classify pipeline:
  build_consensus_templates -> split_dataset -> train_multitask --classify-only -> benchmark_classify
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_classify as bc
import build_consensus_templates as bct
from taxonomy import KIND_LABELS, KIND_TO_NATURE, NATURE_LABELS


class TestBuildConsensusTemplates(unittest.TestCase):
    def test_consensus_blend_tiebreak_and_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tpl = root / "templates.jsonl"
            cache = root / "cache.jsonl"
            human = root / "human.jsonl"
            out = root / "out.jsonl"
            card_p = root / "card.json"

            rows = [
                {"id": "1", "template_hash": "h1", "raw_message": "Disk on db-1 is 95% full", "source_system": "s1"},
                {"id": "2", "template_hash": "h2", "raw_message": "2 of 3 replicas ready", "source_system": "s1", "split_pin": "train", "written": "redundancy"},
                {"id": "3", "template_hash": "h3", "raw_message": "Ambiguous alert alpha", "source_system": "s2"},
                {"id": "4", "template_hash": "h4", "raw_message": "Override me", "source_system": "s2"},
            ]
            tpl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

            votes = [
                # h1: unanimous capacity with decider probs
                {"item_hash": "h1", "annotator_name": "a1", "prompt_tag": "t1", "result": {"label": "capacity", "probs": {"capacity": 0.9, "slow": 0.1}}},
                {"item_hash": "h1", "annotator_name": "a2", "prompt_tag": "t1", "result": {"label": "capacity", "probs": {}}},
                # h2: 2-1 majority redundancy
                {"item_hash": "h2", "annotator_name": "a1", "prompt_tag": "t1", "result": {"label": "redundancy"}},
                {"item_hash": "h2", "annotator_name": "a2", "prompt_tag": "t1", "result": {"label": "redundancy"}},
                {"item_hash": "h2", "annotator_name": "a3", "prompt_tag": "t1", "result": {"label": "down"}},
                # h3: 1-1 tie (dropped when keep_splits=False)
                {"item_hash": "h3", "annotator_name": "a1", "prompt_tag": "t1", "result": {"label": "errors"}},
                {"item_hash": "h3", "annotator_name": "a2", "prompt_tag": "t1", "result": {"label": "slow"}},
                # h4: human override wins even with 1 vote
                {"item_hash": "h4", "annotator_name": "a1", "prompt_tag": "t1", "result": {"label": "other"}},
            ]
            cache.write_text("\n".join(json.dumps(v) for v in votes) + "\n", encoding="utf-8")
            human.write_text(
                json.dumps({"item_hash": "h4", "annotator_name": "human:alice", "prompt_tag": "t1", "result": {"label": "deadline"}}) + "\n",
                encoding="utf-8",
            )

            card = bct.build_consensus(
                tpl,
                [cache],
                out,
                card_p,
                prompt_tag="t1",
                min_votes=2,
                min_ratio=0.60,
                soft_prob_mode="blend",
                blend_alpha=0.6,
                keep_splits=False,
                exclude_test_only=False,
                human_override_cache=[human],
            )
            self.assertEqual(card["output"]["rows"], 3)
            self.assertEqual(card["output"]["skipped_splits"], 1)
            out_rows = {r["template_hash"]: r for r in (json.loads(l) for l in out.read_text().splitlines())}
            self.assertEqual(out_rows["h1"]["kind"], "capacity")
            self.assertEqual(out_rows["h1"]["nature"], "degradation")
            self.assertTrue(out_rows["h1"]["has_decider_probs"])
            self.assertAlmostEqual(sum(out_rows["h1"]["soft_kind_probs"].values()), 1.0, places=4)
            self.assertEqual(out_rows["h2"]["split_pin"], "train")
            self.assertEqual(out_rows["h2"]["written"], "redundancy")
            self.assertEqual(out_rows["h4"]["kind"], "deadline")
            self.assertEqual(out_rows["h4"]["label_source"], "human:alice")
            self.assertTrue(card_p.exists())
            saved_card = json.loads(card_p.read_text())
            self.assertEqual(len(saved_card["output"]["sha256"]), 64)

            # With keep_splits + tie_break_priority
            card2 = bct.build_consensus(
                tpl,
                [cache],
                root / "out2.jsonl",
                prompt_tag="t1",
                min_votes=2,
                min_ratio=0.60,
                keep_splits=True,
                tie_break_priority=["a2", "a1"],
                exclude_test_only=False,
            )
            self.assertEqual(card2["output"]["rows"], 3)
            rows2 = {r["template_hash"]: r for r in (json.loads(l) for l in (root / "out2.jsonl").read_text().splitlines())}
            self.assertEqual(rows2["h3"]["kind"], "slow")
            self.assertEqual(rows2["h3"]["label_status"], "tie_broken")


class TestBenchmarkClassify(unittest.TestCase):
    def test_single_and_multilabel_metrics(self) -> None:
        m = np.zeros((len(KIND_LABELS), len(NATURE_LABELS)), dtype=np.float32)
        for ki, k in enumerate(KIND_LABELS):
            m[ki, NATURE_LABELS.index(KIND_TO_NATURE[k])] = 1.0
        k2i = {k: i for i, k in enumerate(KIND_LABELS)}

        rows = [
            {"raw_message": "a", "kind": "down", "nature": "outage", "source_system": "s1"},
            {"raw_message": "b", "kinds": ["attack", "intrusion"], "natures": ["security"], "source": "s2"},
            {"raw_message": "c", "kind": "other", "nature": "none", "source_system": "s1"},
        ]
        logits = np.full((3, len(KIND_LABELS)), -5.0, dtype=np.float32)
        logits[0, k2i["down"]] = 5.0
        logits[1, k2i["intrusion"]] = 5.0  # lenient kind hit, strict miss; strict nature hit
        logits[2, k2i["other"]] = 5.0

        res = bc.evaluate_logits(
            logits, rows, kind_labels=KIND_LABELS, nature_labels=NATURE_LABELS, m_22_to_7=m, temperature=1.0
        )
        self.assertEqual(res["nat7_acc_strict"], 1.0)
        self.assertEqual(res["nat6_acc_strict"], 1.0)
        self.assertEqual(res["n_6nat"], 2)  # excludes `none`
        self.assertEqual(res["kind_acc_lenient"], 1.0)
        self.assertAlmostEqual(res["kind_acc_strict"], 2 / 3, places=3)
        self.assertEqual(res["per_kind_f1_single"]["down"], 1.0)
        self.assertEqual(res["per_kind_f1_single"]["other"], 1.0)


class TestClassifyOnlyTrainSmoke(unittest.TestCase):
    def test_train_multitask_classify_only_dummy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tr = root / "train.jsonl"
            va = root / "val.jsonl"
            out = root / "ckpt"
            samples = [
                {"raw_message": f"alert {k} example {i}", "kind": k, "nature": KIND_TO_NATURE[k], "source_system": "s1"}
                for i, k in enumerate(KIND_LABELS[:6] * 2)
            ]
            tr.write_text("\n".join(json.dumps(r) for r in samples) + "\n", encoding="utf-8")
            va.write_text("\n".join(json.dumps(r) for r in samples[:6]) + "\n", encoding="utf-8")

            import os
            env = dict(os.environ, ALERTFOLD_DATA_DIR=str(root))
            proc = subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve().parent / "train_multitask.py"),
                    "--classify-only",
                    "--dummy-backbone",
                    "--train-templates", str(tr),
                    "--val-templates", str(va),
                    "--output-dir", str(out),
                    "--epochs", "1",
                    "--batch-size", "4",
                    "--num-workers", "0",
                    "--max-steps", "3",
                ],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr + proc.stdout)
            self.assertTrue((out / "best_model.pt").exists())


if __name__ == "__main__":
    unittest.main()
