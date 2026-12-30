"""Unit tests for training/mine_hard_examples.py (CPU-only)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import mine_hard_examples as mhe
from log_preprocessor import LogPreprocessor


class TestMineHardExamples(unittest.TestCase):
    def test_ranking_rare_quota_dedup_and_human_exclusion(self) -> None:
        pp = LogPreprocessor()
        labels = ["down", "errors", "slow", "other", "success"]
        rows = [
            {"template_hash": "h_hi_conf", "raw_message": "clear outage node down", "kind": "down", "source": "s1"},
            {"template_hash": "h_tight_common", "raw_message": "api latency spike elevated", "kind": "slow", "source": "s1"},
            {"template_hash": "h_tight_dup", "raw_message": "api latency spike elevated now", "kind": "slow", "source": "s1"},
            {"template_hash": "h_rare_border", "raw_message": "scheduled maintenance test notice", "kind": "other", "source": "s2"},
            {"template_hash": "h_human_done", "raw_message": "db pool exhausted timeout", "kind": "errors", "source": "s2"},
        ]
        probs = np.array(
            [
                [0.98, 0.01, 0.01, 0.0, 0.0],   # margin=0.97
                [0.45, 0.44, 0.11, 0.0, 0.0],   # margin=0.01, common
                [0.46, 0.44, 0.10, 0.0, 0.0],   # margin=0.02, near-dup of h_tight_common
                [0.05, 0.40, 0.05, 0.50, 0.0],  # margin=0.10, touches_rare_8 (other)
                [0.50, 0.50, 0.0, 0.0, 0.0],    # margin=0.00, human excluded
            ],
            dtype=np.float32,
        )

        with tempfile.TemporaryDirectory() as tmp:
            cache_p = Path(tmp) / "panel_cache.jsonl"
            cache_p.write_text(
                "\n".join(
                    [
                        json.dumps({"item_hash": "h_human_done", "annotator_name": "human:alice", "prompt_tag": "v3", "result": {"label": "errors"}}),
                        json.dumps({"item_hash": "h_undone", "annotator_name": "human", "prompt_tag": "v3", "result": {"label": "down"}}),
                        json.dumps({"item_hash": "h_undone", "annotator_name": "human", "prompt_tag": "v3", "tombstone": True}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            excluded = mhe.load_human_reviewed_hashes(cache_p)
            self.assertEqual(excluded, {"h_human_done"})

        scored = mhe.score_candidates(rows, probs, labels, pp, excluded_hashes=excluded)
        ids_scored = {r["template_hash"] for r in scored}
        self.assertNotIn("h_human_done", ids_scored)

        selected = mhe.select_hard_examples(scored, top_k=3, rare_quota=1, dedup_similar=0.75)
        sel_ids = [r["template_hash"] for r in selected]
        self.assertEqual(len(sel_ids), 3)
        self.assertIn("h_rare_border", sel_ids)   # rare quota honored
        self.assertIn("h_tight_common", sel_ids)  # smallest non-excluded margin
        self.assertNotIn("h_tight_dup", sel_ids)  # near-dup dropped

        # Determinism check
        selected2 = mhe.select_hard_examples(scored, top_k=3, rare_quota=1, dedup_similar=0.75)
        self.assertEqual([r["template_hash"] for r in selected2], sel_ids)

        summary = mhe.summarize_mined(selected)
        self.assertEqual(summary["selected"], 3)
        self.assertEqual(summary["rare_8_coverage"]["other"], 1)

    def test_raw_only_rows_leave_masked(self) -> None:
        rows = [{"raw_message": "login failed password=hunter2 from 10.1.2.3", "kind": "errors"}]
        scored = mhe.score_candidates(rows, np.array([[0.6, 0.4]]), ["errors", "down"], LogPreprocessor())
        self.assertNotIn("hunter2", scored[0]["text"])
        self.assertNotIn("10.1.2.3", scored[0]["text"])

    def test_reserved_common_rows_do_not_use_the_rare_quota(self) -> None:
        def row(name: str, label: str, margin: float, rare: bool) -> dict:
            return {"template_hash": name, "text": name, "label": label, "margin": margin, "entropy": 1.0, "touches_rare_8": rare}

        scored = [row(f"c{i}", "errors", 0.1, False) for i in range(6)] + [row(f"r{i}", "other", 0.5, True) for i in range(4)]
        picked = mhe.select_hard_examples(scored, top_k=6, rare_quota=3, reserve_kinds={"errors": 2})
        self.assertEqual(sum(r["touches_rare_8"] for r in picked), 3)

    def test_masked_template_preferred_and_reserve_kinds(self) -> None:
        pp = LogPreprocessor()
        rows = [
            {"template_hash": "h1", "raw_message": "token Bearer secret123 expired", "masked_template": "token <TOKEN> expired", "kind": "action-needed"},
            {"template_hash": "h2", "raw_message": "routine error spike", "masked_template": "routine error spike", "kind": "errors"},
        ]
        # h2 has tighter margin so pure margin mining would pick h2 unless action-needed is reserved.
        probs = np.zeros((2, 22), dtype=np.float32)
        probs[0, 0] = 0.90; probs[0, 1] = 0.10
        probs[1, 0] = 0.51; probs[1, 1] = 0.49
        scored = mhe.score_candidates(rows, probs, ["errors", "down"] + [f"k{i}" for i in range(20)], pp)
        picked = mhe.select_hard_examples(scored, top_k=1, reserve_kinds=mhe.parse_reserve_kinds("action-needed:1"))
        self.assertEqual([r["template_hash"] for r in picked], ["h1"])
        self.assertEqual(picked[0]["text"], "token <TOKEN> expired")
        self.assertNotIn("secret123", picked[0]["text"])


if __name__ == "__main__":
    unittest.main()
