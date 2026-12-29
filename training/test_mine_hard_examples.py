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

        selected = mhe.select_hard_examples(scored, top_k=2, rare_quota=1, dedup_similar=0.75)
        sel_ids = [r["template_hash"] for r in selected]
        self.assertEqual(len(sel_ids), 2)
        self.assertIn("h_rare_border", sel_ids)   # rare quota honored
        self.assertIn("h_tight_common", sel_ids)  # smallest non-excluded margin
        self.assertNotIn("h_tight_dup", sel_ids)  # near-dup dropped

        # Determinism check
        selected2 = mhe.select_hard_examples(scored, top_k=2, rare_quota=1, dedup_similar=0.75)
        self.assertEqual([r["template_hash"] for r in selected2], sel_ids)

        summary = mhe.summarize_mined(selected)
        self.assertEqual(summary["selected"], 2)
        self.assertEqual(summary["rare_8_coverage"]["other"], 1)


if __name__ == "__main__":
    unittest.main()
