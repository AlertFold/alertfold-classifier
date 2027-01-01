"""Offline unit tests for eval_grouping.py and mine_real_dedup_pairs.py."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval_grouping import _cluster_events, evaluate_timelines, score_timeline_predictions
from log_preprocessor import LogPreprocessor
from mine_real_dedup_pairs import (
    _dedup_skeleton,
    _has_meaningful_diff,
    mine_from_formats,
    mine_from_timelines,
)


class TestEvalGrouping(unittest.TestCase):
    def test_cluster_events_emb_and_tfidf_progression(self) -> None:
        events = [
            {"time": "2025-01-01T00:00:00Z", "host": "h1", "service": "checkout", "text": "timeout checkout", "issue": "i1"},
            {"time": "2025-01-01T00:02:00Z", "host": "h1", "service": "checkout", "text": "timeout checkout again", "issue": "i1"},
            {"time": "2025-01-01T00:03:00Z", "host": "h2", "service": "ad", "text": "disk full on ad", "issue": "i2"},
            {"time": "2025-01-01T00:04:00Z", "host": "h2", "service": "ad", "text": "healthy probe ok", "issue": None},
        ]
        vecs = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.98, 0.1, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
        for method in ("emb_time", "tfidf_time"):
            pred = _cluster_events(
                events,
                method=method,
                window_secs=900.0,
                depends_on={},
                sim_threshold=0.7,
                decay_per_min=0.005,
                vectors=vecs,
            )
            self.assertEqual(pred[0], pred[1])
            self.assertNotEqual(pred[0], pred[2])
            self.assertNotEqual(pred[2], pred[3])

    def test_score_timeline_predictions_separates_noise(self) -> None:
        truth = ["i1", "i1", "i2", None, None]
        pred = [0, 0, 1, 0, 2]
        sc = score_timeline_predictions(truth, pred)
        self.assertEqual(sc["tp"], 1)
        self.assertEqual(sc["fp"], 2)  # noise[3] falsely merged with truth[0] and truth[1]
        self.assertEqual(sc["fn"], 0)
        self.assertEqual(sc["noise_total"], 2)
        self.assertEqual(sc["noise_attached"], 1)
        self.assertEqual(sc["assigned_total"], 3)
        self.assertAlmostEqual(sc["ari"], 1.0)

    def test_evaluate_timelines_skips_unassigned(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "tls.jsonl"
            rows = [
                {
                    "source": "demo-labeled",
                    "events": [
                        {"type": "alert", "time": "2025-01-01T00:00:00Z", "service": "api", "host": "h1", "text": "api error timeout", "issue": "i1"},
                        {"type": "alert", "time": "2025-01-01T00:01:00Z", "service": "api", "host": "h1", "text": "api error timeout retry", "issue": "i1"},
                        {"type": "alert", "time": "2025-01-01T00:02:00Z", "service": "db", "host": "h2", "text": "normal backup ok", "issue": None},
                    ],
                    "depends_on": {},
                },
                {
                    "source": "demo-unlabeled",
                    "events": [
                        {"type": "alert", "time": "2025-01-01T00:00:00Z", "service": "web", "host": "h3", "text": "some event", "issue": None},
                    ],
                    "depends_on": {},
                },
            ]
            p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            rep = evaluate_timelines(p, methods=["service_time", "hybrid_meta_tfidf"], event_types={"alert"})
            self.assertEqual(rep["timelines_evaluated"], 1)
            self.assertEqual(rep["timelines_skipped_no_issue_labels"], 1)
            self.assertEqual(rep["results"]["service_time"]["overall"]["pair_f1"], 1.0)
            self.assertEqual(rep["results"]["service_time"]["overall"]["noise_attach_rate"], 0.0)


class TestMineRealDedupPairs(unittest.TestCase):
    def setUp(self) -> None:
        self.pp = LogPreprocessor()

    def test_skeleton_collapses_known_false_negatives(self) -> None:
        cases = [
            (
                "ait-ads",
                "sshd: insecure connection attempt (scan). Jan 18 12:17:15 webserver sshd[25473]: Did not receive identification string from 172.17.130.196 port 52341",
                "sshd: insecure connection attempt (scan). Jan 24 03:57:04 mail sshd[4092]: Did not receive identification string from 172.19.131.174 port 44123",
            ),
            (
                "rcaeval",
                "[Recv ListRecommendations] product_ids=['0PUK6V6EV0', '6E92ZMYYFZ', '2ZYFJ3GM2N']",
                "[Recv ListRecommendations] product_ids=['66VCHSJNUP', 'L9ECAV7KIM', '1YMWWN1N4O']",
            ),
            (
                "itbench-lite",
                "[Normal] Spawned (Schedule/otel-demo-ad-jvm-chaos): Create new object: otel-demo-ad-jvm-chaos-qvkxm",
                "[Normal] Spawned (Schedule/otel-demo-ad-jvm-chaos): Create new object: otel-demo-ad-jvm-chaos-xlfcn",
            ),
            (
                "ait-ads",
                "PAM: Login session opened. Jan 15 06:53:50 mail sshd[9296]: pam_unix(sshd:session): session opened for user phopkins by (uid=0)",
                "PAM: Login session opened. Jan 27 06:39:22 mail sshd[29533]: pam_unix(sshd:session): session opened for user gmarsh by (uid=0)",
            ),
            (
                "ait-ads",
                "User successfully changed UID. Jan 24 04:37:40 intranet-server su[27950]: + /dev/pts/1 www-data:jhall",
                "User successfully changed UID. Jan 17 11:58:17 intranet-server su[20749]: + /dev/pts/2 www-data:gmorgan",
            ),
            (
                "ait-ads",
                "syslog: User authentication failure. Jan 19 10:13:22 jonesmorgan-mail HORDE: [horde] FAILED LOGIN for susan.gregory to horde (192.168.1.1)",
                "syslog: User authentication failure. Jan 15 08:46:53 rogersturnbull-mail HORDE: [horde] FAILED LOGIN for jennifer.villegas to horde (10.0.0.2)",
            ),
        ]
        for src, a, b in cases:
            sa = _dedup_skeleton(self.pp.mask_message(a), src)
            sb = _dedup_skeleton(self.pp.mask_message(b), src)
            self.assertEqual(sa, sb, f"Expected equal skeleton for {src}:\n  A: {sa}\n  B: {sb}")
            self.assertFalse(_has_meaningful_diff(sa, sb))

    def test_skeleton_preserves_distinct_events(self) -> None:
        a = "[Normal] Created (Pod/jaeger-collector-7bc97cc4bc-64pdb): Created container: otc-container"
        b = "[Normal] Started (Pod/jaeger-collector-7bc97cc4bc-64pdb): Started container otc-container"
        sa = _dedup_skeleton(self.pp.mask_message(a), "itbench-lite")
        sb = _dedup_skeleton(self.pp.mask_message(b), "itbench-lite")
        self.assertNotEqual(sa, sb)
        self.assertTrue(_has_meaningful_diff(sa, sb))

    def test_mine_from_timelines_rejects_false_negative_pair(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "tls.jsonl"
            tl = {
                "source": "rcaeval",
                "license": "MIT",
                "incident_id": "inc-1",
                "events": [
                    {"service": "rec", "text": "[Recv ListRecommendations] product_ids=['0PUK6V6EV0', '6E92ZMYYFZ']"},
                    {"service": "rec", "text": "[Recv ListRecommendations] product_ids=['66VCHSJNUP', 'L9ECAV7KIM']"},
                    {"service": "rec", "text": "[Normal] Failed loading recommendation cache from redis backend"},
                ],
            }
            p.write_text(json.dumps(tl) + "\n", encoding="utf-8")
            pairs = mine_from_timelines(p, self.pp, max_repeats=10, max_same_svc_neg=10, max_overlap_neg=10, seed=1)
            negs = [x for x in pairs if x["score"] == 0.0]
            for x in negs:
                self.assertFalse("ListRecommendations" in x["a"] and "ListRecommendations" in x["b"])

    def test_format_firing_resolved_shares_entities_and_polarity(self) -> None:
        formats_path = Path(__file__).resolve().parent.parent / "data/formats.toml"
        pairs, _rej = mine_from_formats(formats_path, self.pp, max_variants=10, seed=42)
        fr = [x for x in pairs if x["pair_type"] == "format_firing_resolved"]
        self.assertGreaterEqual(len(fr), 15)
        for row in fr:
            self.assertEqual(row["score"], 0.9)
            self.assertNotEqual(row["a"], row["b"])
            if "Garbage Collect Datastore '" in row["a"]:
                ds_a = row["a"].split("Datastore '")[1].split("'")[0]
                ds_b = row["b"].split("Datastore '")[1].split("'")[0]
                self.assertEqual(ds_a, ds_b)
            if "Verify Datastore '" in row["a"]:
                ds_a = row["a"].split("Datastore '")[1].split("'")[0]
                ds_b = row["b"].split("Datastore '")[1].split("'")[0]
                self.assertEqual(ds_a, ds_b)


if __name__ == "__main__":
    unittest.main()
