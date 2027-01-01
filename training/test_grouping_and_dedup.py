"""Offline unit tests for eval_grouping.py and mine_real_dedup_pairs.py."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval_grouping import (
    _cluster_events,
    _service_match,
    evaluate_timelines,
    score_timeline_predictions,
)
from log_preprocessor import LogPreprocessor
from mine_real_dedup_pairs import (
    _dedup_skeleton,
    _has_meaningful_diff,
    _opposite_polarity,
    _repeat_has_semantic_conflict,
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
        for method in ("emb_time", "tfidf_time", "hybrid_meta_emb"):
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

    def test_cluster_events_handles_unsorted_timestamps(self) -> None:
        events = [
            {"time": "2025-01-01T00:05:00Z", "host": "h1", "service": "api", "text": "a"},
            {"time": "2025-01-01T00:00:00Z", "host": "h1", "service": "api", "text": "b"},
            {"time": "2025-01-01T00:30:00Z", "host": "h1", "service": "api", "text": "c"},
        ]
        pred = _cluster_events(
            events,
            method="service_time",
            window_secs=600.0,
            depends_on={},
            sim_threshold=0.5,
            decay_per_min=0.0,
        )
        self.assertEqual(pred[0], pred[1])
        self.assertNotEqual(pred[0], pred[2])

    def test_service_match_respects_segment_boundaries(self) -> None:
        self.assertFalse(_service_match("ad", "load-generator", set()))
        self.assertFalse(_service_match("ad", "address", set()))
        self.assertFalse(_service_match("su", "sudo", set()))
        self.assertTrue(_service_match("cart", "cart-service", set()))
        self.assertTrue(_service_match("ad", "ad-pod-1", set()))
        edges = {("frontend-proxy-service-1", "checkout-service-1"), ("checkout-service-1", "frontend-proxy-service-1")}
        self.assertTrue(_service_match("frontend-proxy", "checkout", edges))
        self.assertFalse(_service_match("ad", "checkout", edges))
        self.assertFalse(_service_match("service", "ad-service-1", set()))
        ns_edges = {("otel-demo-namespace-1", "ad-deployment-1"), ("ad-deployment-1", "otel-demo-namespace-1")}
        self.assertFalse(_service_match("otel-demo", "ad", ns_edges))

    def test_cluster_events_max_duration_and_zero_vec_centroid(self) -> None:
        evs = [{"time": i * 600, "host": "h1", "service": "api", "text": f"e{i}"} for i in range(6)]
        # Unbounded sliding gap chains all 6 into one cluster; max_duration=1500s splits into 2.
        unbounded = _cluster_events(evs, method="time_window", window_secs=900, depends_on={}, sim_threshold=0.5, decay_per_min=0)
        bounded = _cluster_events(evs, method="time_window", window_secs=900, max_duration_secs=1500, depends_on={}, sim_threshold=0.5, decay_per_min=0)
        self.assertEqual(len(set(unbounded)), 1)
        self.assertEqual(len(set(bounded)), 2)

        # Empty/OOV vector must not corrupt an existing cluster centroid in hybrid mode.
        ev_oov = [
            {"time": 0, "host": "h1", "service": "api", "text": "hello"},
            {"time": 10, "host": "h1", "service": "api", "text": ""},
            {"time": 20, "host": "h1", "service": "api", "text": "hello"},
        ]
        vecs = np.array([[1.0, 0.0], [0.0, 0.0], [1.0, 0.0]], dtype=np.float32)
        pred = _cluster_events(ev_oov, method="hybrid_meta_emb", window_secs=900, depends_on={}, sim_threshold=0.45, decay_per_min=0.005, vectors=vecs)
        self.assertEqual(pred, [0, 1, 0])

    def test_evaluate_timelines_handles_empty_tfidf_vocab(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "tls.jsonl"
            p.write_text(
                json.dumps({
                    "source": "punct",
                    "events": [
                        {"type": "alert", "time": "2025-01-01T00:00:00Z", "service": "api", "host": "h1", "text": "... --- !!!", "issue": "i1"},
                        {"type": "alert", "time": "2025-01-01T00:01:00Z", "service": "api", "host": "h1", "text": "### ???", "issue": "i1"},
                    ],
                }) + "\n",
                encoding="utf-8",
            )
            rep = evaluate_timelines(p, methods=["tfidf_time", "hybrid_meta_tfidf"], event_types={"alert"})
            self.assertEqual(rep["timelines_evaluated"], 1)

    def test_score_timeline_predictions_matches_bruteforce_and_single_issue_ari(self) -> None:
        truth = ["i1", "i1", "i2", "i2", "i3", None, None, None]
        pred = [0, 0, 1, 0, 2, 0, 1, 3]
        sc = score_timeline_predictions(truth, pred)
        # Brute-force reference
        tp = fp = fn = 0
        for i in range(len(truth)):
            for j in range(i + 1, len(truth)):
                st = (truth[i] is not None) and (truth[j] is not None) and (truth[i] == truth[j])
                sp = pred[i] == pred[j]
                if st and sp:
                    tp += 1
                elif (not st) and sp and (truth[i] is not None or truth[j] is not None):
                    fp += 1
                elif st and not sp:
                    fn += 1
        self.assertEqual((sc["tp"], sc["fp"], sc["fn"]), (tp, fp, fn))
        self.assertEqual(sc["noise_attached"], 2)
        self.assertIsNotNone(sc["ari"])
        # Single-issue timeline must return ari=None instead of misleading 1.0
        single = score_timeline_predictions(["i1", "i1", None, None], [0, 0, 0, 0])
        self.assertIsNone(single["ari"])
        self.assertEqual(single["unique_issues"], 1)
        self.assertEqual(single["noise_attached"], 2)

    def test_evaluate_timelines_requires_embedder_for_emb_methods(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "tls.jsonl"
            p.write_text(
                json.dumps({"source": "s", "events": [{"type": "alert", "time": "2025-01-01T00:00:00Z", "text": "x", "issue": "i1"}]}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                evaluate_timelines(p, methods=["hybrid_meta_emb"])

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
            (
                "ait-ads",
                'Multiple web server 400 error codes from same source ip. cloud.dmz.flores.wheeler.biz:80 10.38.243.125 - - [30/Jan/2022:07:56:09 +0000] "GET /a HTTP/1.1" 404 123',
                'Multiple web server 400 error codes from same source ip. 192.168.130.77 - - [18/Jan/2022:12:17:29 +0000] "GET /HNAP1 HTTP/1.1" 403 456',
            ),
            (
                "ait-ads",
                'Web server 400 error code. cloud.dmz.flores.wheeler.biz:443 10.38.243.24 - - [28/Jan/2022:13:38:01 +0000] "PROPFIND /remote.php/dav HTTP/1.1" 404 3859 "-" "Mozilla/5.0"',
                'Web server 400 error code. 172.17.130.196 - - [18/Jan/2022:12:17:50 +0000] "GET /036457d.html HTTP/1.1" 404 363 "https://intranet.price.fox.org" "WPScan v3.8.20"',
            ),
        ]
        for src, a, b in cases:
            sa = _dedup_skeleton(self.pp.mask_message(a), src)
            sb = _dedup_skeleton(self.pp.mask_message(b), src)
            self.assertEqual(sa, sb, f"Expected equal skeleton for {src}:\n  A: {sa}\n  B: {sb}")
            self.assertFalse(_has_meaningful_diff(sa, sb))

    def test_repeat_semantic_conflict_and_opposite_polarity(self) -> None:
        self.assertTrue(
            _repeat_has_semantic_conflict(
                '127.0.0.6 - - [23/Jan/2024:23:24:51 +0800] "GET /api/v1/adminbasicservice/adminbasic/prices HTTP/1.1" 200 1',
                '127.0.0.6 - - [23/Jan/2024:23:24:52 +0800] "GET /api/v1/admintravelservice/admintravel HTTP/1.1" 200 2',
            )
        )
        self.assertTrue(
            _repeat_has_semantic_conflict(
                "ERROR dispatcherServlet : 500 Internal Server Error",
                "ERROR dispatcherServlet : 503 Service Unavailable",
            )
        )
        self.assertTrue(
            _repeat_has_semantic_conflict(
                '127.0.0.6 - - [23/Jan/2024:23:24:51 +0800] "GET /api/v1/orders HTTP/1.1" 200 1',
                '127.0.0.6 - - [23/Jan/2024:23:24:52 +0800] "POST /api/v1/orders HTTP/1.1" 200 2',
            )
        )
        self.assertFalse(
            _repeat_has_semantic_conflict(
                "RequestErrorRate in checkout above 0 (current: 0.77)",
                "RequestErrorRate in checkout above 0 (current: 0.39)",
            )
        )

    def test_mine_from_timelines_hash_matches_preprocessor(self) -> None:
        from log_preprocessor import template_hash
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "tls.jsonl"
            tl = {
                "source": "rcaeval",
                "license": "MIT",
                "incident_id": "inc-h",
                "events": [
                    {"service": "s", "template_hash": "stale_hash_1234", "text": "set cookie674031b1768f350001151550"},
                    {"service": "s", "template_hash": "stale_hash_1234", "text": "set cookie67402b83768f350001150270"},
                    {"service": "s", "template_hash": "stale_hash_9999", "text": "RequestErrorRate checkout above 0 (current: 0.77)"},
                    {"service": "s", "template_hash": "stale_hash_9999", "text": "RequestErrorRate checkout above 0 (current: 0.39)"},
                ],
            }
            p.write_text(json.dumps(tl) + "\n", encoding="utf-8")
            pairs = mine_from_timelines(p, self.pp, max_repeats=10, max_same_svc_neg=10, max_overlap_neg=10, seed=1)
            for row in pairs:
                self.assertEqual(row["template_hash_a"], template_hash(self.pp.mask_message(row["a"])))
                self.assertEqual(row["template_hash_b"], template_hash(self.pp.mask_message(row["b"])))
                self.assertNotIn("stale_hash", row["template_hash_a"])
        self.assertTrue(
            _opposite_polarity(
                "[Normal] Applied (StressChaos/otel-demo-ad-cpu-stress-abc12): Successfully apply chaos",
                "[Normal] Recovered (StressChaos/otel-demo-ad-cpu-stress-abc12): Successfully recover chaos",
            )
        )
        self.assertTrue(
            _opposite_polarity(
                "[Warning] Failed (NetworkChaos/otel-demo-checkout-partition-xyz99): Failed to inject",
                "[Normal] Recovered (NetworkChaos/otel-demo-checkout-partition-xyz99): Successfully recover chaos",
            )
        )

    def test_shared_negative_hubness_cap(self) -> None:
        from collections import Counter
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "tls.jsonl"
            # Make all share several common tokens so both miners compete heavily
            events = [
                {"service": "svc", "text": f"[Normal] Component action_{chr(97+i)} phase_{chr(110+i)} executed handler on cluster resource"}
                for i in range(12)
            ]
            p.write_text(json.dumps({"source": "rcaeval", "license": "MIT", "incident_id": "i1", "events": events}) + "\n", encoding="utf-8")
            pairs = mine_from_timelines(p, self.pp, max_repeats=0, max_same_svc_neg=20, max_overlap_neg=20, max_neg_per_skel=3, seed=7)
            hub: Counter[str] = Counter()
            for r in pairs:
                if r["score"] == 0.0:
                    hub[r["template_hash_a"]] += 1
                    hub[r["template_hash_b"]] += 1
            if hub:
                self.assertLessEqual(hub.most_common(1)[0][1], 3)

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
