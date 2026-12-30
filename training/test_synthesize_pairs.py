"""CPU-only unit tests for training/synthesize_pairs.py (mocked qwen4 HTTP, zero GPU)."""

from __future__ import annotations

import http.server
import json
import tempfile
import tomllib
import threading
import unittest
from pathlib import Path
from typing import Any

import split_dataset as sd
import synthesize_pairs as sp
from log_preprocessor import LogPreprocessor


def _dedup_payload(i: int) -> dict[str, Any]:
    return {
        "firing_text": f"Backup job nightly-{i} failed on host app-{i} (10.0.0.{i % 200 + 1}): timeout",
        "paraphrase_text": f"Nightly backup nightly-{i} failed with timeout on app-{i} at 10.0.0.{i % 200 + 1}",
        "cross_tool_paraphrase_text": f"Cronicle Job Failed: nightly-{i} on app-{i} Error: connection timed out",
        "resolved_text": f"Backup job nightly-{i} succeeded on host app-{i} (10.0.0.{i % 200 + 1})",
        "distinct_negative_text": f"Host app-{i} CPU load average exceeded 12.5 for 10 minutes",
    }


def _issue_payload(i: int) -> dict[str, Any]:
    services = ["checkout", "billing", "orders", "auth", "search", "catalog", "ledger", "notify", "profile", "gateway"]
    db_faults = ["connection slots reserved", "wal archive backlog", "lock wait timeout", "deadlock detected", "temp space exhausted", "replication lag high", "checkpoint stalled", "buffer cache miss", "vacuum wraparound risk", "max connections reached"]
    api_faults = ["sql acquire timeout", "grpc deadline exceeded", "thread pool saturated", "circuit breaker tripped", "retry storm detected", "queue overflow error", "oom kill imminent", "worker exit abnormal", "heap gc pause", "socket hangup error"]
    svc = services[i % len(services)]
    dbf = db_faults[i % len(db_faults)]
    apf = api_faults[i % len(api_faults)]
    return {
        "incident_summary": f"{svc} {dbf} cascading to API and ingress.",
        "root_kind": "capacity",
        "positive_events": [
            {"layer": "db", "format": "db_log", "kind": "capacity", "raw_log": f"postgres {svc}: {dbf} on node 10.1.0.{i + 1}"},
            {"layer": "api", "format": "json_log", "kind": "errors", "raw_log": f"{svc} service: {apf} handling request"},
            {"layer": "ingress", "format": "nginx", "kind": "errors", "raw_log": f"nginx upstream {svc}: 504 gateway timeout to 10.2.0.{i + 1}:8080"},
            {"layer": "k8s", "format": "k8s_event", "kind": "redundancy", "raw_log": f"Deployment {svc} readiness probe failed, 1/3 replicas ready"},
            {"layer": "ops", "format": "syslog", "kind": "success", "raw_log": f"healthcheck cron tick {svc} completed successfully"},
        ],
        "hard_negatives": [
            {"unrelated_root_cause": "auth brute force", "layer": "db", "format": "db_log", "kind": "attack", "raw_log": f"postgres {svc}: repeated failed login brute force from 198.51.100.{i + 1}"},
            {"unrelated_root_cause": "tls expiry", "layer": "api", "format": "json_log", "kind": "deadline", "raw_log": f"{svc}: client TLS certificate expires in {i + 2} days"},
            {"unrelated_root_cause": "config reload", "layer": "ingress", "format": "nginx", "kind": "deploy-failed", "raw_log": f"nginx {svc}: config reload failed, keeping previous config"},
            {"unrelated_root_cause": "image update", "layer": "k8s", "format": "k8s_event", "kind": "available", "raw_log": f"Watchtower {svc}: new image v2.4.{i} available"},
            {"unrelated_root_cause": "disk smart", "layer": "db", "format": "db_log", "kind": "hardware", "raw_log": f"nvme0n1 {svc}: SMART uncorrectable media error detected"},
            {"unrelated_root_cause": "cron skip", "layer": "ops", "format": "syslog", "kind": "job-failed", "raw_log": f"logrotate {svc}: weekly archive job exited with code 2"},
        ],
    }


class _MockQwenServer:
    def __init__(self, handler_fn: Any) -> None:
        self.calls = 0
        parent = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                parent.calls += 1
                resp_obj = handler_fn(parent.calls, body)
                raw = json.dumps(resp_obj).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        self.server = http.server.HTTPServer(("127.0.0.1", 0), _Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


class TestSynthesizePairs(unittest.TestCase):
    def test_format_catalog_covers_all_formats(self) -> None:
        data = tomllib.loads(sp.DEFAULT_FORMATS_PATH.read_text(encoding="utf-8"))
        expected = sum(len(t["formats"]) for t in data["tool"]) + sum(len(data["support"][k]) for k in ("before", "after"))
        self.assertGreater(expected, 151)
        self.assertEqual(len(sp.load_format_catalog()), expected)

    def test_dedup_assembly_cache_resume_and_malformed_drop(self) -> None:
        pp = LogPreprocessor()
        catalog = sp.load_format_catalog()
        seeds = sp._build_dedup_seeds(catalog, count=4, seed=7)

        def _respond(call_n: int, body: dict[str, Any]) -> dict[str, Any]:
            # Force malformed output for seed #1 on all attempts to verify retry + drop counter.
            prompt = body["messages"][1]["content"]
            if "Format A (" in prompt and seeds[0]["seed_formats"][0].split("::")[0] in prompt and call_n <= 4:
                return {"choices": [{"message": {"content": "{not valid json"}}]}
            idx = sum(1 for ch in prompt if ch == ":") % 90 + call_n
            return {"choices": [{"message": {"content": json.dumps(_dedup_payload(idx))}}]}

        srv = _MockQwenServer(_respond)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                cache_p = Path(tmp) / "dedup_cache.jsonl"
                recs, st1 = sp._run_pool(
                    seeds,
                    prompt_tag=sp.DEDUP_PROMPT_TAG,
                    model_cfg={"model": "mock-qwen4"},
                    url=srv.url,
                    headers={},
                    system_prompt="sys",
                    schema=sp.DEDUP_V2_SCHEMA,
                    schema_name="dedup_synthesis_v2",
                    validator_cls=sp.DedupSynthesisV2,
                    post_validator=sp.validate_dedup_v2,
                    cache_path=cache_p,
                    parallel=1,
                    temperature=0.7,
                    retries=1,
                )
                self.assertEqual(st1["generated"], 3)
                self.assertEqual(st1["dropped_malformed"], 1)
                calls_after_run1 = srv.calls

                pairs, pstats = sp.assemble_dedup_records(recs, pp, max_pairs_per_template=8)
                self.assertEqual(set(pstats["by_score"]), {"0.0", "0.9", "1.0"})
                self.assertIn("cross_tool_paraphrase", pstats["by_type"])
                self.assertIn("firing_resolved", pstats["by_type"])
                self.assertIn("hard_negative_distinct", pstats["by_type"])
                self.assertTrue(all(p["template_hash_a"] and p["template_hash_b"] and p["incident_id"] for p in pairs))

                # Second run on cached 3 seeds MUST make 0 extra HTTP calls.
                recs2, st2 = sp._run_pool(
                    seeds[1:],
                    prompt_tag=sp.DEDUP_PROMPT_TAG,
                    model_cfg={"model": "mock-qwen4"},
                    url=srv.url,
                    headers={},
                    system_prompt="sys",
                    schema=sp.DEDUP_V2_SCHEMA,
                    schema_name="dedup_synthesis_v2",
                    validator_cls=sp.DedupSynthesisV2,
                    post_validator=sp.validate_dedup_v2,
                    cache_path=cache_p,
                    parallel=1,
                    temperature=0.7,
                    retries=1,
                )
                self.assertEqual(st2["cache_hits"], 3)
                self.assertEqual(st2["generated"], 0)
                self.assertEqual(srv.calls, calls_after_run1)
                self.assertEqual(len(recs2), 3)
        finally:
            srv.close()

    def test_issue_pairs_incident_id_and_zero_leakage_split(self) -> None:
        pp = LogPreprocessor()
        catalog = sp.load_format_catalog()
        seeds = sp._build_issue_seeds(catalog, count=10, seed=11)
        recs = [
            {
                "seed_id": s["seed_id"],
                "prompt_tag": sp.ISSUE_PROMPT_TAG,
                "model_id": "mock-qwen4",
                "source_system": "synth:issue",
                "seed_formats": s["seed_formats"],
                "parsed": _issue_payload(i),
            }
            for i, s in enumerate(seeds)
        ]
        pairs, pstats = sp.assemble_issue_records(recs, pp, seed=11, max_pairs_per_template=8)
        self.assertEqual(set(pstats["by_score"]), {"0.0", "0.15", "0.75"})
        self.assertGreater(pstats["unique_formats_covered"], 20)
        # Ensure none-nature `success` event never enters a 0.75 same_incident pair.
        for p in pairs:
            if p["score"] == 0.75:
                self.assertNotIn("completed successfully", p["a"] + p["b"])

        # Dry-run split_dataset.py confirming zero template_hash/incident_id overlap & degree <= 8.
        templates = []
        seen_h = set()
        for p in pairs:
            inc = None if p["score"] == 0.0 else p["incident_id"]
            for txt, th in ((p["a"], p["template_hash_a"]), (p["b"], p["template_hash_b"])):
                if th not in seen_h:
                    seen_h.add(th)
                    templates.append({"raw_message": txt, "template_hash": th, "kind": "errors", "incident_id": inc})
        splits = sd.split_templates(templates, val_ratio=0.20, test_ratio=0.20, seed=42)
        sd.assert_zero_leakage(splits)
        t2s = {r["template_hash"]: name for name, rows in splits.items() for r in rows}
        capped = sd.split_and_cap_pairs(pairs, t2s, max_pairs_per_template=8, label="issue_test")
        self.assertGreater(len(capped["train"]), 0)
        self.assertGreater(len(capped["val"]), 0)
        self.assertGreater(len(capped["test"]), 0)
        for split_rows in capped.values():
            deg: dict[str, int] = {}
            for p in split_rows:
                deg[p["template_hash_a"]] = deg.get(p["template_hash_a"], 0) + 1
                deg[p["template_hash_b"]] = deg.get(p["template_hash_b"], 0) + 1
            self.assertTrue(all(v <= 8 for v in deg.values()))

    def test_conditional_rare_kind_backfill_gaps(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            matched = Path(tmp) / "matched.json"
            matched.write_text(
                json.dumps(
                    {
                        "matched_by_kind": {
                            "success": 400,
                            "other": 510,
                            "available": 490,
                            "installed": 500,
                            "action-needed": 300,
                            "redundancy": 500,
                            "no-data": 480,
                            "deadline": 495,
                        }
                    }
                )
            )
            labeled = Path(tmp) / "labeled.jsonl"
            labeled.write_text(
                "\n".join(json.dumps({"template_hash": f"nd_{i}", "kind": "no-data", "row_count": 2}) for i in range(25)) + "\n"
            )
            gaps = sp.compute_rare_backfill_gaps([labeled], matched, floor=500)
            self.assertEqual(gaps["success"], 100)
            self.assertEqual(gaps["other"], 0)
            self.assertEqual(gaps["available"], 10)
            self.assertEqual(gaps["installed"], 0)
            self.assertEqual(gaps["action-needed"], 200)
            self.assertEqual(gaps["redundancy"], 0)
            self.assertEqual(gaps["no-data"], 0)  # 480 + 25 unique = 505 >= 500
            self.assertEqual(gaps["deadline"], 5)

            # High row_count on <500 unique templates MUST still trigger backfill!
            lbl_a = Path(tmp) / "lbl_a.jsonl"
            lbl_b = Path(tmp) / "lbl_b.jsonl"
            lbl_a.write_text(
                "\n".join(json.dumps({"template_hash": f"dl_{i}", "kind": "deadline", "row_count": 2}) for i in range(400)) + "\n"
            )
            # Overlap first 50 hashes across a second file -> MUST count once, not twice (total unique still 400).
            lbl_b.write_text(
                "\n".join(json.dumps({"template_hash": f"dl_{i}", "kind": "deadline", "row_count": 2}) for i in range(50)) + "\n"
            )
            g2, st2 = sp.compute_rare_backfill_stats([lbl_a, lbl_b], None, floor=500)
            self.assertEqual(g2["deadline"], 100)  # 400 unique (800 rows) -> deficit 100!
            self.assertEqual(st2["per_kind"]["deadline"]["unique_templates"], 400)
            self.assertEqual(st2["per_kind"]["deadline"]["row_count"], 800)
            self.assertEqual(st2["overlap_hashes_deduped"], 50)

            # Reaching 500 unique templates -> deficit 0 (no backfill)
            lbl_c = Path(tmp) / "lbl_c.jsonl"
            lbl_c.write_text(
                "\n".join(json.dumps({"template_hash": f"dl_{i}", "kind": "deadline", "row_count": 1}) for i in range(500)) + "\n"
            )
            g3, _ = sp.compute_rare_backfill_stats([lbl_c], None, floor=500)
            self.assertEqual(g3["deadline"], 0)

    def test_qwen4_non_thinking_and_low_thinking_payload(self) -> None:
        top_off, ext_off = sp.build_qwen4_sampling_body(None, thinking="off", temperature=0.7, max_tokens=512)
        self.assertEqual(top_off, {"temperature": 0.7, "top_p": 0.80, "presence_penalty": 1.5, "max_tokens": 512})
        self.assertEqual(ext_off["top_k"], 20)
        self.assertEqual(ext_off["min_p"], 0.0)
        self.assertEqual(ext_off["repetition_penalty"], 1.0)
        self.assertEqual(ext_off["chat_template_kwargs"], {"enable_thinking": False})
        self.assertNotIn("reasoning_effort", top_off)

        top_low, ext_low = sp.build_qwen4_sampling_body(None, thinking="low", max_tokens=1024)
        self.assertEqual(top_low["reasoning_effort"], "low")
        self.assertEqual(top_low["max_tokens"], 1024)
        self.assertEqual(ext_low["chat_template_kwargs"], {"enable_thinking": True})

        # Confirm dedup seeds rotate all 3 hard-negative directives.
        seeds = sp._build_dedup_seeds(sp.load_format_catalog(), count=20, seed=42)
        prompts = "\n".join(s["prompt"] for s in seeds)
        self.assertIn("change the failure condition completely", prompts)
        self.assertIn("target a clearly different service", prompts)
        self.assertIn("routine informational/maintenance", prompts)

    def test_build_v1_templates_precedence(self) -> None:
        import build_v1_templates as bt

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            msg = "postgres primary down on app-1"
            bf = d / "bf.jsonl"
            ar = d / "ar.jsonl"
            cs = d / "cs.jsonl"
            au = d / "au.jsonl"
            bf.write_text(json.dumps({"raw_message": msg, "kind": "other", "label_source": "backfill"}) + "\n")
            au.write_text(json.dumps({"raw_message": msg, "kind": "errors", "label_source": "auto_resolved"}) + "\n")
            cs.write_text(json.dumps({"raw_message": msg, "kind": "unreachable", "label_source": "consensus"}) + "\n")
            ar.write_text(
                json.dumps({"raw_message": msg, "kind": "down", "label_source": "human:alice", "soft_probs": {"down": 0.9, "errors": 0.1}}) + "\n"
            )
            rows, stats = bt.merge_templates(
                backfill_paths=[bf],
                auto_resolved_paths=[au],
                consensus_paths=[cs],
                arbitrated_paths=[ar],
            )
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["kind"], "down")
            self.assertEqual(rows[0]["label_source"], "human:alice")
            self.assertEqual(rows[0]["soft_probs"], {"down": 0.9, "errors": 0.1})
            self.assertGreaterEqual(stats["replaced_by_higher_priority"], 3)

    def test_audit_splits_contract_checks(self) -> None:
        import audit_splits as aus

        rare8 = aus.RARE_8_KINDS
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            for s in ("train", "val", "test"):
                t_rows = [{"template_hash": f"{s}_{k}", "kind": k, "incident_id": f"inc_{s}_{k}"} for k in rare8]
                (d / f"{s}_templates.jsonl").write_text("".join(json.dumps(r) + "\n" for r in t_rows))
                dp = [{"template_hash_a": f"{s}_success", "template_hash_b": f"{s}_other", "score": 0.9, "incident_id": f"inc_{s}_d"}]
                ip = [
                    {"template_hash_a": f"{s}_available", "template_hash_b": f"{s}_installed", "score": 0.75, "incident_id": f"inc_{s}_i"},
                    {"template_hash_a": f"{s}_no-data", "template_hash_b": f"{s}_deadline", "score": 0.15, "incident_id": f"inc_{s}_i"},
                ]
                (d / f"{s}_dedup_pairs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in dp))
                (d / f"{s}_issue_pairs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in ip))

            ok, rep = aus.audit_splits(d, max_pairs_per_template=8, rare_min=3, strict_rare=False)
            self.assertTrue(ok, rep["failures"])

            # Unexpected score (0.42 in issue_pairs) -> FAIL
            with (d / "test_issue_pairs.jsonl").open("a") as f:
                f.write(json.dumps({"template_hash_a": "x1", "template_hash_b": "x2", "score": 0.42}) + "\n")
            ok_sc, rep_sc = aus.audit_splits(d, max_pairs_per_template=8, rare_min=3, strict_rare=False)
            self.assertFalse(ok_sc)
            self.assertTrue(any("unexpected score" in msg for msg in rep_sc["failures"]))

            # Pair cap violation (> 8 pairs for same hash) -> FAIL
            with (d / "train_dedup_pairs.jsonl").open("a") as f:
                for i in range(9):
                    f.write(json.dumps({"template_hash_a": "hot_h", "template_hash_b": f"n_{i}", "score": 1.0}) + "\n")
            ok_cap, rep_cap = aus.audit_splits(d, max_pairs_per_template=8, rare_min=3, strict_rare=False)
            self.assertFalse(ok_cap)
            self.assertTrue(any("exceed max 8" in msg for msg in rep_cap["failures"]))

    def test_issue_cluster_bundle_validation_and_archetype_rotation(self) -> None:
        pp = LogPreprocessor()
        seeds = sp._build_issue_seeds(sp.load_format_catalog(), count=24, seed=9)
        archetypes = {ln.split(": ", 1)[1] for s in seeds for ln in s["prompt"].splitlines() if ln.startswith("- archetype:")}
        angles = {ln.split(": ", 1)[1] for s in seeds for ln in s["prompt"].splitlines() if ln.startswith("Hard-negative angle to include:")}
        self.assertEqual(len(archetypes), 12)
        self.assertEqual(len(angles), 6)

        # Ensure schema omits minItems/maxItems and excludes success/other from incident_alerts.kind
        inc_enum = sp.ISSUE_CLUSTER_JSON_SCHEMA["properties"]["incident_alerts"]["items"]["properties"]["kind"]["enum"]
        self.assertNotIn("success", inc_enum)
        self.assertNotIn("other", inc_enum)
        self.assertNotIn("minItems", sp.ISSUE_CLUSTER_JSON_SCHEMA["properties"]["incident_alerts"])

        # Valid 2-bundle unpack -> 0.75 / 0.15 / 0.0 with Jaccard <= 0.80 & anchor overlap
        def _bundle(svc: str, host: str, fmts: list[str]) -> dict[str, Any]:
            return {
                "root_cause_chain": f"Disk full on {host} stalled writes for {svc} and triggered ingress timeouts.",
                "shared_anchors": {"environment": "prod", "primary_service": svc, "host_or_node": host},
                "incident_alerts": [
                    {"format_name": fmts[0], "layer": "storage", "service": svc, "kind": "capacity", "text": f"{host} /var/lib/postgresql disk usage reached 99% free space exhausted"},
                    {"format_name": fmts[1], "layer": "database", "service": svc, "kind": "errors", "text": f"postgresql on {host} stalled WAL flush awaiting write sync"},
                    {"format_name": fmts[2], "layer": "edge", "service": svc, "kind": "down", "text": f"nginx {svc} upstream 504 gateway timeout connecting to 10.1.0.5:8080"},
                ],
                "same_service_hard_negatives": [
                    {"format_name": fmts[0], "layer": "security", "service": svc, "kind": "attack", "unrelated_cause": "SSH brute force", "text": f"{host} {svc} repeated SSH login brute force blocked from 198.51.100.9"},
                    {"format_name": fmts[2], "layer": "application", "service": svc, "kind": "deadline", "unrelated_cause": "TLS cert expiry", "text": f"TLS certificate for {svc}.example.com on {host} expires in 14 days"},
                ],
            }

        recs = [
            {"seed_id": seeds[0]["seed_id"], "prompt_tag": sp.ISSUE_PROMPT_TAG, "model_id": "m", "source_system": "s0", "seed_formats": seeds[0]["seed_formats"], "parsed": _bundle("checkout", "pg-prod-1", seeds[0]["seed_formats"])},
            {"seed_id": seeds[1]["seed_id"], "prompt_tag": sp.ISSUE_PROMPT_TAG, "model_id": "m", "source_system": "s1", "seed_formats": seeds[1]["seed_formats"], "parsed": _bundle("billing", "pg-prod-2", seeds[1]["seed_formats"])},
        ]
        for r in recs:
            sp.validate_issue_cluster(sp.IssueClusterBundle.model_validate(r["parsed"]))
        pairs, pstats = sp.assemble_issue_cluster_records(recs, pp, seed=42, max_pairs_per_template=8)
        self.assertEqual(set(pstats["by_score"]), {"0.0", "0.15", "0.75"})
        self.assertTrue(all(p["template_hash_a"] and p["template_hash_b"] for p in pairs))

        # Reject success inside incident_alerts
        bad = _bundle("orders", "pg-prod-3", seeds[2]["seed_formats"])
        bad["incident_alerts"][0]["kind"] = "success"
        with self.assertRaises(ValueError):
            sp.validate_issue_cluster(sp.IssueClusterBundle.model_validate(bad))


if __name__ == "__main__":
    unittest.main()
