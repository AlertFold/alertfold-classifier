"""Unit tests for canonical kind->nature sync, --panel-overrides, and --freeze-splits-from."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import audit_splits as aus
import build_v1_templates as bt
import split_dataset as sd
from log_preprocessor import LogPreprocessor, template_hash
from taxonomy import canonical_nature, sync_row_nature


class TestSplitFreezeAndNatureSync(unittest.TestCase):
    def test_taxonomy_sync_and_unknown_kind_fail_fast(self) -> None:
        row = {"kind": "success", "nature": "outage"}
        self.assertTrue(sync_row_nature(row))
        self.assertEqual(row["nature"], "none")
        self.assertFalse(sync_row_nature(row))

        row2 = {"kind": "available", "nature": "outage", "secondary_kind": "deadline", "secondary_nature": "outage"}
        self.assertTrue(sync_row_nature(row2))
        self.assertEqual(row2["nature"], "update")
        self.assertEqual(row2["secondary_nature"], "task")

        with self.assertRaises(ValueError):
            canonical_nature("not-a-kind")

    def test_build_v1_templates_panel_overrides_and_resync(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            raw = "api-1 service returned HTTP 503"
            existing = d / "existing.jsonl"
            panel = d / "panel.jsonl"
            existing.write_text(json.dumps({"raw_message": raw, "kind": "down", "nature": "outage", "label_source": "consensus"}) + "\n")
            panel.write_text(
                json.dumps(
                    {
                        "text": raw,
                        "label": "available",
                        "secondary": "task",
                        "soft_probs": {"available": 0.85, "down": 0.15},
                        "source": "human:leon",
                    }
                )
                + "\n"
            )
            rows, stats = bt.merge_templates(existing_paths=[existing], panel_override_paths=[panel])
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["kind"], "available")
            self.assertEqual(rows[0]["nature"], "update")  # synced automatically!
            self.assertEqual(rows[0]["also"], "task")
            self.assertEqual(rows[0]["label_source"], "human:leon")
            self.assertGreaterEqual(stats["nature_resynced"], 1)

    def test_freeze_splits_eval_protection_and_new_pair_routing(self) -> None:
        pp = LogPreprocessor()
        with tempfile.TemporaryDirectory() as tmp:
            v1_dir = Path(tmp) / "v1"
            v1_dir.mkdir()

            def _mk_tpl(tag: str, kind: str, inc: str | None = None) -> dict:
                msg = f"alert message unique {tag} for testing freeze"
                m = pp.mask_message(msg)
                return {
                    "template_hash": template_hash(m),
                    "raw_message": msg,
                    "masked_template": m,
                    "kind": kind,
                    "nature": canonical_nature(kind),
                    "also": None,
                    "incident_id": inc,
                }

            tr1, tr2 = _mk_tpl("train_alpha", "down", "inc_tr"), _mk_tpl("train_beta", "errors", "inc_tr")
            va1 = _mk_tpl("val_alpha", "available", "inc_va")
            te1 = _mk_tpl("test_alpha", "deadline", "inc_te")

            (v1_dir / "train_templates.jsonl").write_text(json.dumps(tr1) + "\n" + json.dumps(tr2) + "\n")
            (v1_dir / "val_templates.jsonl").write_text(json.dumps(va1) + "\n")
            (v1_dir / "test_templates.jsonl").write_text(json.dumps(te1) + "\n")
            (v1_dir / "train_dedup_pairs.jsonl").write_text(json.dumps({"a": tr1["raw_message"], "b": tr2["raw_message"], "score": 0.9, "template_hash_a": tr1["template_hash"], "template_hash_b": tr2["template_hash"], "incident_id": "inc_tr"}) + "\n")
            (v1_dir / "val_dedup_pairs.jsonl").write_text("")
            (v1_dir / "test_dedup_pairs.jsonl").write_text("")
            (v1_dir / "train_issue_pairs.jsonl").write_text(json.dumps({"a": tr1["raw_message"], "b": tr2["raw_message"], "score": 0.75, "template_hash_a": tr1["template_hash"], "template_hash_b": tr2["template_hash"], "incident_id": "inc_tr"}) + "\n")
            (v1_dir / "val_issue_pairs.jsonl").write_text("")
            (v1_dir / "test_issue_pairs.jsonl").write_text("")

            # Incoming v2 edits train_alpha (down -> success, stale nature=outage!), tries to edit val_alpha & test_alpha!
            inc_tr1 = {**tr1, "kind": "success", "nature": "outage", "soft_probs": {"success": 0.9}, "label_source": "human"}
            inc_va1 = {**va1, "kind": "down", "nature": "outage", "label_source": "human"}
            inc_te1 = {**te1, "kind": "errors", "nature": "degradation", "label_source": "human"}
            new_t = _mk_tpl("brand_new_stage2", "other")
            incoming = [inc_tr1, tr2, inc_va1, inc_te1, new_t]

            # Add a new Stage 2 cluster + a bridging pair touching frozen val_alpha (MUST be dropped!)
            np1, np2 = _mk_tpl("stage2_pair_a", "capacity", "inc_new"), _mk_tpl("stage2_pair_b", "slow", "inc_new")
            incoming_issue = [
                {"a": tr1["raw_message"], "b": tr2["raw_message"], "score": 0.75, "template_hash_a": tr1["template_hash"], "template_hash_b": tr2["template_hash"], "incident_id": "inc_tr"},
                {"a": np1["raw_message"], "b": np2["raw_message"], "score": 0.75, "template_hash_a": np1["template_hash"], "template_hash_b": np2["template_hash"], "incident_id": "inc_new"},
                {"a": np1["raw_message"], "b": va1["raw_message"], "score": 0.15, "template_hash_a": np1["template_hash"], "template_hash_b": va1["template_hash"], "incident_id": "inc_bridge"},
            ]

            # Default: protect val/test verbatim, update train, sync nature, route new items to train, drop bridge pair
            sp, fp, summary = sd.apply_frozen_splits(
                incoming, {"issue_pairs": incoming_issue}, v1_dir,
                new_items_split="train", allow_eval_updates=False, max_pairs_per_template=8,
            )
            tr_by_h = {r["template_hash"]: r for r in sp["train"]}
            self.assertEqual(tr_by_h[tr1["template_hash"]]["kind"], "success")
            self.assertEqual(tr_by_h[tr1["template_hash"]]["nature"], "none")  # resynced!
            self.assertIn(new_t["template_hash"], tr_by_h)
            self.assertEqual(sp["val"][0]["kind"], "available")  # protected!
            self.assertEqual(sp["test"][0]["kind"], "deadline")  # protected!
            self.assertEqual(summary["eval_updates_skipped"], 2)
            self.assertGreaterEqual(summary["nature_resynced"], 1)
            self.assertEqual(len(fp["issue_pairs"]["train"]), 2)  # inc_tr + inc_new; bridge dropped!
            self.assertEqual(summary["pairs_dropped_or_capped"]["issue_pairs"], 1)

            # With --allow-eval-updates: val/test updates are applied and synced
            sp2, _, sum2 = sd.apply_frozen_splits(
                incoming, {}, v1_dir,
                new_items_split="train", allow_eval_updates=True,
            )
            self.assertEqual(sp2["val"][0]["kind"], "down")
            self.assertEqual(sp2["test"][0]["kind"], "errors")
            self.assertEqual(sum2["eval_updates_skipped"], 0)

    def test_audit_splits_fails_on_stale_nature(self) -> None:
        rare8 = aus.RARE_8_KINDS
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            for s in ("train", "val", "test"):
                t_rows = [{"template_hash": f"{s}_{k}", "kind": k, "nature": canonical_nature(k), "incident_id": f"inc_{s}_{k}"} for k in rare8]
                if s == "train":
                    t_rows[0]["nature"] = "outage"  # deliberate mismatch for kind='success'
                (d / f"{s}_templates.jsonl").write_text("".join(json.dumps(r) + "\n" for r in t_rows))
                dp = [{"template_hash_a": f"{s}_success", "template_hash_b": f"{s}_other", "score": 0.9, "incident_id": f"inc_{s}_d"}]
                ip = [
                    {"template_hash_a": f"{s}_available", "template_hash_b": f"{s}_installed", "score": 0.75, "incident_id": f"inc_{s}_i"},
                    {"template_hash_a": f"{s}_no-data", "template_hash_b": f"{s}_deadline", "score": 0.15, "incident_id": f"inc_{s}_i"},
                ]
                (d / f"{s}_dedup_pairs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in dp))
                (d / f"{s}_issue_pairs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in ip))
            ok, rep = aus.audit_splits(d, max_pairs_per_template=8, rare_min=3, strict_rare=False)
            self.assertFalse(ok)
            self.assertTrue(any("nature mismatch" in f for f in rep["failures"]))

    def test_freeze_splits_train_only_templates_preserves_eval_and_no_dups(self) -> None:
        pp = LogPreprocessor()
        with tempfile.TemporaryDirectory() as tmp:
            v1_dir = Path(tmp) / "v1"
            v1_dir.mkdir()

            def _mk_tpl(tag: str, kind: str, inc: str | None = None) -> dict:
                msg = f"freeze train only {tag} unique alert"
                m = pp.mask_message(msg)
                return {
                    "template_hash": template_hash(m),
                    "raw_message": msg,
                    "masked_template": m,
                    "kind": kind,
                    "nature": canonical_nature(kind),
                    "also": None,
                    "incident_id": inc,
                }

            tr1, tr2 = _mk_tpl("tr1", "down", "inc_tr"), _mk_tpl("tr2", "errors", "inc_tr")
            va1, va2 = _mk_tpl("va1", "available", "inc_va"), _mk_tpl("va2", "installed", "inc_va")
            te1, te2 = _mk_tpl("te1", "deadline", "inc_te"), _mk_tpl("te2", "action-needed", "inc_te")

            (v1_dir / "train_templates.jsonl").write_text(json.dumps(tr1) + "\n" + json.dumps(tr2) + "\n")
            (v1_dir / "val_templates.jsonl").write_text(json.dumps(va1) + "\n" + json.dumps(va2) + "\n")
            (v1_dir / "test_templates.jsonl").write_text(json.dumps(te1) + "\n" + json.dumps(te2) + "\n")

            def _mk_pair(a: dict, b: dict, score: float, inc: str) -> dict:
                return {
                    "a": a["raw_message"],
                    "b": b["raw_message"],
                    "score": score,
                    "template_hash_a": a["template_hash"],
                    "template_hash_b": b["template_hash"],
                    "incident_id": inc,
                }

            dp_tr, dp_va, dp_te = _mk_pair(tr1, tr2, 0.9, "inc_tr"), _mk_pair(va1, va2, 0.9, "inc_va"), _mk_pair(te1, te2, 0.9, "inc_te")
            ip_tr, ip_va, ip_te = _mk_pair(tr1, tr2, 0.75, "inc_tr"), _mk_pair(va1, va2, 0.75, "inc_va"), _mk_pair(te1, te2, 0.75, "inc_te")

            (v1_dir / "train_dedup_pairs.jsonl").write_text(json.dumps(dp_tr) + "\n")
            (v1_dir / "val_dedup_pairs.jsonl").write_text(json.dumps(dp_va) + "\n")
            (v1_dir / "test_dedup_pairs.jsonl").write_text(json.dumps(dp_te) + "\n")
            (v1_dir / "train_issue_pairs.jsonl").write_text(json.dumps(ip_tr) + "\n")
            (v1_dir / "val_issue_pairs.jsonl").write_text(json.dumps(ip_va) + "\n")
            (v1_dir / "test_issue_pairs.jsonl").write_text(json.dumps(ip_te) + "\n")

            # Train-only incoming templates + train-only incoming pairs
            new_tr = _mk_tpl("tr_new", "success")
            tr1_upd = {**tr1, "kind": "no-data", "nature": canonical_nature("no-data"), "label_source": "human"}
            sp_only, fp_only, _ = sd.apply_frozen_splits(
                [tr1_upd, tr2, new_tr],
                {"dedup_pairs": [dp_tr], "issue_pairs": [ip_tr]},
                v1_dir,
                new_items_split="train",
                allow_eval_updates=False,
            )
            # Val/test templates and pairs MUST be preserved 100% verbatim
            self.assertEqual([r["template_hash"] for r in sp_only["val"]], sorted([va1["template_hash"], va2["template_hash"]]))
            self.assertEqual([r["template_hash"] for r in sp_only["test"]], sorted([te1["template_hash"], te2["template_hash"]]))
            self.assertEqual(fp_only["dedup_pairs"]["val"], [dp_va])
            self.assertEqual(fp_only["dedup_pairs"]["test"], [dp_te])
            self.assertEqual(fp_only["issue_pairs"]["val"], [ip_va])
            self.assertEqual(fp_only["issue_pairs"]["test"], [ip_te])
            self.assertEqual(len(sp_only["train"]), 3)

            # Full incoming templates (including val/test) MUST NOT duplicate frozen rows
            sp_full, fp_full, _ = sd.apply_frozen_splits(
                [tr1_upd, tr2, va1, va2, te1, te2, new_tr],
                {"dedup_pairs": [dp_tr, dp_va, dp_te], "issue_pairs": [ip_tr, ip_va, ip_te]},
                v1_dir,
                new_items_split="train",
                allow_eval_updates=False,
            )
            self.assertEqual(len(sp_full["val"]), 2)
            self.assertEqual(len(sp_full["test"]), 2)
            self.assertEqual(len(sp_full["train"]), 3)
            self.assertEqual(len(fp_full["dedup_pairs"]["val"]), 1)
            self.assertEqual(len(fp_full["dedup_pairs"]["test"]), 1)
            self.assertEqual(len(fp_full["issue_pairs"]["val"]), 1)
            self.assertEqual(len(fp_full["issue_pairs"]["test"]), 1)

    def test_panel_secondary_to_also_validation_and_split_survival(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            v1_dir = d / "v1"
            v1_dir.mkdir()
            pp = LogPreprocessor()

            raw_a = "db replica lagged behind primary by 45s"
            raw_b = "tls certificate expires in 5 days"
            raw_c = "worker exited with status 137"
            raw_d = "pod pending due to insufficient cpu"
            existing = d / "existing.jsonl"
            panel = d / "panel.jsonl"
            existing.write_text(
                "".join(
                    json.dumps({"raw_message": m, "kind": "down", "nature": "outage", "also": "degradation", "label_source": "consensus"}) + "\n"
                    for m in (raw_a, raw_b, raw_c, raw_d)
                )
            )
            panel.write_text(
                "".join(
                    [
                        # 1. Valid nature secondary overrides stale meta["also"] ("degradation" -> "task")
                        json.dumps({"text": raw_a, "label": "slow", "also": "degradation", "secondary": "task", "source": "human:leon"}) + "\n",
                        # 2. Redundant secondary matching primary nature normalizes to None
                        json.dumps({"text": raw_b, "label": "deadline", "also": "degradation", "secondary": "task", "source": "unanimous"}) + "\n",
                        # 3. Explicit null secondary on panel row clears stale meta["also"]
                        json.dumps({"text": raw_c, "label": "down", "also": "degradation", "secondary": None, "source": "unanimous"}) + "\n",
                        # 4. Kind-level secondary (from majority_3_2 fallback) maps to nature
                        json.dumps({"text": raw_d, "label": "capacity", "also": "security", "secondary": "deadline", "source": "majority_3_2"}) + "\n",
                    ]
                )
            )
            rows, _ = bt.merge_templates(existing_paths=[existing], panel_override_paths=[panel])
            by_msg = {r["raw_message"]: r for r in rows}
            self.assertEqual(by_msg[raw_a]["also"], "task")
            self.assertIsNone(by_msg[raw_b]["also"])
            self.assertIsNone(by_msg[raw_c]["also"])
            self.assertEqual(by_msg[raw_d]["also"], "task")
            self.assertEqual(by_msg[raw_d]["secondary_kind"], "deadline")

            # Verify invalid secondary and invalid also fail fast
            bad_sec = d / "bad_sec.jsonl"
            bad_sec.write_text(json.dumps({"text": raw_a, "label": "slow", "secondary": "not-a-nature", "source": "human"}) + "\n")
            with self.assertRaises(ValueError):
                bt.merge_templates(panel_override_paths=[bad_sec])

            bad_also = d / "bad_also.jsonl"
            bad_also.write_text(json.dumps({"raw_message": raw_a, "kind": "slow", "also": "errors", "label_source": "consensus"}) + "\n")
            with self.assertRaises(ValueError):
                bt.merge_templates(consensus_paths=[bad_also])

            # Verify row["also"] survives split_dataset.py (both fresh split and frozen split)
            sp = sd.split_templates(rows, val_ratio=0.25, test_ratio=0.25, seed=42)
            all_emitted = {r["raw_message"]: r for srows in sp.values() for r in srows}
            self.assertEqual(all_emitted[raw_a]["also"], "task")
            self.assertIsNone(all_emitted[raw_b]["also"])
            self.assertIsNone(all_emitted[raw_c]["also"])
            self.assertEqual(all_emitted[raw_d]["also"], "task")
            for sname, srows in sp.items():
                sd._write_jsonl(v1_dir / f"{sname}_templates.jsonl", srows)
            sp_fr, _, _ = sd.apply_frozen_splits(rows, {}, v1_dir, new_items_split="train", allow_eval_updates=False)
            fr_emitted = {r["raw_message"]: r for srows in sp_fr.values() for r in srows}
            self.assertEqual(fr_emitted[raw_a]["also"], "task")
            self.assertEqual(fr_emitted[raw_d]["also"], "task")
            self.assertIsNotNone(pp.mask_message(raw_a))

    def test_pin_synthetic_to_train_and_collision_guard(self) -> None:
        pp = LogPreprocessor()

        def _mk(tag: str, kind: str, src: str, inc: str | None = None) -> dict:
            msg = f"unique pin test alert {tag} on svc"
            m = pp.mask_message(msg)
            return {
                "template_hash": template_hash(m),
                "raw_message": msg,
                "masked_template": m,
                "kind": kind,
                "nature": canonical_nature(kind),
                "label_source": src,
                "incident_id": inc,
            }

        real_rows = [_mk(f"real_{i}", "installed" if i % 2 == 0 else "available", "matched", f"inc_r_{i}") for i in range(30)]
        synth_rows = [_mk(f"syn_{i}", "installed", "backfill", f"inc_s_{i}") for i in range(15)]
        sp = sd.split_templates(real_rows + synth_rows, val_ratio=0.2, test_ratio=0.2, seed=42, pin_synthetic_to_train=True)

        # (a) Zero synthetic rows in val/test; all 15 in train
        self.assertEqual(sum(1 for r in sp["val"] if sd.is_synthetic_row(r)), 0)
        self.assertEqual(sum(1 for r in sp["test"] if sd.is_synthetic_row(r)), 0)
        self.assertEqual(sum(1 for r in sp["train"] if sd.is_synthetic_row(r)), 15)

        # (b) Real rare-8 rows remain in both val and test
        self.assertGreater(sum(1 for r in sp["val"] if r["kind"] == "installed"), 0)
        self.assertGreater(sum(1 for r in sp["test"] if r["kind"] == "installed"), 0)

        # (c) Zero hash/incident/pair leakage; pair linking synth <-> val dropped
        sd.assert_zero_leakage(sp)
        t2s = {r["template_hash"]: s for s, srows in sp.items() for r in srows}
        val_r = sp["val"][0]
        train_r = next(r for r in sp["train"] if not sd.is_synthetic_row(r))
        pairs = [
            {"a": synth_rows[0]["raw_message"], "b": train_r["raw_message"], "score": 0.9, "template_hash_a": synth_rows[0]["template_hash"], "template_hash_b": train_r["template_hash"]},
            {"a": synth_rows[1]["raw_message"], "b": val_r["raw_message"], "score": 0.9, "template_hash_a": synth_rows[1]["template_hash"], "template_hash_b": val_r["template_hash"]},
        ]
        ps = sd.split_and_cap_pairs(pairs, t2s, max_pairs_per_template=8, seed=42, label="pin_test")
        self.assertEqual(len(ps["train"]), 1)
        self.assertEqual(len(ps["val"]), 0)
        self.assertEqual(len(ps["test"]), 0)

        # (d) Collision with val/test incident_id or template_hash MUST fail fast
        collide_hash = {**val_r, "label_source": "backfill"}
        with self.assertRaises(ValueError):
            sd.split_templates(real_rows + [collide_hash], val_ratio=0.2, test_ratio=0.2, seed=42, pin_synthetic_to_train=True)
        collide_inc = _mk("syn_collide_inc", "installed", "backfill", val_r["incident_id"])
        with self.assertRaises(ValueError):
            sd.split_templates(real_rows + [collide_inc], val_ratio=0.2, test_ratio=0.2, seed=42, pin_synthetic_to_train=True)

    def test_qwen_soft_cache_backfill_skips_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            pp = LogPreprocessor()
            m1, m2, m3 = "alpha log one", "beta log two", "gamma log three"
            h1 = template_hash(pp.mask_message(m1))
            h2 = template_hash(pp.mask_message(m2))
            h3 = template_hash(pp.mask_message(m3))
            existing = d / "existing.jsonl"
            existing.write_text(
                "\n".join([
                    json.dumps({"template_hash": h1, "raw_message": m1, "kind": "errors", "label_source": "consensus"}),
                    json.dumps({"template_hash": h2, "raw_message": m2, "kind": "down", "label_source": "human_arbitration"}),
                    json.dumps({"template_hash": h3, "raw_message": m3, "kind": "slow", "label_source": "consensus", "soft_probs": {"slow": 1.0}}),
                ]) + "\n"
            )
            qcache = d / "qcache.jsonl"
            qcache.write_text(
                "\n".join([
                    json.dumps({"template_hash": h1, "model_id": "qwen4-35b-a3b", "soft_probs": {"errors": 0.8, "slow": 0.2}}),
                    json.dumps({"template_hash": h2, "model_id": "qwen4-35b-a3b", "soft_probs": {"other": 0.9, "errors": 0.1}}),
                    json.dumps({"template_hash": h3, "model_id": "qwen4-35b-a3b", "soft_probs": {"errors": 1.0}}),
                ]) + "\n"
            )
            rows, stats = bt.merge_templates(existing_paths=[existing], qwen_soft_cache_path=qcache)
            by_h = {r["template_hash"]: r for r in rows}
            # h1 gets qwen4 soft_probs; h2 (human_arbitration) is SKIPPED; h3 keeps its existing soft_probs!
            self.assertEqual(by_h[h1]["soft_probs"], {"errors": 0.8, "slow": 0.2})
            self.assertNotIn("soft_probs", by_h[h2])
            self.assertEqual(by_h[h3]["soft_probs"], {"slow": 1.0})
            self.assertEqual(stats["qwen_soft_backfilled"], 1)
            self.assertEqual(stats["qwen_soft_skipped_override"], 1)

    def test_frozen_dedup_expanded_bundle_never_leaks_into_train_or_eval(self) -> None:
        pp = LogPreprocessor()
        with tempfile.TemporaryDirectory() as tmp:
            v1_dir = Path(tmp) / "v1"
            v1_dir.mkdir()
            def _mk(msg: str, kind: str, inc: str) -> dict:
                m = pp.mask_message(msg)
                return {"template_hash": template_hash(m), "raw_message": msg, "masked_template": m, "kind": kind, "nature": canonical_nature(kind), "incident_id": inc}

            tr1 = _mk("tr service down alpha", "down", "dedup_tr_1")
            tr2 = _mk("tr service down beta", "down", "dedup_tr_1")
            va1 = _mk("va service down firing", "down", "dedup_va_1")
            va2 = _mk("va service down neg", "errors", "dedup_va_1")
            # New pair from cached frozen val bundle sharing distinct_negative_text (va2) + new paraphrase!
            va_para = _mk("va service down paraphrase extra", "down", "dedup_va_1")

            (v1_dir / "train_templates.jsonl").write_text(json.dumps(tr1) + "\n" + json.dumps(tr2) + "\n")
            (v1_dir / "val_templates.jsonl").write_text(json.dumps(va1) + "\n" + json.dumps(va2) + "\n")
            (v1_dir / "test_templates.jsonl").write_text("")
            dp_tr = {"a": tr1["raw_message"], "b": tr2["raw_message"], "score": 1.0, "template_hash_a": tr1["template_hash"], "template_hash_b": tr2["template_hash"], "incident_id": "dedup_tr_1"}
            dp_va = {"a": va1["raw_message"], "b": va2["raw_message"], "score": 0.0, "template_hash_a": va1["template_hash"], "template_hash_b": va2["template_hash"], "incident_id": "dedup_va_1"}
            dp_va_new = {"a": va_para["raw_message"], "b": va2["raw_message"], "score": 0.0, "template_hash_a": va_para["template_hash"], "template_hash_b": va2["template_hash"], "incident_id": "dedup_va_1"}
            (v1_dir / "train_dedup_pairs.jsonl").write_text(json.dumps(dp_tr) + "\n")
            (v1_dir / "val_dedup_pairs.jsonl").write_text(json.dumps(dp_va) + "\n")
            (v1_dir / "test_dedup_pairs.jsonl").write_text("")

            _, fp, _ = sd.apply_frozen_splits(
                [tr1, tr2, va1, va2],
                {"dedup_pairs": [dp_tr, dp_va, dp_va_new]},
                v1_dir,
                new_items_split="train",
                allow_eval_updates=False,
                pin_synthetic_to_train=True,
            )
            # Expanded val-bundle pair MUST NOT enter train AND MUST NOT mutate frozen val!
            self.assertEqual(fp["dedup_pairs"]["train"], [dp_tr])
            self.assertEqual(fp["dedup_pairs"]["val"], [dp_va])

    def test_frozen_pair_incident_id_conflict_dropped(self) -> None:
        pp = LogPreprocessor()
        with tempfile.TemporaryDirectory() as tmp:
            v1_dir = Path(tmp) / "v1"
            v1_dir.mkdir()

            def _mk(msg: str, kind: str, inc: str | None = None) -> dict:
                m = pp.mask_message(msg)
                return {
                    "template_hash": template_hash(m),
                    "raw_message": msg,
                    "masked_template": m,
                    "kind": kind,
                    "nature": canonical_nature(kind),
                    "incident_id": inc,
                }

            tr1 = _mk("rsnapshot daily completed with warnings", "errors")
            tr2 = _mk("rsnapshot weekly completed with warnings", "errors")
            te1 = _mk("nextcloud update available firing", "available", "dedup_te_1")
            te2 = _mk("nextcloud update available resolved", "available", "dedup_te_1")

            (v1_dir / "train_templates.jsonl").write_text(json.dumps(tr1) + "\n" + json.dumps(tr2) + "\n")
            (v1_dir / "val_templates.jsonl").write_text("")
            (v1_dir / "test_templates.jsonl").write_text(json.dumps(te1) + "\n" + json.dumps(te2) + "\n")

            dp_tr = {
                "a": tr1["raw_message"],
                "b": tr2["raw_message"],
                "score": 0.0,
                "template_hash_a": tr1["template_hash"],
                "template_hash_b": tr2["template_hash"],
                "incident_id": "dedup_tr_1",
            }
            dp_te = {
                "a": te1["raw_message"],
                "b": te2["raw_message"],
                "score": 0.9,
                "template_hash_a": te1["template_hash"],
                "template_hash_b": te2["template_hash"],
                "incident_id": "dedup_te_1",
            }
            # Pair whose endpoints are both in train, yet incident_id is locked to frozen test!
            dp_inc_leak = {
                "a": tr1["raw_message"],
                "b": tr2["raw_message"],
                "score": 0.0,
                "template_hash_a": tr1["template_hash"],
                "template_hash_b": tr2["template_hash"],
                "incident_id": "dedup_te_1",
            }
            (v1_dir / "train_dedup_pairs.jsonl").write_text(json.dumps(dp_tr) + "\n")
            (v1_dir / "val_dedup_pairs.jsonl").write_text("")
            (v1_dir / "test_dedup_pairs.jsonl").write_text(json.dumps(dp_te) + "\n")

            _, fp, summary = sd.apply_frozen_splits(
                [tr1, tr2, te1, te2],
                {"dedup_pairs": [dp_tr, dp_te, dp_inc_leak]},
                v1_dir,
                new_items_split="train",
                allow_eval_updates=False,
            )
            self.assertEqual(fp["dedup_pairs"]["train"], [dp_tr])
            self.assertEqual(fp["dedup_pairs"]["test"], [dp_te])
            self.assertEqual(summary["pairs_dropped_or_capped"]["dedup_pairs"], 1)

    def test_extra_train_templates_pinned_and_collision_guard(self) -> None:
        pp = LogPreprocessor()
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            v1_dir = d / "v1"
            v1_dir.mkdir()

            def _mk(msg: str, kind: str) -> dict:
                m = pp.mask_message(msg)
                return {
                    "template_hash": template_hash(m),
                    "raw_message": msg,
                    "masked_template": m,
                    "kind": kind,
                    "nature": canonical_nature(kind),
                    "label_source": "matched",
                }

            tr1 = _mk("existing train alert alpha", "errors")
            va1 = _mk("existing val alert beta", "down")
            te1 = _mk("existing test alert gamma", "intrusion")
            (v1_dir / "train_templates.jsonl").write_text(json.dumps(tr1) + "\n")
            (v1_dir / "val_templates.jsonl").write_text(json.dumps(va1) + "\n")
            (v1_dir / "test_templates.jsonl").write_text(json.dumps(te1) + "\n")

            extra_path = d / "extra_train.jsonl"
            tags = [
                "casdoor", "flowise", "kirby", "spring", "grafana",
                "traefik", "envoy", "vault", "keycloak", "consul",
            ]
            extras = [
                {
                    "raw_message": f"{tag} advisory flaw: injection via untrusted parameter",
                    "kind": "software-flaw",
                    "nature": "vulnerability",
                    "source_system": "github-advisories",
                    "label_source": "v0_qwen4_agreed",
                    "soft_probs": {"software-flaw": 0.95, "attack": 0.05},
                }
                for tag in tags
            ]
            extra_path.write_text("".join(json.dumps(r) + "\n" for r in extras))

            existing_path = v1_dir / "train_templates.jsonl"
            merged, _ = bt.merge_templates(
                existing_paths=[existing_path],
                extra_train_paths=[extra_path],
            )
            extra_merged = [r for r in merged if r["label_source"] == "v0_qwen4_agreed"]
            self.assertEqual(len(extra_merged), 10)
            self.assertTrue(all(r.get("split_pin") == "train" for r in extra_merged))

            # Even with new_items_split="auto", all 10 split_pin='train' rows MUST land in train!
            sp, _, _ = sd.apply_frozen_splits(
                merged,
                {},
                v1_dir,
                new_items_split="auto",
                allow_eval_updates=False,
            )
            self.assertEqual(len(sp["train"]), 11)
            self.assertEqual(len(sp["val"]), 1)
            self.assertEqual(len(sp["test"]), 1)
            self.assertEqual(sp["val"][0]["template_hash"], va1["template_hash"])
            self.assertEqual(sp["test"][0]["template_hash"], te1["template_hash"])

            # Collision with frozen val/test MUST fail fast with ValueError!
            collide_val = {**va1, "split_pin": "train", "label_source": "v0_qwen4_agreed"}
            with self.assertRaises(ValueError):
                sd.apply_frozen_splits([tr1, collide_val], {}, v1_dir, new_items_split="train")
            collide_test = {**te1, "split_pin": "train", "label_source": "v0_qwen4_agreed"}
            with self.assertRaises(ValueError):
                sd.apply_frozen_splits([tr1, collide_test], {}, v1_dir, new_items_split="train")

            # Panel override (higher priority) MUST win over extra_train on overlap.
            panel_path = d / "panel.jsonl"
            panel_path.write_text(
                json.dumps(
                    {
                        "text": extras[0]["raw_message"],
                        "label": "misconfiguration",
                        "source": "unanimous",
                    }
                )
                + "\n"
            )
            merged_ov, _ = bt.merge_templates(
                existing_paths=[existing_path],
                extra_train_paths=[extra_path],
                panel_override_paths=[panel_path],
            )
            hit = next(r for r in merged_ov if r["raw_message"] == extras[0]["raw_message"])
            self.assertEqual(hit["kind"], "misconfiguration")
            self.assertEqual(hit["label_source"], "unanimous")


if __name__ == "__main__":
    unittest.main()
