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


if __name__ == "__main__":
    unittest.main()
