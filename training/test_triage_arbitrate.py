#!/usr/bin/env python3
"""Compact unit tests for training/triage_arbitrate.py."""

from __future__ import annotations

import contextlib
import io
import json
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TRAINING_DIR = Path(__file__).resolve().parent
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

import triage_arbitrate as ta  # noqa: E402


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    path.write_text(text, encoding="utf-8")


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


class TriageArbitrateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.kind_to_nature, cls.nature_set = ta.load_taxonomy(TRAINING_DIR)
        non_none = [
            k for k, nat in sorted(cls.kind_to_nature.items()) if nat != "none"
        ]
        cls.kind_a = non_none[0]
        cls.nature_a = cls.kind_to_nature[cls.kind_a]
        cls.kind_b = next(
            k for k in non_none if cls.kind_to_nature[k] != cls.nature_a
        )
        cls.nature_b = cls.kind_to_nature[cls.kind_b]
        # Pick a kind string guaranteed not to collide with any canonical nature name.
        cls.kind_not_nature = next(
            k for k in sorted(cls.kind_to_nature) if k not in cls.nature_set
        )
        cls.kind_not_nature_nat = cls.kind_to_nature[cls.kind_not_nature]

    def _make_cal_dir(
        self,
        tmp: str,
        queue_rows: list[dict],
        *,
        matched: dict[str, int] | None = None,
        consensus: list[dict] | None = None,
    ) -> tuple[Path, Path, Path]:
        cal = Path(tmp)
        (cal / "matched_counts.json").write_text(
            json.dumps({"matched_by_kind": matched or {}}),
            encoding="utf-8",
        )
        _write_jsonl(cal / "consensus_v3.jsonl", consensus or [])
        _write_jsonl(cal / "to_arbitrate_ranked.jsonl", queue_rows)
        out = cal / "arbitrated_self.jsonl"
        skip = cal / "arbitrated_self.skipped.jsonl"
        return cal, out, skip

    def _run_cli(self, argv: list[str], inputs: list[str]) -> tuple[int, str]:
        buf = io.StringIO()
        it = iter(inputs)

        def fake_input(_prompt: str = "") -> str:
            try:
                return next(it)
            except StopIteration as exc:
                raise EOFError from exc

        with (
            mock.patch.object(sys, "argv", ["triage_arbitrate.py", *argv]),
            mock.patch("paths.EXTRA", os.path.realpath(tempfile.gettempdir())),
            mock.patch("builtins.input", side_effect=fake_input),
            contextlib.redirect_stdout(buf),
            contextlib.redirect_stderr(buf),
        ):
            rc = ta.main()
        return rc, buf.getvalue()

    def _base_row(self, h: str, row_count: int = 1, **extra: object) -> dict:
        row: dict[str, object] = {
            "template_hash": h,
            "_tier": 1,
            "_cands": [self.kind_a, self.kind_b],
            "nemotron_kind": self.kind_a,
            "qwen_kind": self.kind_b,
            "row_count": row_count,
            "masked_template": f"Auth token <TOKEN> expired for <EMAIL> ({h})",
            "raw_message": f"Auth token sk_live_SECRET_{h} expired for alice@example.com",
            "text": "legacy-fallback-text",
        }
        row.update(extra)
        return row

    def test_normalize_also_and_parse_kind_choice(self) -> None:
        norm = ta.normalize_also
        self.assertEqual(
            norm(f"  {self.nature_b.upper()}  ", self.nature_a, self.kind_to_nature, self.nature_set),
            self.nature_b,
        )
        for empty_or_redundant in (None, "", "   ", "none", self.nature_a):
            self.assertIsNone(
                norm(empty_or_redundant, self.nature_a, self.kind_to_nature, self.nature_set)
            )

        with self.assertRaisesRegex(ValueError, self.kind_not_nature_nat):
            norm(self.kind_not_nature, self.nature_a, self.kind_to_nature, self.nature_set)
        with self.assertRaises(ValueError):
            norm("not_a_real_nature", self.nature_a, self.kind_to_nature, self.nature_set)

        cands = [self.kind_a, self.kind_b]
        self.assertEqual(
            ta.parse_kind_choice(f"1+{self.nature_b}", cands, self.kind_to_nature),
            (self.kind_a, self.nature_b),
        )
        self.assertEqual(
            ta.parse_kind_choice(self.kind_b.upper(), cands, self.kind_to_nature),
            (self.kind_b, None),
        )
        with self.assertRaises(ValueError):
            ta.parse_kind_choice("99", cands, self.kind_to_nature)
        with self.assertRaises(ValueError):
            ta.parse_kind_choice("unknown_kind", cands, self.kind_to_nature)

    def test_masked_template_precedence_and_no_raw_message_leak(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cal, out, _ = self._make_cal_dir(tmp, [self._base_row("h1", row_count=7)])
            rc, _ = self._run_cli(
                ["--cal-dir", str(cal), "--taxonomy-dir", str(TRAINING_DIR), "--tiers", "1"],
                [f"1+{self.nature_b}"],
            )
            self.assertEqual(rc, 0)
            raw_out = out.read_text(encoding="utf-8")
            entries = _read_jsonl(out)
            self.assertEqual(len(entries), 1)
            entry = entries[0]
            self.assertEqual(entry["text"], "Auth token <TOKEN> expired for <EMAIL> (h1)")
            self.assertNotIn("raw_message", entry)
            self.assertNotIn("sk_live_SECRET_h1", raw_out)
            self.assertNotIn("alice@example.com", raw_out)
            self.assertNotIn("legacy-fallback-text", entry["text"])
            self.assertEqual(entry["nature"], self.nature_a)
            self.assertEqual(entry["also"], self.nature_b)

    def test_invalid_also_rejected_inline_and_at_prompt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cal, out, _ = self._make_cal_dir(tmp, [self._base_row("h1")])
            rc, stdout = self._run_cli(
                ["--cal-dir", str(cal), "--taxonomy-dir", str(TRAINING_DIR), "--tiers", "1"],
                [f"1+{self.kind_not_nature}", "1", self.kind_not_nature, self.nature_b],
            )
            self.assertEqual(rc, 0)
            self.assertGreaterEqual(stdout.count("INVALID also:"), 2)
            entries = _read_jsonl(out)
            self.assertEqual(len(entries), 1)
            self.assertEqual(entries[0]["also"], self.nature_b)

    def test_unique_and_row_counts_tracking_and_undo_rollback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # Keep matched + consensus + row_count (400 + 4 + 7 = 411) below 500 to avoid gap clamping.
            cal, out, _ = self._make_cal_dir(
                tmp,
                [self._base_row("h1", row_count=7), self._base_row("h2", row_count=3)],
                matched={self.kind_a: 400, self.kind_b: 410},
                consensus=[{"template_hash": "c1", "kind": self.kind_a, "row_count": 4}],
            )
            rc, stdout = self._run_cli(
                ["--cal-dir", str(cal), "--taxonomy-dir", str(TRAINING_DIR), "--tiers", "1"],
                ["1", "", "u", "q"],
            )
            self.assertEqual(rc, 0)
            self.assertFalse(out.exists())

            cand_lines = re.findall(
                rf"^\s*1\.\s+{re.escape(self.kind_a)}\b.*$",
                stdout,
                flags=re.MULTILINE,
            )
            self.assertEqual(len(cand_lines), 3, f"Expected 3 renders of candidate 1:\n{stdout}")
            nums = [
                [int(n) for n in re.findall(r"\d+", line.split("]", 1)[-1])]
                for line in cand_lines
            ]
            self.assertEqual(len(nums[0]), len(nums[1]))
            deltas = [after - before for before, after in zip(nums[0], nums[1])]
            self.assertIn(1, deltas, f"Expected +1 unique delta in {cand_lines[:2]}")
            self.assertIn(7, deltas, f"Expected +7 row_count delta in {cand_lines[:2]}")
            self.assertEqual(nums[2], nums[0], f"Undo failed to roll back counters: {cand_lines}")

    def test_undo_preserves_preexisting_arbitrated_rows_and_truncate_helper(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cal, out, _ = self._make_cal_dir(
                tmp,
                [self._base_row("h1", row_count=7), self._base_row("h2", row_count=3)],
            )
            prior = {
                "template_hash": "h0",
                "kind": self.kind_a,
                "nature": self.nature_a,
                "also": None,
                "row_count": 5,
            }
            _write_jsonl(out, [prior])
            before_bytes = out.read_bytes()

            rc, _ = self._run_cli(
                ["--cal-dir", str(cal), "--taxonomy-dir", str(TRAINING_DIR), "--tiers", "1"],
                ["1", "", "u", "q"],
            )
            self.assertEqual(rc, 0)
            self.assertEqual(out.read_bytes(), before_bytes)

            fresh = Path(tmp) / "fresh.jsonl"
            prev_sz, existed = ta.append_jsonl_fsync(fresh, {"template_hash": "x1"})
            self.assertTrue(fresh.exists())
            ta.truncate_undo(fresh, prev_sz, existed)
            self.assertFalse(fresh.exists())

    def test_skip_sidecar_and_resume_exclusion(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cal, out, skip = self._make_cal_dir(
                tmp,
                [self._base_row("h1"), self._base_row("h2")],
            )
            rc, _ = self._run_cli(
                ["--cal-dir", str(cal), "--taxonomy-dir", str(TRAINING_DIR), "--tiers", "1"],
                ["1", "", "s"],
            )
            self.assertEqual(rc, 0)
            self.assertEqual([r["template_hash"] for r in _read_jsonl(out)], ["h1"])
            self.assertEqual([r["template_hash"] for r in _read_jsonl(skip)], ["h2"])

            rc2, stdout2 = self._run_cli(
                ["--cal-dir", str(cal), "--taxonomy-dir", str(TRAINING_DIR), "--tiers", "1"],
                [],
            )
            self.assertEqual(rc2, 0)
            self.assertIn("0 pending", stdout2)

            rc3, stdout3 = self._run_cli(
                [
                    "--cal-dir", str(cal),
                    "--taxonomy-dir", str(TRAINING_DIR),
                    "--tiers", "1",
                    "--retry-skipped",
                ],
                ["q"],
            )
            self.assertEqual(rc3, 0)
            self.assertIn("1 pending", stdout3)


if __name__ == "__main__":
    unittest.main()
