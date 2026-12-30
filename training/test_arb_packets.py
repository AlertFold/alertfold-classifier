#!/usr/bin/env python3
"""Unit tests for training/arb_packets.py."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

TRAINING_DIR = Path(__file__).resolve().parent
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

import arb_packets as ap  # noqa: E402


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        encoding="utf-8",
    )


class ArbPacketsTest(unittest.TestCase):
    def test_export_uses_masked_template_only_and_skips_resolved(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            inp = root / "mined.jsonl"
            cache = root / "cache.jsonl"
            kinds = root / "KINDS.md"
            out_dir = root / "packets"
            kinds.write_text("Taxonomy text\n", encoding="utf-8")

            _write_jsonl(
                inp,
                [
                    {
                        "template_hash": "h_resolved",
                        "source": "s1",
                        "masked_template": "safe template one",
                        "raw_message": "SECRET_EMAIL_1@example.com",
                    },
                    {
                        "template_hash": "h_split",
                        "source": "s2",
                        "masked_template": "safe template two",
                        "raw_message": "SECRET_TOKEN_XYZ",
                    },
                ],
            )
            recs = [
                # Resolved: 3/3 agree
                {"item_hash": "h_resolved", "annotator_name": "a1", "is_arbiter": False, "result": {"label": "down"}},
                {"item_hash": "h_resolved", "annotator_name": "a2", "is_arbiter": False, "result": {"label": "down"}},
                {"item_hash": "h_resolved", "annotator_name": "a3", "is_arbiter": False, "result": {"label": "down"}},
                # Split: 3-way tie
                {"item_hash": "h_split", "annotator_name": "a1", "is_arbiter": False, "result": {"label": "errors"}},
                {"item_hash": "h_split", "annotator_name": "a2", "is_arbiter": False, "result": {"label": "slow"}},
                {"item_hash": "h_split", "annotator_name": "a3", "is_arbiter": False, "result": {"label": "down"}},
                # Excluded cached arbiter should never leak into votes
                {"item_hash": "h_split", "annotator_name": "gemini-helium", "is_arbiter": True, "result": {"label": "other"}},
            ]
            _write_jsonl(cache, recs)

            rc = ap.main(
                [
                    "export",
                    "--input", str(inp),
                    "--cache", str(cache),
                    "--out-dir", str(out_dir),
                    "--kinds-md", str(kinds),
                    "--weights", "a1=1,a2=1,a3=1",
                    "--min-consensus-ratio", "0.60",
                    "--batch-size", "1",
                ]
            )
            self.assertEqual(rc, 0)
            manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["item_count"], 1)
            self.assertIn("h_split", manifest["items"])
            self.assertNotIn("h_resolved", manifest["items"])
            self.assertTrue(manifest["items"]["h_split"]["has_cached_arbiter"])

            pkt = (out_dir / "packet_01.md").read_text(encoding="utf-8")
            self.assertIn("safe template two", pkt)
            self.assertNotIn("SECRET_TOKEN_XYZ", pkt)
            self.assertNotIn("gemini-helium", pkt)
            self.assertNotIn("other:1", pkt)

    def test_import_parses_fenced_output_normalizes_also_and_validates(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            manifest_path = root / "manifest.json"
            manifest_path.write_text(
                json.dumps(
                    {
                        "prompt_tag": "kinds-v3:arbiter",
                        "items": {
                            "h1": {"top_label": "errors"},
                            "h2": {"top_label": "slow"},
                        },
                    }
                ),
                encoding="utf-8",
            )
            resp = root / "resp.md"
            resp.write_text(
                "```jsonl\n"
                '{"h":"h1","label":"errors","also":"security","r":"5xx plus auth"}\n'
                '{"h":"h2","label":"slow","also":"degradation","r":"same nature clears"}\n'
                "```\n",
                encoding="utf-8",
            )
            compare = root / "compare.jsonl"
            _write_jsonl(
                compare,
                [{"item_hash": "h1", "annotator_name": "gemini-helium", "is_arbiter": True, "result": {"label": "errors"}}],
            )
            out_cache = root / "out_cache.jsonl"

            rc = ap.main(
                [
                    "import",
                    "--manifest", str(manifest_path),
                    "--responses", str(resp),
                    "--annotator-name", "claude-code",
                    "--out-cache", str(out_cache),
                    "--compare-cache", str(compare),
                    "--strict",
                ]
            )
            self.assertEqual(rc, 0)
            rows = [json.loads(l) for l in out_cache.read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual(len(rows), 2)
            by_h = {r["item_hash"]: r for r in rows}
            self.assertTrue(by_h["h1"]["is_arbiter"])
            self.assertEqual(by_h["h1"]["prompt_tag"], "kinds-v3:arbiter")
            self.assertEqual(by_h["h1"]["result"]["secondary"], "security")
            self.assertIsNone(by_h["h2"]["result"]["secondary"])

    def test_import_strict_rejects_bad_label_or_missing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            manifest_path = root / "manifest.json"
            manifest_path.write_text(
                json.dumps({"prompt_tag": "kinds-v3:arbiter", "items": {"h1": {}, "h2": {}}}),
                encoding="utf-8",
            )
            resp = root / "resp.jsonl"
            resp.write_text('{"h":"h1","label":"not-a-kind"}\n', encoding="utf-8")
            out_cache = root / "out_cache.jsonl"

            rc = ap.main(
                [
                    "import",
                    "--manifest", str(manifest_path),
                    "--responses", str(resp),
                    "--annotator-name", "codex",
                    "--out-cache", str(out_cache),
                    "--strict",
                ]
            )
            self.assertEqual(rc, 1)
            self.assertFalse(out_cache.exists())

    def test_text_fallback_is_masked(self) -> None:
        text = ap.masked_text({"template_hash": "h", "text": "login bob@example.com password=hunter22 failed"})
        self.assertNotIn("bob@example.com", text)
        self.assertNotIn("hunter22", text)
        with self.assertRaises(ValueError):
            ap.masked_text({"template_hash": "h", "raw_message": "x"})

    def test_votes_replay_tombstones_and_keep_prompt_tags_apart(self) -> None:
        def rec(ann: str, label: str, tag: str = "new", **extra: object) -> dict:
            return {"item_hash": "h", "annotator_name": ann, "prompt_tag": tag, "result": {"label": label}, **extra}

        def undo(ann: str, tag: str) -> dict:
            return {"item_hash": "h", "annotator_name": ann, "prompt_tag": tag, "tombstone": True}

        with tempfile.TemporaryDirectory() as td:
            cache = Path(td) / "cache.jsonl"
            _write_jsonl(
                cache,
                [
                    rec("a", "down", "old"),
                    rec("b", "down", "old"),
                    rec("a", "errors"),
                    rec("c", "slow"),
                    undo("c", "new"),
                    rec("human:x", "slow", is_arbiter=True),
                    rec("arb", "slow", "old:arbiter", is_arbiter=True),
                ],
            )
            with self.assertRaises(SystemExit):
                ap.load_panel_votes([cache], frozenset())
            votes, arbiter = ap.load_panel_votes([cache], frozenset(), "new")
            self.assertEqual(votes, {"h": {"a": "errors"}})
            self.assertEqual(arbiter, {"h": "slow"})

            with cache.open("a", encoding="utf-8") as f:
                f.write(json.dumps(undo("human:x", "new")) + "\n")
            self.assertEqual(ap.load_panel_votes([cache], frozenset(), "new")[1], {})

    def test_import_strict_rejects_only_conflicting_duplicates(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"items": {"h1": {}}}), encoding="utf-8")
            for second, expected in (("down", 0), ("errors", 1)):
                resp = root / f"{second}.jsonl"
                _write_jsonl(resp, [{"h": "h1", "label": "down"}, {"h": "h1", "label": second}])
                out = root / f"{second}.out"
                rc = ap.main(
                    [
                        "import", "--manifest", str(manifest), "--responses", str(resp),
                        "--annotator-name", "codex", "--out-cache", str(out), "--strict",
                    ]
                )
                self.assertEqual(rc, expected)
                self.assertEqual(out.exists(), expected == 0)


if __name__ == "__main__":
    unittest.main()
