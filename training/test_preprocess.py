"""Unit tests for training/log_preprocessor.py and fixtures/preprocess_cases.json."""

from __future__ import annotations

import json
import random
import unittest
from pathlib import Path

from log_preprocessor import DrainTemplateExtractor, LogPreprocessor, LogRecord

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = json.loads((ROOT / "fixtures/preprocess_cases.json").read_text(encoding="utf-8"))


class _StubMiner:
    def __init__(self) -> None:
        self.seen: list[str] = []

    def add_log_message(self, msg: str) -> dict:
        self.seen.append(msg)
        return {"cluster_id": 1, "template_mined": msg}


class _StubHfTokenizer:
    def num_special_tokens_to_add(self, pair: bool = False) -> int:
        return 2

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        tokens = [i + 10 for i, _ in enumerate(text.split())]
        return ([1] + tokens + [2]) if add_special_tokens else tokens

    def build_inputs_with_special_tokens(self, token_ids: list[int]) -> list[int]:
        return [1] + token_ids + [2]


class TestLogPreprocessor(unittest.TestCase):
    def setUp(self) -> None:
        self.pp = LogPreprocessor(max_length=256, head_tokens=180, tail_tokens=74)

    def test_fixture_cases_and_idempotency(self) -> None:
        for case in FIXTURES:
            with self.subTest(case=case["name"]):
                got = self.pp.mask_message(case["input"])
                self.assertEqual(got, case["expected"])
                self.assertEqual(self.pp.mask_message(got), got)

    def test_drain_mines_body_only_and_scrubs_examples(self) -> None:
        miner = _StubMiner()
        extractor = DrainTemplateExtractor(preprocessor=self.pp, miner=miner)
        rec = LogRecord(
            raw_message="auth failed for ops@example.com password=secretval from 10.0.0.9:5432",
            source="openssh",
            severity="warn",
            service="auth",
        )
        templates = extractor.ingest([rec])
        self.assertFalse(miner.seen[0].startswith("[SRC:"))
        self.assertNotIn("ops@example.com", templates[0].raw_examples[0])
        self.assertNotIn("secretval", templates[0].raw_examples[0])
        self.assertEqual(templates[0].sources, {"openssh": 1})

    def test_metadata_dropout_and_drop_all(self) -> None:
        rng = random.Random(0)
        dropped = self.pp.format_with_metadata("boom", "nginx", "error", "api", drop_all_prob=1.0, rng=rng)
        self.assertEqual(dropped, "[SRC: unk] [SEV: unk] [SVC: unk] boom")

    def test_smart_tokenize_head_tail_hf_stub(self) -> None:
        pp = LogPreprocessor(max_length=12, head_tokens=6, tail_tokens=4)
        text = " ".join(f"w{i}" for i in range(30))
        out = pp.smart_tokenize(text, _StubHfTokenizer())
        self.assertEqual(len(out["input_ids"]), 12)
        self.assertEqual(out["input_ids"][0], 1)
        self.assertEqual(out["input_ids"][-1], 2)
        self.assertEqual(out["input_ids"][1:7], [10, 11, 12, 13, 14, 15])
        self.assertEqual(out["input_ids"][7:11], [36, 37, 38, 39])


if __name__ == "__main__":
    unittest.main()
