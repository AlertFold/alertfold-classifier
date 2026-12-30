"""Unit tests for training/log_preprocessor.py and fixtures/preprocess_cases.json."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing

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
        rec = LogRecord(raw_message="auth failed for ops@example.com password=secretval from 10.0.0.9:5432")
        templates = extractor.ingest([rec])
        self.assertNotIn("ops@example.com", templates[0].raw_examples[0])
        self.assertNotIn("secretval", templates[0].raw_examples[0])
        self.assertIn("<EMAIL>", miner.seen[0])
        self.assertIn("<SECRET>", miner.seen[0])

    def test_scrub_secrets_keeps_no_part_of_a_credential(self) -> None:
        for text, expected in (
            ("postgres://alice:s3cr3t@db:5432/prod", "postgres://alice:***@db:5432/prod"),
            ("redis://:p@ss@cache.example.com/0", "redis://:***@cache.example.com/0"),
            ('password="one two canary"', 'password="<SECRET>"'),
            ("{'password': 'one two'}", "{'password': '<SECRET>'}"),
            ("https://example.com:8080/a@b", "https://example.com:8080/a@b"),
        ):
            with self.subTest(text=text):
                got = self.pp.scrub_secrets(text)
                self.assertEqual(got, expected)
                self.assertEqual(self.pp.scrub_secrets(got), got)

    def test_smart_tokenize_honors_tail_tokens(self) -> None:
        text = " ".join(f"w{i}" for i in range(30))
        for tail in (0, 2):
            pp = LogPreprocessor(max_length=12, head_tokens=6, tail_tokens=tail)
            ids = pp.smart_tokenize(text, _StubHfTokenizer())["input_ids"]
            self.assertEqual(ids, [1, *range(10, 16), *range(40 - tail, 40), 2])

    def test_smart_tokenize_head_tail_hf_stub(self) -> None:
        pp = LogPreprocessor(max_length=12, head_tokens=6, tail_tokens=4)
        text = " ".join(f"w{i}" for i in range(30))
        out = pp.smart_tokenize(text, _StubHfTokenizer())
        self.assertEqual(len(out["input_ids"]), 12)
        self.assertEqual(out["input_ids"][0], 1)
        self.assertEqual(out["input_ids"][-1], 2)
        self.assertEqual(out["input_ids"][1:7], [10, 11, 12, 13, 14, 15])
        self.assertEqual(out["input_ids"][7:11], [36, 37, 38, 39])

    def test_smart_tokenize_real_rust_tokenizer(self) -> None:
        vocab = {"[UNK]": 0, "[CLS]": 1, "[SEP]": 2, "a": 3}
        for i in range(30):
            vocab[f"w{i}"] = 10 + i
        tok = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
        tok.pre_tokenizer = Whitespace()
        tok.post_processor = TemplateProcessing(
            single="[CLS] $A [SEP]",
            special_tokens=[("[CLS]", 1), ("[SEP]", 2)],
        )
        pp = LogPreprocessor(max_length=12, head_tokens=6, tail_tokens=4)
        text = " ".join(f"w{i}" for i in range(30))
        out = pp.smart_tokenize(text, tok)
        self.assertEqual(len(out["input_ids"]), 12)
        self.assertEqual(out["input_ids"][0], 1)
        self.assertEqual(out["input_ids"][-1], 2)
        self.assertEqual(out["input_ids"][1:7], [10, 11, 12, 13, 14, 15])
        self.assertEqual(out["input_ids"][7:11], [36, 37, 38, 39])


if __name__ == "__main__":
    unittest.main()
