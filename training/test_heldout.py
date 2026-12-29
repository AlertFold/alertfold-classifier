import json
import unittest

import heldout
from common import ROOT
from gather import OTHERS, same
from raw import SOURCES

TESTS = [json.loads(line) for line in heldout.OUT.read_text().splitlines()]


class Heldout(unittest.TestCase):
    def test_no_reader_for_training_knows_its_sources(self):
        sources = {s["name"] for s in SOURCES["repository"] + SOURCES["dataset"] if s["use"] == "test"}
        self.assertEqual(sources, set(heldout.READERS))
        self.assertEqual({row["source"] for row in TESTS}, sources)
        self.assertFalse(sources & set(OTHERS))

    def test_labels_are_those_of_the_authors(self):
        for row in TESTS:
            self.assertEqual(row["natures"], sorted({heldout.SYMPTOMS[word][0] for word in row["said"]}))
            self.assertEqual(row["kinds"], sorted({kind for word in row["said"] for kind in heldout.SYMPTOMS[word][1]}))
            self.assertTrue(row["title"] and row["summary"])

    def test_no_label_of_today_is_in_the_test(self):
        whole = {same(row["title"], row["summary"]) for row in TESTS}
        for line in (ROOT / "data/train.jsonl").read_text().splitlines():
            row = json.loads(line)
            self.assertNotIn(same(row["title"], row["summary"]), whole)


if __name__ == "__main__":
    unittest.main()
