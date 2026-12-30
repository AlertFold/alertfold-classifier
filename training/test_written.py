import json
import re
import unittest
from collections import Counter

import written
from common import ROOT
from gather import same


class Written(unittest.TestCase):
    rows = written.rows()

    def test_as_many_as_asked_and_always_the_same(self):
        self.assertEqual(Counter(row["written"] for row in self.rows), written.WRITTEN["many"])
        self.assertEqual(self.rows, written.rows())
        self.assertEqual(len({row["id"] for row in self.rows}), len(self.rows))

    def test_nothing_is_left_to_fill(self):
        for row in self.rows:
            self.assertNotRegex(f"{row['title']} {row['summary']}", r"[{}]")

    def test_what_is_left_and_the_date_say_the_same(self):
        for time in ("soon", "past", "some"):
            self.assertEqual(len({len(some) for some in written.WRITTEN["values"][time].values()}), 1)
        some = written.WRITTEN["values"]["some"]
        for now, all_, gone in zip(some["now"], some["all"], some["gone"]):
            self.assertEqual(int(now) + int(gone), int(all_))
            self.assertGreater(int(now) * 2, int(all_))

    def test_no_sentence_is_most_of_a_kind(self):
        for kind in written.WRITTEN["many"]:
            titles = [title for group in written.WRITTEN["group"] if group["kind"] == kind for title in group["titles"]]
            said = [re.sub(r"\\\{[\w.]+\\\}", ".+", re.escape(title)) for title in titles]
            mine = [row["title"] for row in self.rows if row["written"] == kind]
            most = max(sum(bool(re.fullmatch(one, title, re.I)) for title in mine) for one in said)
            self.assertLess(most, len(mine) / 5)

    def test_none_is_to_test_a_model(self):
        held = {same(row["title"], row["summary"]) for row in map(json.loads, (ROOT / "data/heldout.jsonl").read_text().splitlines())}
        self.assertFalse(held & {same(row["title"], row["summary"]) for row in self.rows})


if __name__ == "__main__":
    unittest.main()
