import json
import re
import tempfile
import unittest
from unittest import mock
from pathlib import Path

import heldout
from common import ROOT, only_to_test
from gather import OTHERS, english, release_sources, same
from raw import SOURCES

TESTS = [json.loads(line) for line in heldout.OUT.read_text().splitlines()]


class Heldout(unittest.TestCase):
    def test_no_reader_for_training_knows_its_sources(self):
        sources = {s["name"] for s in SOURCES["repository"] + SOURCES["dataset"] if s["use"] == "test"}
        self.assertEqual(sources, set(heldout.READERS))
        self.assertEqual({row["source"] for row in TESTS}, sources | {"Emerging Threats", "release-notes"})
        self.assertFalse(sources & set(OTHERS))

    def test_labels_are_those_of_the_authors(self):
        for row in TESTS:
            self.assertTrue(row["title"] and row["said"] and row["kinds"])
            self.assertEqual(row["natures"], sorted({heldout.NATURE[kind] for kind in row["kinds"]}))
            if row["source"] == "cloud-incident-reports":
                self.assertEqual(row["kinds"], sorted({kind for word in row["said"] for kind in heldout.SYMPTOMS[word]}))

    def test_rules_without_the_license_of_snort(self):
        rows = [json.loads(line) for line in heldout.RULES.read_text().splitlines()]
        self.assertTrue(all(2000000 <= row["sid"] <= 2799999 and row["message"].startswith("ET ") for row in rows))
        self.assertIn("Redistribution and use", heldout.RULES.with_suffix(".LICENSE").read_text())

    def test_events_of_teleport(self):
        with tempfile.TemporaryDirectory() as name:
            file = Path(name) / "web/packages/teleport/src/services/audit/makeEvent.ts"
            file.parent.mkdir(parents=True)
            file.write_text("""
  [eventCodes.A]: {
    type: 'lock.deleted',
    desc: 'Lock Deleted',
    format: ({ user, name }) => `Lock [${name}] was deleted by user [${user}]`,
  },
  [eventCodes.B]: {
    type: 'session.end',
    desc: 'Session Ended',
    format: ({ user }) => `User [${user}] left`,
  },
""")
            self.assertEqual(list(heldout.teleport(Path(name))), [("Lock Deleted", "Lock [deploy] was deleted by user [ana]", ["lock.deleted"], ["sensitive-change"])])

    def test_releases_of_a_project_only_train_or_only_test(self):
        train = {title for source in release_sources() for title, _ in source["read"](None)}
        test = {row["title"] for row in TESTS if row["source"] == "release-notes"}
        self.assertTrue(train and test)
        self.assertFalse(train & test)

    def test_the_tools_to_test_never_train_with_their_releases(self):
        self.assertTrue(only_to_test("go-gitea/gitea"))
        names = {f"{name.split('/')[1]} ".lower() for name in heldout.READERS if "/" in name}
        self.assertFalse([title for source in release_sources() for title, _ in source["read"](None) if title.lower().startswith(tuple(names))])

    def test_labels_of_the_same_alert(self):
        twice = lambda folder: iter([("Storage", "It fails", ["a"], ["errors"]), ("Storage", "It fails", ["b"], ["down"])])
        with mock.patch.object(heldout, "READERS", dict.fromkeys(heldout.READERS, twice)), mock.patch.object(heldout, "is_there", return_value=True), mock.patch.object(heldout, "rules", return_value=[]):
            row = next(row for row in heldout.rows() if row["title"] == "Storage")
        self.assertEqual((row["said"], row["kinds"]), (["a", "b"], ["down", "errors"]))

    def test_incidents_are_readable(self):
        self.assertEqual(heldout.readable("Product Impact:**\\n- Calendar was slow"), "Product Impact: - Calendar was slow")
        self.assertFalse([row for row in TESTS if row["source"] == "cloud-incident-reports" and re.search(r"\\n|\*\*", row["title"] + row["summary"])])

    def test_only_real_titles_in_english(self):
        self.assertFalse([row for row in TESTS if row["title"] == "UNKNOWN" or row["source"] == "release-notes" and not english(row["summary"])])

    def test_no_label_of_today_is_in_the_test(self):
        whole = {same(row["title"], row["summary"]) for row in TESTS}
        for line in (ROOT / "data/train.jsonl").read_text().splitlines():
            row = json.loads(line)
            self.assertNotIn(same(row["title"], row["summary"]), whole)


if __name__ == "__main__":
    unittest.main()
