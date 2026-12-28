"""data/review.csv, and who decided each label.

`nature` is for a person and always wins. Without it, `claude` counts, but `settled` only
if the labelers said the same, or if a second run of Claude and Qwen, which saw no earlier
answer, both did (data/labels/*-second.json). What was still open went to Codex and agy too: there,
the answer of at least four of the five counts. The last ones got two independent runs of each
of the four, without the first `claude`: six of the eight count. What is open after that is
left out, since its text doesn't decide it. "none" is for what isn't an alert: it is left out.
"""

import csv
import json
from collections import Counter

from common import NATURES, ROOT


def load_review() -> list[dict]:
    path = ROOT / "data/review.csv"
    second = [ROOT / f"data/labels/{name}-second.json" for name in ("claude", "qwen4-35b", "codex", "agy")]
    again = [json.loads(p.read_text()) if p.exists() else {} for p in second]
    third = [ROOT / f"data/labels/{name}-third.json" for name in ("claude", "qwen4-35b", "codex", "agy")]
    last = [json.loads(p.read_text()) if p.exists() else {} for p in third]
    rows = []
    for row in csv.DictReader(path.open()) if path.exists() else []:
        person, claude = row["nature"].strip(), row.get("claude", "")
        nature = person or claude
        if nature and nature not in (*NATURES, "none"):
            raise SystemExit(f"data/review.csv: {nature!r} of {row['id']} is not a nature")
        unanimous = bool(claude) and claude == row["suggested"] and not row.get("claude_unsure")
        confirmed = bool(claude) and all(answers.get(row["id"]) == claude for answers in again[:2])
        votes = {"claude": claude} | {f"{name} (second run)" if name in ("claude", "qwen4-35b") else name: answers[row["id"]]
                                      for name, answers in zip(("claude", "qwen4-35b", "codex", "agy"), again) if row["id"] in answers}
        top, count = Counter(votes.values()).most_common(1)[0]
        majority = not (person or unanimous or confirmed) and len(votes) == 5 and count >= 4
        if not (person or unanimous or confirmed or majority) and all(row["id"] in answers for answers in again + last):
            votes = {f"{name} ({run} run)": answers[row["id"]] for run, runs in (("second", again), ("third", last))
                     for name, answers in zip(("claude", "qwen4-35b", "codex", "agy"), runs)}
            top, count = Counter(votes.values()).most_common(1)[0]
            majority = count >= 6
        if majority:
            nature = top
        if person:
            by = ["person"]
        elif unanimous:
            by = ["claude", "nemotron-decision", "qwen4-35b"]
        elif majority:
            by = [name for name, answer in votes.items() if answer == top]
        else:
            by = ["claude", "claude (second run)", "qwen4-35b (second run)"] if confirmed else ["claude"]
        rows.append(row | {"nature": nature, "also": "" if row["also"] == nature else row["also"], "settled": bool(person) or unanimous or confirmed or majority, "labeled_by": by})
    return rows


def usable() -> list[dict]:
    return [row for row in load_review() if row["settled"] and row["nature"] in NATURES]
