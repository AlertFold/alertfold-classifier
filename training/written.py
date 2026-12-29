"""Joins the things and sentences of data/written.toml: alerts written for this project.

Only for the kinds of which real texts are hard to find. gather.py adds them to data/texts.jsonl,
marked as written and with their kind. written.py alone shows them.
"""

import hashlib
import re
import tomllib
from collections import Counter

from common import ROOT

WRITTEN = tomllib.loads((ROOT / "data/written.toml").read_text())


def number(text: str) -> int:
    return int(hashlib.sha256(text.encode()).hexdigest(), 16)


def filled(texts: list[str], thing: list[str]) -> list[str]:
    """A title and its summary about a thing. The parts of a value go together: the days that are left with their date."""
    fields = dict(zip(("thing", "members", "member"), thing)) | {"data": thing[-1]}

    def value(match):
        group, _, part = match[1].partition(".")
        if group in fields:
            return fields[group]
        some = WRITTEN["values"][group][part] if part else WRITTEN["values"][group]
        return some[number(f"{texts}{thing}{group}") % len(some)]

    texts = [re.sub(r"\{([\w.]+)\}", value, text) for text in texts]
    # A title starts with a capital letter, except the name of a machine or a program that writes in small letters.
    return [texts[0] if re.match(r"[\w.-]+[(:]|\w+-\d", texts[0]) else texts[0][:1].upper() + texts[0][1:], texts[1]]


def rows(good=lambda title, summary: True) -> list[dict]:
    """As many as data/written.toml asks for of each kind, that are good. Each thing and sentence is used about as often."""
    found = []
    for kind, many in WRITTEN["many"].items():
        # A thing never says the same sentence twice.
        pairs = [(thing, title, group["summaries"]) for group in WRITTEN["group"] if group["kind"] == kind for thing in group["things"] for title in group["titles"]]
        pairs.sort(key=lambda pair: number(f"{pair[:2]}"))
        used, mine = Counter(), []
        while pairs and len(mine) < many:
            thing, title, summaries = pair = min(pairs, key=lambda pair: used[pair[0][0]] + used[pair[1]])
            pairs.remove(pair)
            # The empty ones are in the list more than once: many alerts are only a title.
            summary = min(range(len(summaries)), key=lambda one: (used[f"{summaries[one]}{one}"], number(f"{thing}{title}{one}")))
            texts = filled([title, summaries[summary]], thing)
            if good(*texts):
                used.update([thing[0], title, f"{summaries[summary]}{summary}"])
                mine.append({"id": hashlib.sha256(f"written/{texts}".encode()).hexdigest()[:12], "source": "written", "license": "AGPL-3.0",
                             "title": texts[0], "summary": texts[1], "taken": True, "written": kind})
        if len(mine) < many:
            raise SystemExit(f"data/written.toml only has {len(mine)} good texts of {kind}")
        found += mine
    return found


if __name__ == "__main__":
    for row in rows():
        print(f"{row['written']:11} {row['title']} | {row['summary']}")
