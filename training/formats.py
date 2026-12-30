"""Fills the formats of data/formats.toml: what tools really send, with the values of an invented company.

gather.py adds them to data/texts.jsonl, marked with the format that they come from.
formats.py alone checks them, and shows one of each.
"""

import hashlib
import re
import tomllib
from collections import Counter
from datetime import date
from urllib.parse import urlsplit

import yaml

from common import ROOT
from raw import SOURCES, place

FORMATS = tomllib.loads((ROOT / "data/formats.toml").read_text())
MOST = 20      # variations of each format
TODAY = date(2026, 12, 1)     # fixed, to always get the same texts
SOFTWARE = {"app", "database", "framework", "lang", "os", "server-app"}


def number(text: str) -> int:
    return int(hashlib.sha256(text.encode()).hexdigest(), 16)


def written(text: str, file: str) -> bool:
    """Whether every piece of a format is in a file. Only letters and digits count, not how the code writes them."""
    def bare(text):
        return re.sub(r"[\W_]+", "", text).lower()

    # The tags and escapes of a page aren't part of the text.
    said = bare(re.sub(r"<[a-zA-Z/][^>]*>|\\[nt]", " ", file))
    # What a tool calls a field ("Job ID:") starts a new piece: its other fields can be in between.
    pieces = re.split(r"\{[\w.]+\}|(?<=[.!:)\]]) ", text)
    return all(bare(piece) in said for piece in pieces)


def variations(format: list[str]) -> list[list[str]]:
    """Up to MOST different texts, always the same ones."""
    values, found = FORMATS["values"], []
    names = dict.fromkeys(re.findall(r"\{([\w.]+)\}", " ".join(format)))

    def value(group, part, turn):
        # The parts of a group go together: a package with its own versions.
        some = values[group][part] if part else values[group]
        return some[number(f"{format}{group}{turn}") % len(some)]

    for turn in range(MOST * 8):
        def one(match, turn=turn):
            group, _, part = match[1].partition(".")
            if group == "domain" and "url" in names:     # a certificate is of the server in the same text
                return urlsplit(value("url", "", turn)).hostname
            return value(group, part, turn)

        texts = [" ".join(re.sub(r"\{([\w.]+)\}", one, text).split()) for text in format]
        if texts not in found:
            found.append(texts)
        if len(found) == MOST or not names:
            break
    return found


def tools():
    """Each format, with where it comes from: (source, number, title, summary)."""
    many = Counter()     # some tools are there twice, with another folder: their numbers go on
    for tool in FORMATS["tool"]:
        for file, title, summary in tool["formats"]:
            yield tool["name"], tool["folder"] + file, many[tool["name"]], [title, summary]
            many[tool["name"]] += 1


def missing(source: dict) -> list[str]:
    """The formats that aren't in the files of a source."""
    problems = []
    for name, pattern, _, format in tools():
        if name == source["name"]:
            up, _, rest = pattern.rpartition("../")
            files = sorted(place(source).glob(rest if up else pattern))
            text = "\n".join(f.read_text(errors="ignore") for f in files)
            problems += [f"{name} {pattern}: {part}" for part in format if not written(part, text)]
    return problems


def support(source: dict):
    """A sentence about one version of each product of endoflife.date."""
    names = FORMATS["values"]["host"]
    for file in sorted(place(source).glob("products/*.md")):
        about = next(yaml.safe_load_all(file.read_text()))
        ends = [(str(r["releaseCycle"]), r["eol"]) for r in about.get("releases", []) if isinstance(r.get("eol"), date)]
        if about.get("category") not in SOFTWARE or not ends:
            continue
        version, end = ends[number(file.stem) % len(ends)]
        kind = "after" if end <= TODAY else "before"
        which = number(file.stem + "text") % len(FORMATS["support"][kind])
        fields = {"product": about["title"], "version": version, "date": end.isoformat(), "host": names[number(file.stem + "host") % len(names)]}
        yield f"{kind}-{which}", [text.format(**fields) for text in FORMATS["support"][kind][which]]


def rows() -> list[dict]:
    """The lines for data/texts.jsonl. Each says its format, because what comes from one is almost the same text."""
    known = {s["name"]: s for s in SOURCES["repository"]}
    problems = [p for name in dict.fromkeys(t["name"] for t in FORMATS["tool"]) for p in missing(known[name])]
    if problems:
        raise SystemExit("Not in the files of the tool:\n" + "\n".join(problems))
    made = [(name, f"{name}#{index}", texts) for name, _, index, format in tools() for texts in variations(format)]
    source = known[FORMATS["support"]["name"]]
    made += [(source["name"], f"{source['name']}#{index}", texts) for index, texts in support(source)]
    return [{"id": hashlib.sha256(f"{format}/{texts}".encode()).hexdigest()[:12], "source": name, "license": known[name]["license"],
             "title": texts[0], "summary": texts[1], "taken": True, "format": format} for name, format, texts in made]


if __name__ == "__main__":
    all_rows = rows()
    for row in {r["format"]: r for r in all_rows}.values():
        print(f"{row['format']:35} {row['title'][:90]} | {row['summary'][:90]}")
    print(len(all_rows), "texts from", len({r["format"] for r in all_rows}), "formats")
