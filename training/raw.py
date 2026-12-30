"""Downloads the sources of data/sources.toml to data/raw/sources: raw.py [alerts|text|test|all] [--page]

Only the files that it names, from a fixed commit or with a fixed checksum. What is there
already isn't downloaded again. --page writes data/RAW.md, once everything is there.
Needs git. Nothing of what it downloads is run.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import tomllib
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from common import NATURES, ROOT

SOURCES = tomllib.loads((ROOT / "data/sources.toml").read_text())
FOLDER = ROOT / "data/raw/sources"
ENOUGH = 800     # texts of each kind
# How the file with each license starts, to notice when a project isn't under the one we noted.
STARTS = {
    "Apache-2.0": r"Apache License,? Version 2\.0",
    "MIT": "Permission is hereby granted, free of charge",
    # The third clause is the one about names that can't be used to endorse. A fourth is about advertising.
    "BSD-2-Clause": "Redistribution and use in source and binary forms(?!.*(endorse or promote|advertising materials))",
    "BSD-3-Clause": "Redistribution and use in source and binary forms(?!.*advertising materials).*endorse or promote",
    "CC0-1.0": "CC0 1.0 Universal",
    "GPL-2.0-or-later": r"(?i)SPDX-License-Identifier: GPL-2\.0-or-later|GNU (GPL|General Public License).{0,90}(version |v\.)2.{0,40}at your option|General Public License version 2 or later|\"license\": \"GPL-2\.0-or-later\"",
    "GPL-3.0": "GNU GENERAL PUBLIC LICENSE Version 3",
    "LGPL-2.1-or-later": "SPDX-License-Identifier: LGPL-2.1-or-later",
    "LGPL-3.0": "GNU LESSER GENERAL PUBLIC LICENSE Version 3",
    "AGPL-3.0": "(?i)GNU Affero General Public License (as published by the Free Software Foundation, either )?version 3",
    "PostgreSQL": "Permission to use, copy, modify, and distribute this software and its documentation for any purpose, without fee",
    "MPL-2.0": r"Mozilla Public License,? [Vv]ersion 2\.0",
    "CC-BY-4.0": "Attribution 4.0 International",
}


def git(folder: Path, *arguments: str) -> str:
    # No hooks, links or large files, whatever the settings of this computer.
    command = ["git", "-c", "core.hooksPath=/dev/null", "-c", "core.symlinks=false", "-C", str(folder), *arguments]
    done = subprocess.run(command, capture_output=True, text=True, env=os.environ | {"GIT_LFS_SKIP_SMUDGE": "1", "GIT_TERMINAL_PROMPT": "0"})
    if done.returncode:
        raise RuntimeError(f"git {arguments[0]}: {done.stderr.strip()[-300:]}")
    return done.stdout.strip()


def place(source: dict) -> Path:
    return FOLDER / source["name"].replace("/", "__")


def sources_version() -> str:
    """Of sources.toml, formats.toml, written.toml, the test and the notes of releases. What is made from them says it, to notice when it is from other ones."""
    return hashlib.sha256(b"".join((ROOT / "data" / name).read_bytes() for name in ("sources.toml", "formats.toml", "written.toml", "heldout.jsonl", "raw/release-notes.jsonl"))).hexdigest()[:12]


def asked(source: dict) -> list:
    """What a repository's folder has to come from."""
    named = [{"license-file": source["license-file"]}] if "license-file" in source else []
    return [source["commit"], source["license"], *source["files"], *named]


def is_there(source: dict) -> bool:
    """Whether the folder has exactly what sources.toml asks for."""
    target = place(source)
    if "commit" in source:
        note = target / ".source"
        return note.exists() and note.read_text() == json.dumps([asked(source), contents(target)])
    files = {url.rsplit("/", 1)[1]: digest for url, digest in source["files"].items()}
    return all((target / name).exists() and checksum(target / name) == digest for name, digest in files.items())


def repository(source: dict) -> str:
    target = place(source)
    if is_there(source):
        return "is there"
    named = source.get("license-file")     # where the project says it, if it isn't in LICENSE
    part = target.with_name(target.name + ".part")
    shutil.rmtree(part, ignore_errors=True)
    part.mkdir(parents=True)
    git(part, "init", "-q")
    git(part, "remote", "add", "origin", f"https://github.com/{source['name']}")
    git(part, "config", "remote.origin.promisor", "true")
    git(part, "config", "remote.origin.partialclonefilter", "blob:none")
    git(part, "fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", source["commit"])
    git(part, "sparse-checkout", "set", "--no-cone", "/LICENSE", "/LICENSE.txt", "/NOTICE", "/NOTICE.md", *([f"/{named}"] if named else []), *source["files"])
    git(part, "checkout", "-q", "--detach", source["commit"])
    shutil.rmtree(part / ".git")
    license = next((f for f in ([part / named] if named else [part / "LICENSE", part / "LICENSE.txt"]) if f.is_file()), None)
    # Without the # of the comments, when it is at the start of a program.
    text = " ".join(license.read_text(errors="ignore").replace("#", " ").split()) if license else ""
    if not re.search(STARTS[source["license"]], text):
        raise RuntimeError(f"its license isn't {source['license']}")
    if not texts(source, part):
        raise RuntimeError("no file has the names in sources.toml")
    (part / ".source").write_text(json.dumps([asked(source), contents(part)]))
    # What was there stays until the new one is complete and checked.
    shutil.rmtree(target, ignore_errors=True)
    part.rename(target)
    return "downloaded"


def dataset(source: dict) -> str:
    target = place(source)
    target.mkdir(parents=True, exist_ok=True)
    news = "is there"
    wanted = {url.rsplit("/", 1)[1]: (url, digest) for url, digest in source["files"].items()}
    for name, (url, digest) in wanted.items():
        file = target / name
        if file.exists() and checksum(file) == digest:
            continue
        news = "downloaded"
        part = target / (name + ".part")
        # Zenodo gives the file itself under /content.
        address = url + "/content" if "zenodo.org" in url else url
        request = urllib.request.Request(address, headers={"User-Agent": "alertfold-classifier"})
        with urllib.request.urlopen(request, timeout=60) as response, part.open("wb") as out:
            shutil.copyfileobj(response, out)
        if checksum(part) != digest:
            part.unlink()
            raise RuntimeError(f"{name} isn't the file of sources.toml")
        part.replace(file)
    for old in target.iterdir():     # of an earlier version of sources.toml
        if old.name not in wanted:
            old.unlink()
    return news


def checksum(file: Path) -> str:
    with file.open("rb") as opened:
        return hashlib.file_digest(opened, "sha256").hexdigest()


def contents(folder: Path) -> list:
    return sorted([str(f.relative_to(folder)), f.stat().st_size] for f in folder.rglob("*") if f.is_file() and f.name != ".source")


def texts(source: dict, folder: Path) -> list[Path]:
    """The files to learn from: not the one with the license, unless sources.toml also asks for it."""
    named = source.get("license-file")
    only_license = folder / named if named and f"/{named}" not in source["files"] else None
    return [f for f in folder.rglob("*") if f.is_file() and f != only_license and not re.match(r"(LICENSE|NOTICE|\.source)", f.name)]


def size(bytes: int) -> str:
    return f"{bytes / 1e6:.0f} MB" if bytes >= 1e6 else f"{max(1, round(bytes / 1e3))} KB"


def page(sources: list[dict]) -> str:
    out = ["# Raw sources", "", "<!-- Written by training/raw.py --page from data/sources.toml: change that file. -->", "",
           "What the next training data is made from. Nothing here has a label yet, except what is",
           "[only to test](#only-to-test): no model learns from that. The texts aren't in this repository: `training/raw.py` downloads them to `data/raw/sources`, always the same version.", "", "```sh",
           "uv run python training/raw.py alerts   # texts like those of an alert, to label",
           "uv run python training/raw.py text     # technical English, only to read",
           "uv run python training/raw.py test     # labeled by other people, only to test a model", "```", "",
           "Each keeps its license, and its authors are those of the linked project. The classifier is AGPL-3.0,",
           "so sources that forbid commercial use, or have no license, are left out. What today's model learned",
           "from is in [SOURCES.md](SOURCES.md)."]
    labels = [json.loads(line) for line in (ROOT / "data/train.jsonl").open()]
    out += ["", "## Natures", "", "The labels to train with today, from [LABELING.md](LABELING.md).", "", "| Nature | Labels | Of those, generated |", "|---|---|---|"]
    for nature in NATURES:
        these = [r for r in labels if r["nature"] == nature]
        out.append(f"| `{nature}` | {len(these)} | {sum(r['source'] == 'generated' for r in these) / len(these):.0%} |")
    rough = json.loads((ROOT / "data/rough.json").read_text())
    if rough["sources"] != sources_version():
        raise SystemExit("data/sources.toml, data/formats.toml, data/written.toml or the test changed: run gather.py and rough.py before --page")
    out += ["", "## Kinds", "",
            f"`training/gather.py` turns these sources into {rough['texts'] - rough['formats']:,} alerts, without what repeats. With them and the {rough['formats']} messages below, `training/rough.py` counts the kinds",
            f"of [KINDS.md](KINDS.md) by typical words. It only shows where texts are missing: it finds the right nature of {rough['right']:.0%} of the",
            f"alerts labeled by hand, and {rough['unknown']:,} texts fit no words. We want about {ENOUGH} different ones of each kind, from several sources.",
            "", f"[formats.toml](formats.toml) has {rough['formats']} messages. Tools really send them, and their text is copied from the code of each one, except",
            "for 8 sentences of ours about the end of support. `training/formats.py` fills them with invented names. Only the products, versions and dates of the end of support are real. Each message counts as one text, and its other",
            f"{rough['variations']:,} variations apart, because they say almost the same. {rough['unknown variations']:,} of them fit no words. They must never be used to test a model.",
            "", f"Real texts of {len(rough['written'])} kinds are hard to find. For those, [written.toml](written.toml) has things and sentences that we wrote, and `training/written.py` joins them",
            f"into {sum(rough['written'].values())} alerts. They teach less than real ones: many share a sentence or a thing. They are marked with `written` and must never be used to test a model either.",
            "", "| Kind | Nature | Texts, roughly | Written by us | Variations | Sources | |", "|---|---|---|---|---|---|---|"]
    for name, kind in rough["kinds"].items():
        # The variations don't count: they teach little that is new.
        ours = rough["written"].get(name, 0)
        status = "Enough" if kind["texts"] >= ENOUGH else "Enough with ours" if kind["texts"] + ours >= ENOUGH else "**Look for more**"
        out.append(f"| `{name}` | {kind['nature']} | {kind['texts']:,} | {ours or ''} | {kind['variations']:,} | {kind['sources']} | {status} |")
    out += ["", "The releases are in [raw/more-releases.jsonl](raw/more-releases.jsonl), because their list changes every day.",
            "`training/releases.py` collects them. `training/release_notes.py` collects the first words of the notes of up to three",
            "releases of each project, in [raw/release-notes.jsonl](raw/release-notes.jsonl), with the license of each one."]
    for group in dict.fromkeys(s["group"] for s in sources):
        out += ["", f"## {group}"]
        if group == "Only to test":
            out += ["", "`training/heldout.py` turns the labels of their authors into our natures and kinds, in [heldout.jsonl](heldout.jsonl).",
                    "The messages of most of these tools are in [heldout.toml](heldout.toml). The releases of these tools and of one in ten projects are only to test too. There are also 25 messages, or fewer, of each of 12 classes of",
                    "[Emerging Threats](https://rules.emergingthreats.net/open/) (BSD-3-Clause), in [raw/emerging-threats.jsonl](raw/emerging-threats.jsonl) because its rules change every day.",
                    "Those don't say which kind of security it is.",
                    "`training/gather.py` leaves out of the training texts what says the same as one of these."]
        out += ["", "| Source | What | License | Version | Files | Size |", "|---|---|---|---|---|---|"]
        for s in (s for s in sources if s["group"] == group):
            files = texts(s, place(s))
            link = s.get("page") or f"https://github.com/{s['name']}"
            version = f"[`{s['commit'][:10]}`]({link}/tree/{s['commit']})" if "commit" in s else s["version"]
            out.append(f"| [{s['name']}]({link}) | {s['what']} | {s['license']} | {version} | {len(files):,} | {size(sum(f.stat().st_size for f in files))} |")
    out += ["", "## Add one", "", "1. Read its license, and check that it allows any use.",
            "2. Add it to `data/sources.toml`, with a commit or the checksum of each file.",
            "3. Run `raw.py all`, `heldout.py`, `gather.py`, `rough.py` and `raw.py all --page` of `training/`, in this order. It stops if the license of a repository isn't the one you wrote."]
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("use", nargs="?", default="alerts", choices=["alerts", "text", "test", "all"])
    parser.add_argument("--page", action="store_true")
    options = parser.parse_args()
    everything = SOURCES["repository"] + SOURCES.get("dataset", [])
    chosen = [s for s in everything if options.use in ("all", s["use"])]

    def get(source: dict) -> str | None:
        for _ in range(3):     # the network fails now and then
            try:
                print(source["name"], dataset(source) if "commit" not in source else repository(source), flush=True)
                return None
            except (RuntimeError, OSError) as error:
                problem = error
        print(source["name"], "FAILED:", problem, flush=True)
        return source["name"]

    with ThreadPoolExecutor(6) as pool:
        failed = [name for name in pool.map(get, chosen) if name]
    if failed:
        raise SystemExit(f"{len(failed)} of {len(chosen)} failed: {', '.join(failed)}")
    if options.page:
        if options.use != "all":
            raise SystemExit("--page needs everything: raw.py all --page")
        (ROOT / "data/RAW.md").write_text(page(everything))
