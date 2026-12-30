"""Collects the first words of the notes of releases: data/raw/release-notes.jsonl

They are what the feed of a project sends when there is a new version. The projects are those of
data/raw/more-releases.jsonl, and those of GitHub's topics below with the most stars. Needs GitHub's
gh, with a session.
"""

import html
import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor

from common import ROOT

# Those that the AGPL-3.0 of our data allows. GitHub doesn't say whether a GPL-2.0 is "or later".
LICENSES = {"Apache-2.0", "MIT", "AGPL-3.0", "GPL-3.0", "BSD-3-Clause", "BSD-2-Clause", "MPL-2.0", "LGPL-2.1", "LGPL-3.0", "Zlib", "ISC"}
TOPICS = ("devops", "docker", "backup", "networking", "observability", "authentication", "homeserver", "linux", "sysadmin", "proxy", "storage", "message-queue", "vpn", "logging", "ci-cd", "home-assistant")
SKIP = re.compile(r"\bai\b|\bllm|awesome|tutorial|interview")     # many projects have these topics, and they send no alerts to who runs servers
EACH = 3     # of each project, so that none is most of them
FIELDS = "nameWithOwner isPrivate licenseInfo { spdxId } releases(first: 15, orderBy: {field: CREATED_AT, direction: DESC}) { nodes { tagName isDraft isPrerelease description } }"


def first_words(notes: str) -> str:
    """The first paragraph that is a text, and not a title, a list, a picture or thanks. Empty if there is none."""
    notes = re.sub(r"<!--.*?-->|```.*?```|<details.*?</details>", "", notes.replace("\r", ""), flags=re.S)
    for part in re.split(r"\n\s*\n|\n(?=[#*-])", notes):
        part = re.sub(r"!\[[^\]]*\]\([^)]*\)|<[a-zA-Z/][^>]*>|^>\s*(\[!\w+\])?", " ", part.strip(), flags=re.M)
        if re.match(r"\s*([#*|-]|\d+\.)", part):
            continue
        part = " ".join(html.unescape(re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", part)).replace("**", "").replace("`", "").split())
        if len(part.split()) < 6 or re.search(r"https?://|@\w|full changelog|thank|sponsor|discord|donat|docker pull|sha256|checksum|container images?:|ghcr\.io|maintainer: me", part, re.I):
            continue
        # Up to two sentences.
        # Without those like "!!!" and "IMPORTANT !!!", that say nothing.
        some = [one for one in re.split(r"(?<=[.!?])\s+(?=[A-Z])", part) if len(re.findall(r"[^\W\d_]{2,}", one)) > 1][:2]
        # At the end, "This release contains:" has its list in another part. What comes after that list needs it too.
        opens = bool(some) and some[-1].endswith(":")
        said = " ".join(some[:-1] if opens else some)
        enough = len(re.findall(r"[^\W\d_]{2,}", said)) > 3
        if enough or opens:
            return said if enough and len(said) <= 400 else ""
    return ""


def ask(names: list[str]) -> list[dict]:
    parts = [f"r{n}: repository(owner: {json.dumps(name.split('/')[0])}, name: {json.dumps(name.split('/')[1])}) {{ {FIELDS} }}" for n, name in enumerate(names)]
    done = subprocess.run(["gh", "api", "graphql", "-f", f"query=query {{ {' '.join(parts)} }}"], capture_output=True, text=True)
    try:     # a project that is gone is an error, but the others are there
        return [repo for repo in json.loads(done.stdout)["data"].values() if repo]
    except (ValueError, KeyError, TypeError, AttributeError):
        raise SystemExit(f"GitHub: {done.stderr.strip()[-300:]}") from None


def popular(topic: str) -> list[str]:
    """The 100 projects of a topic with the most stars."""
    command = ["gh", "api", "-X", "GET", "search/repositories", "-f", f"q=topic:{topic} archived:false is:public", "-f", "sort=stars", "-f", "per_page=100"]
    done = subprocess.run(command, capture_output=True, text=True)
    if done.returncode:
        raise SystemExit(f"{topic}: {done.stderr.strip()[-300:]}")
    return [repo["full_name"] for repo in json.loads(done.stdout)["items"] if not repo["private"] and not SKIP.search(" ".join([repo["name"], *repo["topics"]]).lower())]


def main():
    names = {json.loads(line)["repo"] for line in (ROOT / "data/raw/more-releases.jsonl").open()}
    with ThreadPoolExecutor(3) as pool:
        names = sorted(names.union(*pool.map(popular, TOPICS)))
    with ThreadPoolExecutor(3) as pool:
        repos = {r["nameWithOwner"]: r for found in pool.map(ask, [names[n:n + 15] for n in range(0, len(names), 15)]) for r in found}
    rows = []
    for name, repo in sorted(repos.items()):
        license = (repo["licenseInfo"] or {}).get("spdxId")
        if repo["isPrivate"] or license not in LICENSES:
            continue
        mine = {}
        for release in repo["releases"]["nodes"]:
            if not release["isDraft"] and not release["isPrerelease"] and (said := first_words(release["description"] or "")):
                # Many projects start all their notes in the same way.
                mine.setdefault(re.sub(r"[\W\d_]+", "", said).lower()[:60], {"repo": name, "tag": release["tagName"], "text": said, "license": license})
        rows += list(mine.values())[:EACH]
    (ROOT / "data/raw/release-notes.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(len(rows), "notes of", len({r["repo"] for r in rows}), "projects, of", len(names))


if __name__ == "__main__":
    main()
