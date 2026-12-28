"""Collects the titles of releases of projects that people host themselves: data/raw/more-releases.jsonl

The projects are those of GitHub's topics below with the most stars. What it wrote is kept in the
repository, because the list changes every day. Needs GitHub's gh, with a session.
"""

import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor

from common import ROOT

TOPICS = {"self-hosted": 400, "homelab": 100, "monitoring": 150, "database": 75, "kubernetes": 100, "security-tools": 50, "home-automation": 50}
# Projects about AI fill these topics, and few people get alerts about them.
SKIP = re.compile(r"\bai\b|\bllm")
QUERY = """query($search: String!, $after: String) { search(query: $search, type: REPOSITORY, first: 25, after: $after) {
  pageInfo { hasNextPage endCursor }
  nodes { ... on Repository { nameWithOwner isPrivate licenseInfo { spdxId } repositoryTopics(first: 20) { nodes { topic { name } } }
    releases(first: 8, orderBy: {field: CREATED_AT, direction: DESC}) { nodes { tagName name publishedAt isDraft isPrerelease } } } } } }"""


def projects(topic: str) -> list[dict]:
    found, after = [], None
    while len(found) < TOPICS[topic]:
        command = ["gh", "api", "graphql", "-f", f"query={QUERY}", "-f", f"search=is:public topic:{topic} archived:false sort:stars-desc"]
        done = subprocess.run(command + (["-f", f"after={after}"] if after else []), capture_output=True, text=True)
        if done.returncode:
            raise SystemExit(f"{topic}: {done.stderr.strip()[-300:]}")
        result = json.loads(done.stdout)["data"]["search"]
        found += result["nodes"]
        after = result["pageInfo"]["endCursor"]
        if not result["pageInfo"]["hasNextPage"]:
            break
    return found


with ThreadPoolExecutor(3) as pool:
    repos = {r["nameWithOwner"]: r for found in pool.map(projects, TOPICS) for r in found}
known = {json.loads(line)["id"] for line in (ROOT / "data/raw/releases.jsonl").open()}
rows = []
for name, repo in sorted(repos.items()):
    license = (repo["licenseInfo"] or {}).get("spdxId")
    if repo["isPrivate"]:     # the session of gh may see private ones: never write them
        continue
    topics = " ".join(t["topic"]["name"] for t in repo["repositoryTopics"]["nodes"])
    if license in (None, "NOASSERTION") or SKIP.search(topics):     # None: GitHub knows no license
        continue
    rows += [{"id": f"{name}@{r['tagName']}", "repo": name, "tag": r["tagName"], "name": r["name"], "date": r["publishedAt"], "license": license}
             for r in repo["releases"]["nodes"] if not r["isDraft"] and f"{name}@{r['tagName']}" not in known]
(ROOT / "data/raw/more-releases.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
print(len(rows), "releases of", len({r["repo"] for r in rows}), "projects, of", len(repos))
