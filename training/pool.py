"""Joins every text without a label: data/pool-all.jsonl

Leaves out the 527 alerts labeled by hand and what is too close to them, because they
measure the result.
"""

import json
import random

import yaml
from sklearn.feature_extraction.text import TfidfVectorizer

from common import ROOT, load, text

DATA = ROOT / "data"
NEW = ["{app} {tag} is available", "New release: {app} {tag}", "{app} {tag} has been released", "Update available for {app}|{tag}, you have an older version",
       "New image {repo}:{tag}|Published {date}", "{app}: new version {tag}|https://github.com/{repo}/releases", "{app} can be upgraded|Latest version: {tag}"]
DONE = ["{app} was updated to {tag}", "Upgraded {app}|Now running {tag}", "{app} container recreated|image tag {tag}"]
FLAW = ["{summary}", "{summary}|{package} ({ecosystem})", "{package}: {severity} severity vulnerability|{summary}",
        "{cve} in {package}|{summary}", "Vulnerable dependency {package}|{summary}. Fixed in {fixed}"]


def lines(name):
    return [json.loads(line) for line in (DATA / name).open()]


def fill(rng, templates, values):
    title, _, summary = rng.choice([t for t in templates if all(values[k] for k in values if "{" + k + "}" in t)]).partition("|")
    return title.format(**values), summary.format(**values)


rows = []


def add(key, source, license, group, title, summary):
    rows.append({"id": key, "source": source, "license": license, "group": group, "title": title, "summary": summary})


for r in lines("pool.jsonl"):
    kube = r["source"] == "kube-prometheus"
    add(r["id"], r["source"], "Apache-2.0" if kube else "CC-BY-4.0", f"{r['source']}/{r['group']}", r["title"], r["summary"])
for path in sorted((DATA / "raw").glob("falco*.yaml")):
    for rule in yaml.safe_load(path.read_text()):
        if "rule" in rule and "desc" in rule:
            add(f"falco-{rule['rule']}", "falco", "Apache-2.0", f"falco/{rule['rule']}", rule["rule"], " ".join(rule["desc"].split()))
for r in lines("raw/advisories.jsonl"):
    values = {k: r[k] for k in ("summary", "package", "ecosystem", "severity", "cve", "fixed")}
    add(r["id"], "github-advisories", "CC-BY-4.0", f"ghsa/{r['package']}", *fill(random.Random(r["id"]), FLAW, values))
for r in lines("raw/releases.jsonl"):
    rng = random.Random(r["id"])
    values = {"app": r["repo"].split("/")[1], "repo": r["repo"], "tag": r["tag"], "date": (r["date"] or "")[:10]}
    add(r["id"], "releases", "CC0-1.0", f"releases/{r['repo']}", *fill(rng, NEW if rng.random() < 0.7 else DONE, values))
for r in lines("raw/incidents.jsonl"):
    add(r["id"], "cloud-incidents", "CC-BY-4.0", f"incidents/{r['id']}", r["title"], r["provider"])
for r in lines("generated.jsonl"):
    add(r["id"], "generated", "CC0-1.0", f"generated/{r['request']}", r["title"], r["summary"])

gold = load()
known = {r["id"] for r in gold}
seen, kept = set(), []
for r in rows:
    if r["id"] not in known and text(r) not in seen:
        seen.add(text(r))
        kept.append(r)
words = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit([text(r) for r in kept + gold])
near = (words.transform([text(r) for r in kept]) @ words.transform([text(r) for r in gold]).T).max(axis=1).toarray().ravel() > 0.5
out = [r for r, close in zip(kept, near) if not close]
(DATA / "pool-all.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out))
print(len(rows), "texts,", len(out), "kept,", int(near.sum()), "too close to the hand-labeled ones")
