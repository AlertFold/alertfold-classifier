"""Joins the labels, the security rules, the advisories and the messages: data/alerts.jsonl."""

import json
import random
import re
from collections import Counter
from pathlib import Path

import yaml

import synthetic
from labels import ALSO, LABELS, SKIP

DATA = Path(__file__).parent.parent / "data"
nature = {number: name for name, numbers in LABELS.items() for number in numbers}
also = {number: name for name, numbers in ALSO.items() for number in numbers}
assert len(nature) == sum(map(len, LABELS.values())), "labeled twice"

rows = []
for number, line in enumerate((DATA / "to-label.jsonl").open(), 1):
    if number in SKIP:
        continue
    row = json.loads(line) | {"nature": nature.get(number, "degradation"), "also": also.get(number)}
    assert row["nature"] != row["also"], number
    rows.append(row)

rng = random.Random(20261228)
falco = []
for path in sorted((DATA / "raw").glob("falco*.yaml")):
    for rule in yaml.safe_load(path.read_text()):
        if "rule" in rule and "desc" in rule:
            falco.append((path.stem, rule["rule"], re.sub(r"\s+", " ", rule["desc"]).strip()))
for file, title, summary in rng.sample(falco, 40):
    rows.append({"id": f"falco-{title}", "source": "falco", "group": f"falco/{title}", "title": title,
                 "summary": summary, "severity": None, "nature": "security", "also": None})

advisories = json.loads((DATA / "raw/github-advisories.json").read_text())
for item in rng.sample(advisories, 40):
    rows.append({"id": item["ghsa_id"], "source": "github-advisories", "group": f"ghsa/{item['package']}",
                 "title": item["summary"], "summary": f"{item['package']} ({item['ecosystem']})",
                 "severity": None, "nature": "vulnerability", "also": None})

synthetic.save(DATA / "synthetic.jsonl")
rows += synthetic.rows
(DATA / "alerts.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
for source, count in sorted(Counter((r["source"], r["nature"]) for r in rows).items()):
    print(*source, count)
print(len(rows), "alerts,", sum(bool(r["also"]) for r in rows), "with a second nature")
