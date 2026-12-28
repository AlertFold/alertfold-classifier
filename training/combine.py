"""Labels the pool with every labeler of [data] and splits it.

data/train.jsonl   what all labelers agree on
data/review.csv    set aside before looking at the labels, for a person to check
"""

import csv
import hashlib
import json
from collections import Counter

from common import ROOT
from config import SHARED
from label import ask

settings = SHARED["data"]
rows = [json.loads(line) for line in (ROOT / "data/pool-all.jsonl").open()]
answers = {name: ask(name, rows) for name in settings["labelers"]}


def order(value: str) -> str:
    return hashlib.sha256(f"review/{value}".encode()).hexdigest()


# Whole groups, so that no product or request is on both sides, and as many of each source.
aside, quota = set(), Counter()
sources = sorted({r["source"] for r in rows})
share = {s: settings["review"] // (2 * (len(sources) - 1)) for s in sources} | {"generated": settings["review"] // 2}
for group in sorted({(r["group"], r["source"]) for r in rows}, key=lambda g: order(g[0])):
    if quota[group[1]] < share[group[1]]:
        aside.add(group[0])
        quota[group[1]] += min(4, sum(r["group"] == group[0] for r in rows))

train, review, taken, left = [], [], Counter(), Counter()
for r in sorted(rows, key=lambda r: order(r["id"])):
    votes = {name: max(a[r["id"]], key=a[r["id"]].get) for name, a in answers.items()}
    sure = min(a[r["id"]][votes[name]] for name, a in answers.items())
    agree = len(set(votes.values())) == 1
    if r["group"] in aside:
        if taken[r["group"]] < 4:
            taken[r["group"]] += 1
            review.append(r | {"suggested": next(iter(votes.values())) if agree else "", "nature": "", "votes": " ".join(votes.values())})
    elif agree and sure >= settings["min_probability"]:
        train.append(r | {"nature": next(iter(votes.values())), "probability": round(sure, 3), "labeled_by": settings["labelers"]})
    else:
        left["unsure" if agree else "disagree"] += 1

(ROOT / "data/train.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in sorted(train, key=lambda r: r["id"])))
target = ROOT / "data/review.csv"
if target.exists() and any(r["nature"] or r.get("claude") for r in csv.DictReader(target.open())):
    print("data/review.csv already has answers: left as it is")
else:
    with target.open("w", newline="") as out:
        sheet = csv.DictWriter(out, ["id", "title", "summary", "suggested", "nature", "votes", "source", "group", "license"])
        sheet.writeheader()
        sheet.writerows(review)
print(len(train), "to train,", len(review), "to review, left out:", dict(left))
for source in sources:
    print(f"{source:20}", dict(Counter(r["nature"] for r in train if r["source"] == source)))
