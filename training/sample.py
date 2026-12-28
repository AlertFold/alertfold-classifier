"""Picks the alerts to label: a few of each product, so that no product weighs too much."""

import json
import random
from collections import defaultdict
from pathlib import Path

DATA = Path(__file__).parent.parent / "data"
groups = defaultdict(list)
for line in (DATA / "pool.jsonl").open():
    row = json.loads(line)
    groups[row["source"], row["group"]].append(row)

rng = random.Random(20261228)
picked = []
for key in sorted(groups):
    size = 8 if key[0] == "kube-prometheus" else 3
    picked += rng.sample(groups[key], min(size, len(groups[key])))
with (DATA / "to-label.jsonl").open("w") as out:
    out.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in picked)
print(len(picked), "alerts of", len(groups), "groups")
