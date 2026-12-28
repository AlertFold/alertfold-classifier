"""How often each model is sure, and how often it is then right (the second nature counts)."""

import json

import numpy as np

from common import NATURES, ROOT, load

rows = load()
truth = np.array([NATURES.index(r["nature"]) for r in rows])
other = np.array([NATURES.index(r["also"]) if r["also"] else -1 for r in rows])
source = np.array([r["source"] for r in rows])
parts = {"rules": np.isin(source, ["apa", "kube-prometheus"]), "scripts": source == "synthetic"}

for name in ("tfidf", "minilm-head-i8", "gliclass-v4-edge-q8", "gliner2.5-decide"):
    p = json.loads((ROOT / f"results/{name}.json").read_text())
    p = np.array([p[r["id"]] for r in rows])
    guess, sure = p.argmax(axis=1), p.max(axis=1)
    right = (guess == truth) | (guess == other)
    for limit in (0.5, 0.7, 0.9, 0.95):
        line = f"{name:22}{limit:<6}"
        for part, mask in parts.items():
            asked = mask & (sure >= limit)
            line += f"{part}: {asked.sum():>3} of {mask.sum()}, right {right[asked].mean() if asked.any() else 0:.0%}   "
        print(line)
