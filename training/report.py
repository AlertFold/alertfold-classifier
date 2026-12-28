"""Compares everything in results/ with the baselines."""

import json

import numpy as np
from sklearn.metrics import f1_score

import keywords
from common import NATURES, ROOT, load, text

rows = load()
truth = np.array([NATURES.index(r["nature"]) for r in rows])
other = np.array([NATURES.index(r["also"]) if r["also"] else -1 for r in rows])
source = np.array([r["source"] for r in rows])
PARTS = {"rules": np.isin(source, ["apa", "kube-prometheus"]), "falco": source == "falco",
         "ghsa": source == "github-advisories", "scripts": source == "synthetic"}

answers = {
    "today": (np.array([0 if r["severity"] in ("critical", "page", "emergency", "error") else 1 for r in rows]), None),
    "keywords": (np.array([NATURES.index(keywords.predict(text(r))[0]) for r in rows]), None),
}
for path in sorted((ROOT / "results").glob("*.json")):
    p = json.loads(path.read_text())
    p = np.array([p[r["id"]] for r in rows])
    answers[path.stem] = (p.argmax(axis=1), p.max(axis=1))

print(f"{'':22}{'rules':>14}{'scripts':>14}{'falco':>8}{'ghsa':>8}{'macro F1':>10}   sure (p>=0.7): share, right")
for name, (guess, sure) in answers.items():
    right, lenient = guess == truth, (guess == truth) | (guess == other)
    line = f"{name:22}"
    for part in ("rules", "scripts"):
        line += f"{right[PARTS[part]].mean():>7.0%}/{lenient[PARTS[part]].mean():<6.0%}"
    line += f"{right[PARTS['falco']].mean():>8.0%}{right[PARTS['ghsa']].mean():>8.0%}"
    line += f"{f1_score(truth, guess, average='macro'):>10.2f}"
    if sure is not None:
        mask = (sure >= 0.7) & (PARTS["rules"] | PARTS["scripts"])
        base = PARTS["rules"] | PARTS["scripts"]
        line += f"   {mask.sum() / base.sum():.0%}, {lenient[mask].mean():.0%}"
    print(line)
print("\nrules and scripts: strict/lenient, where lenient also accepts the second nature")

print(f"\nF1 by nature\n{'':22}" + "".join(f"{n[:11]:>13}" for n in NATURES))
for name, (guess, _) in answers.items():
    print(f"{name:22}" + "".join(f"{v:>13.2f}" for v in f1_score(truth, guess, average=None, labels=range(6))))
