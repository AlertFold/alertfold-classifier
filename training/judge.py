"""How well each labeler does on the alerts that are already labeled: judge.py [LABELER...]"""

import sys

import numpy as np

from common import NATURES
from config import SHARED
from folds import RULES, SCRIPTS, rows, scores, show, y
from label import ask

both = {}
for name in sys.argv[1:] or SHARED["labelers"]:
    answers = ask(name, rows)
    both[name] = np.array([[answers[row["id"]][n] for n in NATURES] for row in rows])
    show(name, [scores(both[name])])
if len(both) > 1:
    guesses = np.array([p.argmax(axis=1) for p in both.values()])
    agree = (guesses == guesses[0]).all(axis=0)
    for part, mask in (("rules", RULES), ("scripts", SCRIPTS), ("all", RULES | True)):
        right = (guesses[0] == y)[mask & agree].mean()
        print(f"{part}: they agree on {agree[mask].mean():.0%}, and are then right {right:.0%}")
