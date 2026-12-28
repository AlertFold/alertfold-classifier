"""The splits every trained model uses, and its scores."""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

from common import NATURES, load, text

rows = load()
texts = [text(row) for row in rows]
y = np.array([NATURES.index(row["nature"]) for row in rows])
other = np.array([NATURES.index(row["also"]) if row["also"] else -1 for row in rows])
source = np.array([row["source"] for row in rows])
groups = [f"{row['source']}/{row['group']}" for row in rows]
RULES, SCRIPTS = np.isin(source, ["apa", "kube-prometheus"]), source == "synthetic"

# Many products share a rule with other words around it. An alert too close to one of the
# test is left out of the training.
_close = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit_transform(texts)
_close = (_close @ _close.T).toarray() > 0.5


def folds(seed: int):
    for train, test in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(texts, y, groups):
        yield train[~_close[np.ix_(train, test)].any(axis=1)], test


def scores(p: np.ndarray) -> dict:
    guess, sure = p.argmax(axis=1), p.max(axis=1)
    lenient = (guess == y) | (guess == other)
    both = RULES | SCRIPTS
    asked = both & (sure >= 0.7)
    return {"rules": (guess == y)[RULES].mean(), "scripts": (guess == y)[SCRIPTS].mean(),
            "f1": f1_score(y, guess, average="macro"), "answers": asked.sum() / both.sum(),
            "right": lenient[asked].mean() if asked.any() else 0.0}


def show(name: str, runs: list[dict]):
    line = f"{name:44}"
    for key in runs[0]:
        values = [run[key] for run in runs]
        line += f"{key} {np.mean(values):.2f}±{np.std(values):.2f}  "
    print(line, flush=True)
