"""Measures an exported model with data/review.csv: evaluate.py [FOLDER in models/]"""

import sys

import numpy as np
import onnxruntime as ort
from sklearn.metrics import confusion_matrix, f1_score

import keywords
from common import NATURES, ROOT, text, tokenizer
from review import usable

folder = ROOT / "models" / (sys.argv[1] if len(sys.argv) > 1 else "small-check")
rows = usable()
quiet = ort.SessionOptions()
quiet.log_severity_level = 3
session = ort.InferenceSession(folder / "model.onnx", quiet, providers=["CPUExecutionProvider"])
numbers = tokenizer(folder / "tokenizer.json", 128)
logits = []
for row in rows:
    ids = np.array([numbers(text(row))], dtype=np.int64)
    logits.append(session.run(None, {"input_ids": ids, "attention_mask": np.ones_like(ids)})[0][0])
p = np.exp(np.array(logits) - np.max(logits, axis=1, keepdims=True))
p /= p.sum(axis=1, keepdims=True)

truth = np.array([NATURES.index(r["nature"]) for r in rows])
also = np.array([NATURES.index(r["also"]) if r["also"] else -1 for r in rows])
source = np.array([r["source"] for r in rows])
guess, sure = p.argmax(axis=1), p.max(axis=1)
plain = np.array([NATURES.index(keywords.predict(text(r))[0]) for r in rows])
for name, answer in (("keywords", plain), (folder.name, guess)):
    right = answer == truth
    print(f"{name}: right {right.mean():.0%} of {len(rows)}, macro F1 {f1_score(truth, answer, average='macro'):.2f}")
    print("  ", ", ".join(f"{s} {right[source == s].mean():.0%} of {(source == s).sum()}" for s in np.unique(source)))
fine = (guess == truth) | (guess == also)
for limit in (0.7, 0.8, 0.9):
    print(f"at least {limit:.0%} sure: answers {(sure >= limit).mean():.0%}, right {fine[sure >= limit].mean():.0%}")
print("rows are the truth:", NATURES)
print(confusion_matrix(truth, guess, labels=range(6)))
