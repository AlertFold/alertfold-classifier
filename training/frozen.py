"""Compares small models as they come, with a layer trained on top: frozen.py MODEL...

uv run --with sentence-transformers python training/frozen.py MODEL...
"""

import sys

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression

from folds import folds, scores, show, texts, y

torch.set_num_threads(3)
for name in sys.argv[1:]:
    try:
        model = SentenceTransformer(name, device="cpu")
        model.max_seq_length = 128
        # E5 was trained with this in front of every text.
        prefix = "query: " if "e5" in name else ""
        x = model.encode([prefix + t for t in texts], batch_size=32, normalize_embeddings=True)
    except Exception as error:
        print(f"{name}: {type(error).__name__}: {str(error)[:200]}", flush=True)
        continue
    runs = []
    for seed in range(3):
        p = np.zeros((len(y), 6))
        for train, test in folds(seed):
            head = LogisticRegression(alpha=0.1, class_weight="balanced", max_iter=2000).fit(x[train], y[train])
            p[np.ix_(test, head.classes_)] = head.predict_proba(x[test])
        runs.append(scores(p))
    millions = sum(v.numel() for v in model.parameters()) / 1e6
    show(f"{name.split('/')[1]} ({millions:.0f}M)", runs)
