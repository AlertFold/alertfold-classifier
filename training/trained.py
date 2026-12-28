"""Trains the small models and scores each alert with a model that never saw it or its like."""

import json
import statistics
import time

import numpy as np
import onnxruntime as ort
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline, make_union

from common import NATURES, ROOT, load, text, tokenizer

rows = load()
texts = [text(row) for row in rows]
y = np.array([NATURES.index(row["nature"]) for row in rows])
groups = [f"{row['source']}/{row['group']}" for row in rows]

# Many products share a rule with other words around it ("X changed state N times"). An
# alert too close to one of the test is left out of the training.
close = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit_transform(texts)
close = (close @ close.T).toarray() > 0.5


def embed(file: str) -> np.ndarray:
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.log_severity_level = 3
    session = ort.InferenceSession(ROOT / "models/minilm" / file, options, providers=["CPUExecutionProvider"])
    numbers = tokenizer(ROOT / "models/minilm/tokenizer.json", 256)
    vectors, times = [], []
    for value in texts:
        start = time.perf_counter()
        ids = np.array([numbers(value)], dtype=np.int64)
        out = session.run(None, {"input_ids": ids, "attention_mask": np.ones_like(ids),
                                 "token_type_ids": np.zeros_like(ids)})[0][0].mean(axis=0)
        vectors.append(out / np.linalg.norm(out))
        times.append((time.perf_counter() - start) * 1000)
    print(f"{file}: median {statistics.median(times):.1f} ms")
    return np.array(vectors)


def tfidf():
    return make_pipeline(
        make_union(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
                   TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
        LogisticRegression(alpha=0.1, class_weight="balanced", max_iter=2000))


def head():
    return LogisticRegression(alpha=0.1, class_weight="balanced", max_iter=2000)


def cross_validate(name: str, make, x):
    out, dropped = np.zeros((len(rows), len(NATURES))), 0
    for train, test in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(texts, y, groups):
        near = close[np.ix_(train, test)].any(axis=1)
        dropped += near.sum()
        train = train[~near]
        model = make().fit([x[i] for i in train], y[train])
        out[np.ix_(test, model.classes_)] = model.predict_proba([x[i] for i in test])
    result = {row["id"]: p.round(5).tolist() for row, p in zip(rows, out)}
    (ROOT / f"results/{name}.json").write_text(json.dumps(result))
    print(name, "done,", dropped, "near copies left out")


cross_validate("tfidf", tfidf, texts)
cross_validate("minilm-head", head, embed("model.onnx"))
cross_validate("minilm-head-i8", head, embed("model_qint8_arm64.onnx"))
