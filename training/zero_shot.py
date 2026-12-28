"""Runs a model that takes the labels as text: zero_shot.py MODEL [--time]

Writes results/MODEL.json with a probability per nature and alert. --time only measures,
so that several models can run at once without spoiling the times.
"""

import json
import re
import statistics
import sys
import time

import numpy as np
import onnxruntime as ort

from common import DESCRIPTIONS, NATURES, QUESTION, ROOT, load, text, tokenizer

THREADS = 4
WORDS = re.compile(r"(?:https?://[^\s]+|www\.[^\s]+)|[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}|@[a-z0-9_]+"
                   r"|\w+(?:[-_]\w+)*|\S", re.I)
FILES = {
    "gliclass-edge-v3": "gliclass-edge-v3/model.onnx",
    "gliclass-edge-v3-i8": "gliclass-edge-v3/model_i8.onnx",
    "gliclass-v4-edge-q8": "gliclass-v4-edge/model_q8.onnx",
    "gliner2.5-decide": "gliner2.5-decide/model_fp16.onnx",
}


class Model:
    def __init__(self, name: str):
        self.name = name
        path = ROOT / "models" / FILES[name]
        options = ort.SessionOptions()
        options.intra_op_num_threads = THREADS
        options.log_severity_level = 3
        self.session = ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])
        self.tokenizer = tokenizer(path.parent / "tokenizer.json")

    def ids(self, value: str, special: bool = False) -> list[int]:
        return list(self.tokenizer(value, special))

    def gliner(self, state: str, questions: list) -> tuple[list[int], list[int]]:
        ids, markers = [], []
        opening, closing = self.ids("("), self.ids(")")
        for number, (prompt, labels, descriptions) in enumerate(questions):
            if number:
                ids += self.ids("[SEP_STRUCT]")
            for label, description in (descriptions or {}).items():
                prompt += f" [DESCRIPTION] {label}: {description}"
            ids += opening + self.ids("[P]") + self.ids(prompt) + opening
            for label in labels:
                markers.append(len(ids))
                ids += self.ids("[L]") + self.ids(label)
            ids += closing + closing
        ids += self.ids("[SEP_TEXT]")
        state = state if state.endswith((".", "!", "?")) else state + "."
        for word in WORDS.findall(state.lower()):
            ids += self.ids(word)
        return ids[:512], markers

    def logits(self, value: str) -> np.ndarray:
        inputs = {}
        if self.name.startswith("gliner"):
            ids, markers = self.gliner(value, [(QUESTION, NATURES, DESCRIPTIONS)])
            inputs["marker_positions"] = np.array([markers], dtype=np.int64)
        else:
            labels = "".join(f"<<LABEL>>{DESCRIPTIONS[nature]}" for nature in NATURES)
            prompt = f"{QUESTION}\n" if "v4" in self.name else ""
            ids = self.ids(f"{labels}<<SEP>>{prompt}{value}", special=True)[:512]
        inputs["input_ids"] = np.array([ids], dtype=np.int64)
        inputs["attention_mask"] = np.ones_like(inputs["input_ids"])
        return self.session.run(None, inputs)[0][0][: len(NATURES)].astype(np.float64)


def softmax(logits):
    e = np.exp(logits - logits.max())
    return e / e.sum()


def check_gliner(model: Model):
    """The encoding has to be the one of the model's authors."""
    cases = json.loads((ROOT / "models/gliner2.5-decide/reference.json").read_text())
    for case in cases:
        ids, markers = model.gliner(case["text"], case["questions"])
        assert ids == case["input_ids"], (case["text"], ids, case["input_ids"])
        assert markers == case["marker_positions"]
    print("gliner: the encoding matches", len(cases), "reference cases")


if __name__ == "__main__":
    name = sys.argv[1]
    model, rows = Model(name), load()
    if name.startswith("gliner"):
        check_gliner(model)
    if "--time" in sys.argv:
        times = []
        for row in rows[:: len(rows) // 40]:
            start = time.perf_counter()
            model.logits(text(row))
            times.append((time.perf_counter() - start) * 1000)
        print(f"{name}: median {statistics.median(times[3:]):.0f} ms, worst {max(times[3:]):.0f} ms, {THREADS} threads")
    else:
        result = {row["id"]: softmax(model.logits(text(row))).round(5).tolist() for row in rows}
        (ROOT / f"results/{name}.json").write_text(json.dumps(result))
        print(name, "done")
