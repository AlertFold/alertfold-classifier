"""Makes what the service needs from model-fp32.onnx, without training: export.py [FOLDER in models/]

Only the word table becomes 8-bit. With all of it in 8 bits the file is 23 MB instead of 55,
but another version of ONNX Runtime then gives other probabilities, up to 0.3 away.
"""

import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from sklearn.metrics import f1_score

from common import NATURES, ROOT, load, text, tokenizer
from review import usable


def probabilities(model: Path, values: list[str], length: int) -> np.ndarray:
    quiet = ort.SessionOptions()
    quiet.log_severity_level = 3
    session = ort.InferenceSession(model, quiet, providers=["CPUExecutionProvider"])
    numbers = tokenizer(model.parent / "tokenizer.json", length)
    logits = []
    for value in values:
        ids = np.array([list(numbers(value))], dtype=np.int64)
        logits.append(session.run(None, {"input_ids": ids, "attention_mask": np.ones_like(ids)})[0][0])
    e = np.exp(np.array(logits) - np.max(logits, axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def measure(folder: Path, name: str, tests: list[dict], length: int) -> dict:
    truth = np.array([NATURES.index(r["nature"]) for r in tests])
    also = np.array([NATURES.index(r["also"]) if r.get("also") else -1 for r in tests])
    source = np.array([r["source"] for r in tests])
    result = {}
    for file in ("model-fp32.onnx", "model.onnx"):
        p = probabilities(folder / file, [text(r) for r in tests], length)
        guess, sure = p.argmax(axis=1), p.max(axis=1)
        right, fine = guess == truth, (guess == truth) | (guess == also)
        result[file] = {"accuracy": right.mean(), "macro_f1": f1_score(truth, guess, average="macro"),
                        **{f"accuracy {s}": right[source == s].mean() for s in np.unique(source)},
                        **{f"sure {t}": [(sure >= t).mean(), fine[sure >= t].mean() if (sure >= t).any() else 0] for t in (0.7, 0.8, 0.9)}}
        print(name, file, json.dumps(result[file], default=lambda v: round(float(v), 3)), flush=True)
    return result


def export(folder: Path, card: dict) -> None:
    """Writes model.onnx, card.json with the scores, and expected.json for the tests of the service."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(folder / "model-fp32.onnx", folder / "model.onnx", weight_type=QuantType.QInt8, op_types_to_quantize=["Gather"])
    gold, length = load(), card["settings"]["length"]
    # The final model learned from the gold alerts: they can't measure it.
    card["scores"] = {} if card["final"] else {"labeled by hand": measure(folder, "labeled by hand", gold, length)}
    if tests := usable():
        card["scores"]["review"] = measure(folder, f"review ({len(tests)})", tests, length)
    (folder / "card.json").write_text(json.dumps(card, indent=2, default=lambda v: round(float(v), 4)) + "\n")
    samples = [text(r) for r in gold[:: len(gold) // 40]]
    expected = [{"text": t, "probabilities": p.round(5).tolist()} for t, p in zip(samples, probabilities(folder / "model.onnx", samples, length).astype(float))]
    (folder / "expected.json").write_text(json.dumps(expected, ensure_ascii=False))
    print(folder, {f.name: f"{f.stat().st_size / 1e6:.1f} MB" for f in folder.glob("*.onnx")})


if __name__ == "__main__":
    where = ROOT / "models" / (sys.argv[1] if len(sys.argv) > 1 else "small")
    export(where, json.loads((where / "card.json").read_text()))
