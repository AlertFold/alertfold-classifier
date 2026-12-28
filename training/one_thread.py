"""Speed and memory of one model with one thread, as on a small server: one_thread.py MODEL"""

import resource
import statistics
import sys
import time

import numpy as np
import onnxruntime as ort

import zero_shot
from common import ROOT, load, text, tokenizer

rows = load()[::27]
if sys.argv[1] == "minilm":
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(ROOT / "models/minilm/model_qint8_arm64.onnx", options)
    numbers = tokenizer(ROOT / "models/minilm/tokenizer.json", 256)

    def run(value):
        ids = np.array([numbers(value)], dtype=np.int64)
        session.run(None, {"input_ids": ids, "attention_mask": np.ones_like(ids), "token_type_ids": np.zeros_like(ids)})
else:
    zero_shot.THREADS = 1
    run = zero_shot.Model(sys.argv[1]).logits

times = []
for row in rows:
    start = time.perf_counter()
    run(text(row))
    times.append((time.perf_counter() - start) * 1000)
peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20  # bytes on macOS
print(f"{sys.argv[1]}: median {statistics.median(times[2:]):.1f} ms, worst {max(times[2:]):.1f} ms, peak {peak:.0f} MB")
