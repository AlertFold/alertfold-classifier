"""AFM Juri Lite 32M as it comes. Its code, models/juri-lite-32m/juri.py, was read before running it.

uv run --with transformers --with torch python training/juri_zero_shot.py
"""

import json
import sys

import numpy as np
import torch

from common import DESCRIPTIONS, NATURES, QUESTION, ROOT
from folds import rows, scores, show, texts

sys.path.insert(0, str(ROOT / "models/juri-lite-32m"))
from juri import Juri  # noqa: E402

torch.set_num_threads(4)
juri = Juri.load(str(ROOT / "models/juri-lite-32m"), device="cpu")
question = {"nature": {"type": "choice", "instructions": QUESTION, "options": DESCRIPTIONS}}
p = np.array([[juri.ask(value, question)["nature"]["probabilities"][n] for n in NATURES] for value in texts])
show("afm-juri-lite-32m, untrained", [scores(p)])
(ROOT / "results/juri-lite-32m.json").write_text(json.dumps({r["id"]: q.round(5).tolist() for r, q in zip(rows, p)}))
