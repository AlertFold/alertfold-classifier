"""The original GLiClass Edge v3 on PyTorch, to tell a weak model from a broken export.

uv run --with gliclass python training/original_gliclass.py
"""

import json

from gliclass import GLiClassModel, ZeroShotClassificationPipeline
from transformers import AutoTokenizer

from common import DESCRIPTIONS, NATURES, ROOT, load, text

NAME, REVISION = "knowledgator/gliclass-edge-v3.0", "main"
pipe = ZeroShotClassificationPipeline(
    GLiClassModel.from_pretrained(NAME, revision=REVISION), AutoTokenizer.from_pretrained(NAME, revision=REVISION),
    classification_type="multi-label", device="cpu", progress_bar=False)
print(pipe("One day I will see the world!", ["travel", "dreams", "sport", "science", "politics"], threshold=0.0)[0])

rows = load()
labels = [DESCRIPTIONS[nature] for nature in NATURES]
result = {}
for row, answer in zip(rows, pipe([text(r) for r in rows], labels, threshold=0.0, batch_size=16)):
    scores = {a["label"]: a["score"] for a in answer}
    total = sum(scores.values())
    result[row["id"]] = [round(scores[label] / total, 5) for label in labels]
(ROOT / "results/gliclass-edge-v3-original.json").write_text(json.dumps(result))
