"""Trains a model of pipeline.toml and exports it to ONNX: train.py [MODEL] [--final]

Without --final it learns only from data/train.jsonl, and the alerts labeled by hand
measure it. With --final it learns from those too, so there is nothing left to measure it
with but data/review.csv.
"""

import argparse
import hashlib
import json
import shutil
import time

import numpy as np
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer

from common import NATURES, ROOT, load, text
from config import SHARED
from export import export

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("model", nargs="?", default="small", choices=SHARED["models"])
parser.add_argument("--final", action="store_true")
parser.add_argument("--seed", type=int, default=0)
options = parser.parse_args()
settings = SHARED["models"][options.model]
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

gold = load()
rows = [json.loads(line) for line in (ROOT / "data/train.jsonl").open()] + (gold if options.final else [])
texts, y = [text(r) for r in rows], np.array([NATURES.index(r["nature"]) for r in rows])
tokenizer = AutoTokenizer.from_pretrained(settings["base"], revision=settings["revision"])


class Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(settings["base"], revision=settings["revision"], dtype=torch.float32,
                                                 attn_implementation="eager")
        self.drop, self.head = nn.Dropout(0.1), nn.Linear(self.encoder.config.hidden_size, len(NATURES))

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(out.dtype)
        return self.head(self.drop((out * mask).sum(1) / mask.sum(1)))


def encode(values, pad="max_length"):
    out = tokenizer(values, padding=pad, truncation=True, max_length=settings["length"], return_tensors="pt")
    return out["input_ids"], out["attention_mask"]


torch.manual_seed(options.seed)
rng = np.random.default_rng(options.seed)
model = Classifier().to(device)
weight = torch.tensor(np.sqrt(len(y) / (6 * np.maximum(np.bincount(y, minlength=6), 1))), dtype=torch.float32, device=device)
loss_of = nn.CrossEntropyLoss(weight=weight, label_smoothing=0.05)
optimizer = torch.optim.AdamW([{"params": model.encoder.parameters(), "lr": settings["rate"]},
                               {"params": model.head.parameters(), "lr": 1e-3}], weight_decay=0.01)
steps = settings["epochs"] * -(-len(rows) // settings["batch"])
schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, [settings["rate"], 1e-3], total_steps=steps, pct_start=0.1)
start, step = time.time(), 0
print(f"{len(rows)} alerts, {steps} steps on {device}", flush=True)
for epoch in range(settings["epochs"]):
    order = rng.permutation(len(rows))
    for at in range(0, len(order), settings["batch"]):
        part = order[at : at + settings["batch"]]
        ids, mask = encode([texts[i] for i in part])
        loss = loss_of(model(ids.to(device), mask.to(device)), torch.tensor(y[part], device=device))
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        schedule.step()
    print(f"epoch {epoch + 1}: loss {loss.item():.3f}, {time.time() - start:.0f} s", flush=True)

out = ROOT / f"models/{options.model}{'' if options.final else '-check'}"
shutil.rmtree(out, ignore_errors=True)
out.mkdir(parents=True)
model = model.eval().cpu()
torch.onnx.export(model, encode(["an example", "another, longer example"], pad=True), str(out / "model-fp32.onnx"),
                  input_names=["input_ids", "attention_mask"], output_names=["logits"], opset_version=17, dynamo=False,
                  dynamic_axes={"input_ids": {0: "batch", 1: "tokens"}, "attention_mask": {0: "batch", 1: "tokens"}, "logits": {0: "batch"}})
tokenizer.save_pretrained(out)

export(out, {"natures": NATURES, "settings": settings, "seed": options.seed, "final": options.final, "alerts": len(rows),
             "train_sha256": hashlib.sha256((ROOT / "data/train.jsonl").read_bytes()).hexdigest()})
