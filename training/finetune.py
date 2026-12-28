"""Trains a whole small model, not only a layer on top: finetune.py MODEL [SEEDS]

uv run --with transformers --with torch python training/finetune.py MODEL

The settings are the same for every model, and weren't tuned with these alerts.
"""

import sys
import time

import numpy as np
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer

from folds import folds, scores, show, texts, y

EPOCHS, BATCH, LENGTH = 10, 16, 128
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


class Classifier(nn.Module):
    def __init__(self, name: str):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(name, dtype=torch.float32)
        self.drop = nn.Dropout(0.1)
        self.head = nn.Linear(self.encoder.config.hidden_size, 6)

    def forward(self, batch):
        out = self.encoder(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1).to(out.dtype)
        return self.head(self.drop((out * mask).sum(1) / mask.sum(1)))


def batches(tokenizer, order):
    for start in range(0, len(order), BATCH):
        part = order[start : start + BATCH]
        # One length for all: the GPU of a Mac compiles again for each new one.
        yield part, tokenizer([texts[i] for i in part], padding="max_length", truncation=True,
                              max_length=LENGTH, return_tensors="pt").to(DEVICE)


def fit(name: str, tokenizer, train: np.ndarray, seed: int) -> Classifier:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Classifier(name).to(DEVICE)
    count = np.bincount(y[train], minlength=6)
    weight = torch.tensor(len(train) / (6 * np.maximum(count, 1)), dtype=torch.float32).sqrt().to(DEVICE)
    loss_of = nn.CrossEntropyLoss(weight=weight, label_smoothing=0.05)
    optimizer = torch.optim.AdamW([{"params": model.encoder.parameters(), "lr": 5e-5},
                                   {"params": model.head.parameters(), "lr": 1e-3}], weight_decay=0.01)
    steps = EPOCHS * -(-len(train) // BATCH)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, [5e-5, 1e-3], total_steps=steps, pct_start=0.1)
    model.train()
    for _ in range(EPOCHS):
        for part, batch in batches(tokenizer, rng.permutation(train)):
            loss = loss_of(model(batch), torch.tensor(y[part]).to(DEVICE))
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
    return model.eval()


if __name__ == "__main__":
    name, seeds = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1
    tokenizer, runs, start = AutoTokenizer.from_pretrained(name), [], time.time()
    for seed in range(seeds):
        p = np.zeros((len(y), 6))
        for train, test in folds(seed):
            model = fit(name, tokenizer, train, seed)
            with torch.no_grad():
                for part, batch in batches(tokenizer, test):
                    p[part] = model(batch).softmax(-1).cpu().numpy()
        runs.append(scores(p))
    show(f"{name.split('/')[1]}, fine-tuned", runs)
    print(f"  {time.time() - start:.0f} s on {DEVICE}")
