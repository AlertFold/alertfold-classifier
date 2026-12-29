"""Multi-task log encoder trainer (CoSENTLoss + pre-norm heads + metadata dropout)."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import random
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

from log_preprocessor import LogPreprocessor, LogRecord

DOMAIN_LABELS = [
    "auth", "network", "database", "storage",
    "k8s_infra", "runtime_app", "hardware", "security",
]
SEVERITY_LABELS = ["info", "warn", "error", "critical"]

DOMAIN_TO_ID = {k: i for i, k in enumerate(DOMAIN_LABELS)}
SEVERITY_TO_ID = {k: i for i, k in enumerate(SEVERITY_LABELS)}

# Verified per-backbone pooling modes (CLS for IBM Granite, mean for Ettin Stage 1).
DEFAULT_POOLING: dict[str, Literal["cls", "mean"]] = {
    "ibm-granite/granite-embedding-small-english-r2": "cls",
    "ibm-granite/granite-embedding-30m-english": "cls",
    "capemox/ettin-encoder-17m-pretrain-50m": "mean",
    "jhu-clsp/ettin-encoder-17m": "mean",
}


def resolve_pooling(model_name: str, explicit: str | None) -> Literal["cls", "mean"]:
    if explicit in ("cls", "mean"):
        return explicit  # type: ignore[return-value]
    if model_name in DEFAULT_POOLING:
        return DEFAULT_POOLING[model_name]
    raise ValueError(f"Unknown pooling for {model_name!r}; pass --pooling cls|mean explicitly.")


def to_record(obj: dict[str, Any]) -> LogRecord:
    return LogRecord(
        raw_message=str(obj["raw_message"]),
        source=str(obj.get("source", "unk")),
        severity=str(obj.get("severity", "unk")),
        service=str(obj.get("service", "unk")),
    )


class CoSENTLoss(nn.Module):
    """Numerically stable CoSENT loss always evaluated in float32."""

    def __init__(self, scale: float = 20.0) -> None:
        super().__init__()
        self.scale = scale

    def forward(self, emb_a: torch.Tensor, emb_b: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        a = F.normalize(emb_a.float(), p=2, dim=-1)
        b = F.normalize(emb_b.float(), p=2, dim=-1)
        s = scores.float()
        cos_sim = (a * b).sum(dim=-1) * self.scale
        diff = cos_sim[:, None] - cos_sim[None, :]
        mask = s[:, None] < s[None, :]
        if not mask.any():
            return cos_sim.sum() * 0.0
        zeros = torch.zeros(1, device=cos_sim.device, dtype=torch.float32)
        return torch.logsumexp(torch.cat([zeros, diff[mask]]), dim=0)


class _TinyDummyBackbone(nn.Module):
    """Tiny local Transformer encoder used only by --smoke-overfit / --smoke-export."""

    def __init__(self, vocab_size: int = 256, hidden_size: int = 64) -> None:
        super().__init__()
        self.config = type("Cfg", (), {"hidden_size": hidden_size})()
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.proj = nn.Linear(hidden_size, hidden_size)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        h = torch.tanh(self.proj(self.embed(input_ids)))
        return type("Out", (), {"last_hidden_state": h})()


class MultiTaskLogEncoder(nn.Module):
    def __init__(
        self,
        model_name: str,
        pooling: Literal["cls", "mean"],
        revision: str | None = None,
        dropout: float = 0.1,
        attn_implementation: str = "eager",
        backbone: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.pooling = pooling
        self.backbone = backbone or AutoModel.from_pretrained(
            model_name,
            revision=revision,
            attn_implementation=attn_implementation,
            dtype=torch.float32,
        )
        hidden = self.backbone.config.hidden_size
        self.cls_norm = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(dropout)
        self.domain_head = nn.Linear(hidden, len(DOMAIN_LABELS))
        self.severity_head = nn.Linear(hidden, len(SEVERITY_LABELS))
        self.noise_head = nn.Linear(hidden, 1)

    def pool(self, last_hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        if self.pooling == "cls":
            return last_hidden[:, 0]
        mask = attention_mask.unsqueeze(-1).to(last_hidden.dtype)
        return (last_hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        h = self.pool(out, attention_mask)
        emb = F.normalize(h.float(), p=2, dim=-1)
        cls_h = self.drop(self.cls_norm(h))
        return (
            emb,
            self.domain_head(cls_h),
            self.severity_head(cls_h),
            self.noise_head(cls_h).squeeze(-1),
        )


class ClassificationDataset(Dataset):
    def __init__(
        self,
        jsonl_path: str | Path,
        preprocessor: LogPreprocessor,
        metadata_dropout: float = 0.4,
        drop_all_prob: float = 0.15,
    ) -> None:
        self.rows = [json.loads(line) for line in Path(jsonl_path).open(encoding="utf-8") if line.strip()]
        self.preprocessor = preprocessor
        self.metadata_dropout = metadata_dropout
        self.drop_all_prob = drop_all_prob

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        r = self.rows[idx]
        text = self.preprocessor.preprocess_text(
            to_record(r), metadata_dropout=self.metadata_dropout, drop_all_prob=self.drop_all_prob
        )
        return {
            "text": text,
            "domain": DOMAIN_TO_ID[r["domain"]],
            "severity": SEVERITY_TO_ID[r["severity_inferred"]],
            "is_noise": float(r["is_noise"]),
        }


class PairSimilarityDataset(Dataset):
    def __init__(
        self,
        jsonl_path: str | Path,
        preprocessor: LogPreprocessor,
        metadata_dropout: float = 0.4,
        drop_all_prob: float = 0.15,
    ) -> None:
        self.rows = [json.loads(line) for line in Path(jsonl_path).open(encoding="utf-8") if line.strip()]
        self.preprocessor = preprocessor
        self.metadata_dropout = metadata_dropout
        self.drop_all_prob = drop_all_prob

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        r = self.rows[idx]
        return {
            "text_a": self.preprocessor.preprocess_text(
                to_record(r["a"]), metadata_dropout=self.metadata_dropout, drop_all_prob=self.drop_all_prob
            ),
            "text_b": self.preprocessor.preprocess_text(
                to_record(r["b"]), metadata_dropout=self.metadata_dropout, drop_all_prob=self.drop_all_prob
            ),
            "score": float(r["score"]),
        }


def pad_tokenized(encoded_list: list[dict[str, list[int]]], pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    max_len = max(len(x["input_ids"]) for x in encoded_list)
    ids, masks = [], []
    for x in encoded_list:
        pad_n = max_len - len(x["input_ids"])
        ids.append(x["input_ids"] + [pad_id] * pad_n)
        masks.append(x["attention_mask"] + [0] * pad_n)
    return torch.tensor(ids, dtype=torch.long), torch.tensor(masks, dtype=torch.long)


def make_cls_collate(preprocessor: LogPreprocessor, tokenizer: Any):
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    def collate(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        enc = [preprocessor.smart_tokenize(b["text"], tokenizer) for b in batch]
        input_ids, attention_mask = pad_tokenized(enc, pad_id)
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "domain": torch.tensor([b["domain"] for b in batch], dtype=torch.long),
            "severity": torch.tensor([b["severity"] for b in batch], dtype=torch.long),
            "is_noise": torch.tensor([b["is_noise"] for b in batch], dtype=torch.float32),
        }

    return collate


def make_pair_collate(preprocessor: LogPreprocessor, tokenizer: Any):
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    def collate(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        enc_a = [preprocessor.smart_tokenize(b["text_a"], tokenizer) for b in batch]
        enc_b = [preprocessor.smart_tokenize(b["text_b"], tokenizer) for b in batch]
        ids_a, mask_a = pad_tokenized(enc_a, pad_id)
        ids_b, mask_b = pad_tokenized(enc_b, pad_id)
        return {
            "input_ids_a": ids_a,
            "attention_mask_a": mask_a,
            "input_ids_b": ids_b,
            "attention_mask_b": mask_b,
            "score": torch.tensor([b["score"] for b in batch], dtype=torch.float32),
        }

    return collate


def class_weights(values: list[int], num_classes: int, device: torch.device, max_weight: float = 3.0) -> torch.Tensor:
    counts = np.maximum(np.bincount(np.array(values), minlength=num_classes), 1)
    w = np.minimum(np.sqrt(len(values) / (num_classes * counts)), max_weight)
    return torch.tensor(w, dtype=torch.float32, device=device)


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


@torch.no_grad()
def evaluate(
    model: MultiTaskLogEncoder,
    cls_loader: DataLoader,
    pair_loader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    dom_t, dom_p, sev_t, sev_p, noise_t, noise_p = [], [], [], [], [], []
    dom_conf, dom_ok = [], []
    for batch in cls_loader:
        _, dl, sl, nl = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
        dp = F.softmax(dl.float(), dim=-1).cpu().numpy()
        sp = F.softmax(sl.float(), dim=-1).cpu().numpy()
        np_ = torch.sigmoid(nl.float()).cpu().numpy()
        dt = batch["domain"].numpy()
        dg = dp.argmax(axis=-1)
        dom_t.extend(dt.tolist())
        dom_p.extend(dg.tolist())
        dom_conf.extend(dp.max(axis=-1).tolist())
        dom_ok.extend((dg == dt).tolist())
        sev_t.extend(batch["severity"].numpy().tolist())
        sev_p.extend(sp.argmax(axis=-1).tolist())
        noise_t.extend(batch["is_noise"].numpy().astype(int).tolist())
        noise_p.extend((np_ >= 0.5).astype(int).tolist())

    sims, labels = [], []
    for batch in pair_loader:
        ea, _, _, _ = model(batch["input_ids_a"].to(device), batch["attention_mask_a"].to(device))
        eb, _, _, _ = model(batch["input_ids_b"].to(device), batch["attention_mask_b"].to(device))
        sims.extend((ea * eb).sum(dim=-1).cpu().numpy().tolist())
        labels.extend(batch["score"].numpy().tolist())

    sims_arr, labels_arr = np.array(sims), np.array(labels)
    bin_mask = (labels_arr >= 0.70) | (labels_arr <= 0.20)
    pair_auc = (
        float(roc_auc_score((labels_arr[bin_mask] >= 0.70).astype(int), sims_arr[bin_mask]))
        if bin_mask.any() and len(np.unique(labels_arr[bin_mask] >= 0.70)) == 2
        else 0.0
    )
    conf_arr, ok_arr = np.array(dom_conf), np.array(dom_ok)
    sel_mask = conf_arr >= 0.80
    dom_f1 = float(f1_score(dom_t, dom_p, average="macro"))
    sev_f1 = float(f1_score(sev_t, sev_p, average="macro"))
    noise_f1 = float(f1_score(noise_t, noise_p, zero_division=0))
    return {
        "domain_macro_f1": dom_f1,
        "severity_macro_f1": sev_f1,
        "noise_f1": noise_f1,
        "pair_roc_auc": pair_auc,
        "domain_cov_80": float(sel_mask.mean()),
        "domain_acc_80": float(ok_arr[sel_mask].mean()) if sel_mask.any() else 0.0,
        "composite": 0.35 * pair_auc + 0.30 * dom_f1 + 0.20 * sev_f1 + 0.15 * noise_f1,
    }


def _smoke_overfit() -> None:
    torch.manual_seed(0)
    model = MultiTaskLogEncoder("tiny-dummy", pooling="mean", dropout=0.0, backbone=_TinyDummyBackbone())
    opt = torch.optim.AdamW(model.parameters(), lr=3e-2)
    cosent_fn = CoSENTLoss(scale=20.0)
    ce_fn = nn.CrossEntropyLoss()
    bce_fn = nn.BCEWithLogitsLoss()

    ids = torch.randint(1, 255, (64, 16))
    mask = torch.ones((64, 16), dtype=torch.long)
    dom = torch.arange(64) % len(DOMAIN_LABELS)
    sev = torch.arange(64) % len(SEVERITY_LABELS)
    noise = (torch.arange(64) % 2).float()
    ids_a = torch.randint(1, 255, (64, 16))
    ids_b = torch.where(torch.arange(64)[:, None] % 2 == 0, ids_a, torch.randint(1, 255, (64, 16)))
    scores = torch.where(torch.arange(64) % 2 == 0, torch.ones(64), torch.zeros(64))

    last_loss = float("inf")
    for _ in range(30):
        opt.zero_grad(set_to_none=True)
        _, dl, sl, nl = model(ids, mask)
        ea, _, _, _ = model(ids_a, mask)
        eb, _, _, _ = model(ids_b, mask)
        loss = cosent_fn(ea, eb, scores) + 0.5 * ce_fn(dl, dom) + 0.3 * ce_fn(sl, sev) + 0.2 * bce_fn(nl, noise)
        loss.backward()
        opt.step()
        last_loss = float(loss.item())

    assert last_loss < 0.2, f"Expected overfit loss < 0.2, got {last_loss:.4f}"
    print(f"smoke_overfit OK: final_loss={last_loss:.4f} (< 0.2)")


def train(args: argparse.Namespace) -> None:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    pooling = resolve_pooling(args.model_name, args.pooling)
    preprocessor = LogPreprocessor(max_length=256, head_tokens=180, tail_tokens=74)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, revision=args.revision)

    cls_train = ClassificationDataset(args.train_templates, preprocessor, args.metadata_dropout, args.drop_all_prob)
    pair_train = PairSimilarityDataset(args.train_pairs, preprocessor, args.metadata_dropout, args.drop_all_prob)
    cls_val = ClassificationDataset(args.val_templates, preprocessor, metadata_dropout=0.0, drop_all_prob=0.0)
    pair_val = PairSimilarityDataset(args.val_pairs, preprocessor, metadata_dropout=0.0, drop_all_prob=0.0)

    g = torch.Generator().manual_seed(args.seed)
    cls_loader = DataLoader(
        cls_train, batch_size=args.batch_size, shuffle=True, drop_last=True,
        collate_fn=make_cls_collate(preprocessor, tokenizer), num_workers=2,
        worker_init_fn=seed_worker, generator=g,
    )
    pair_loader = DataLoader(
        pair_train, batch_size=args.batch_size, shuffle=True, drop_last=True,
        collate_fn=make_pair_collate(preprocessor, tokenizer), num_workers=2,
        worker_init_fn=seed_worker, generator=g,
    )
    val_cls_loader = DataLoader(
        cls_val, batch_size=args.batch_size, shuffle=False,
        collate_fn=make_cls_collate(preprocessor, tokenizer),
    )
    val_pair_loader = DataLoader(
        pair_val, batch_size=args.batch_size, shuffle=False,
        collate_fn=make_pair_collate(preprocessor, tokenizer),
    )

    model = MultiTaskLogEncoder(
        args.model_name,
        pooling=pooling,
        revision=args.revision,
        attn_implementation=args.attn_impl,
    ).to(device)
    cosent_fn = CoSENTLoss(scale=20.0)
    dom_w = class_weights([DOMAIN_TO_ID[r["domain"]] for r in cls_train.rows], len(DOMAIN_LABELS), device)
    sev_w = class_weights([SEVERITY_TO_ID[r["severity_inferred"]] for r in cls_train.rows], len(SEVERITY_LABELS), device)
    dom_ce = nn.CrossEntropyLoss(weight=dom_w, label_smoothing=0.05)
    sev_ce = nn.CrossEntropyLoss(weight=sev_w, label_smoothing=0.05)
    pos_cnt = max(sum(int(r["is_noise"]) for r in cls_train.rows), 1)
    neg_cnt = max(len(cls_train.rows) - pos_cnt, 1)
    noise_bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(min(neg_cnt / pos_cnt, 3.0), device=device))

    head_params = (
        list(model.cls_norm.parameters())
        + list(model.domain_head.parameters())
        + list(model.severity_head.parameters())
        + list(model.noise_head.parameters())
    )
    optimizer = torch.optim.AdamW(
        [
            {"params": model.backbone.parameters(), "lr": args.backbone_lr, "weight_decay": 0.01},
            {"params": head_params, "lr": args.head_lr, "weight_decay": 0.01},
        ]
    )

    steps_per_epoch = max(len(cls_loader), len(pair_loader))
    total_steps = steps_per_epoch * args.epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps
    )
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    best_score = -1.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        cls_iter = itertools.cycle(cls_loader) if len(cls_loader) < steps_per_epoch else iter(cls_loader)
        pair_iter = itertools.cycle(pair_loader) if len(pair_loader) < steps_per_epoch else iter(pair_loader)
        totals = {"cosent": 0.0, "dom": 0.0, "sev": 0.0, "noise": 0.0}

        for _ in range(steps_per_epoch):
            cb = {k: v.to(device) for k, v in next(cls_iter).items()}
            pb = {k: v.to(device) for k, v in next(pair_iter).items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                _, dom_l, sev_l, noise_l = model(cb["input_ids"], cb["attention_mask"])
                l_dom = dom_ce(dom_l, cb["domain"])
                l_sev = sev_ce(sev_l, cb["severity"])
                l_noise = noise_bce(noise_l, cb["is_noise"])
                emb_a, _, _, _ = model(pb["input_ids_a"], pb["attention_mask_a"])
                emb_b, _, _, _ = model(pb["input_ids_b"], pb["attention_mask_b"])

            l_cosent = cosent_fn(emb_a, emb_b, pb["score"])
            loss = args.cosent_weight * l_cosent + 0.5 * l_dom.float() + 0.3 * l_sev.float() + 0.2 * l_noise.float()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            totals["cosent"] += l_cosent.item()
            totals["dom"] += l_dom.item()
            totals["sev"] += l_sev.item()
            totals["noise"] += l_noise.item()

        metrics = evaluate(model, val_cls_loader, val_pair_loader, device)
        avg = {k: round(v / steps_per_epoch, 4) for k, v in totals.items()}
        print(f"Epoch {epoch}/{args.epochs} | loss={avg} | val={json.dumps({k: round(v, 4) for k, v in metrics.items()})}", flush=True)

        if metrics["composite"] > best_score:
            best_score = metrics["composite"]
            torch.save(
                {
                    "model_name": args.model_name,
                    "revision": args.revision,
                    "pooling": pooling,
                    "seed": args.seed,
                    "max_length": 256,
                    "head_tokens": 180,
                    "tail_tokens": 74,
                    "domain_labels": DOMAIN_LABELS,
                    "severity_labels": SEVERITY_LABELS,
                    "train_templates_sha256": sha256_file(args.train_templates),
                    "train_pairs_sha256": sha256_file(args.train_pairs),
                    "val_metrics": metrics,
                    "state_dict": model.state_dict(),
                },
                out / "best_model.pt",
            )
            tokenizer.save_pretrained(out)
            print(f"  -> saved best_model.pt (composite={best_score:.4f})", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--smoke-overfit", action="store_true")
    p.add_argument("--model-name", default="ibm-granite/granite-embedding-small-english-r2")
    p.add_argument("--revision", default=None)
    p.add_argument("--pooling", choices=["cls", "mean"], default=None)
    p.add_argument("--attn-impl", choices=["sdpa", "eager"], default="sdpa")
    p.add_argument("--train-templates", default="data/train_templates.jsonl")
    p.add_argument("--train-pairs", default="data/train_pairs.jsonl")
    p.add_argument("--val-templates", default="data/val_templates.jsonl")
    p.add_argument("--val-pairs", default="data/val_pairs.jsonl")
    p.add_argument("--output-dir", default="checkpoints/granite_r2_multitask")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--backbone-lr", type=float, default=3e-5)
    p.add_argument("--head-lr", type=float, default=1e-4)
    p.add_argument("--cosent-weight", type=float, default=1.0)
    p.add_argument("--metadata-dropout", type=float, default=0.4)
    p.add_argument("--drop-all-prob", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if args.smoke_overfit:
        _smoke_overfit()
        return
    train(args)


if __name__ == "__main__":
    main()
