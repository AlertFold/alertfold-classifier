"""AlertFold multi-task encoder trainer: dual 128d heads (dedup/issue) + soft nature/also + kind."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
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

from log_preprocessor import LogPreprocessor

# Matches data/KINDS.md: 6 natures + `none` (sum of `success` + `other`); never scaled up to hide `none`.
NATURE_LABELS = [
    "outage",
    "degradation",
    "security",
    "vulnerability",
    "update",
    "task",
    "none",
]
NATURE_TO_ID = {k: i for i, k in enumerate(NATURE_LABELS)}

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


def _text_of(item: str | dict[str, Any]) -> str:
    return item if isinstance(item, str) else str(item["raw_message"])


class CoSENTLoss(nn.Module):
    """Numerically stable CoSENT loss computed in float32.

    When scale_by_log_pairs=True, divides by max(log(num_pairs), 1.0) so gradient
    scale stays balanced when jumping from batch_size=64 to batch_size=512 on GB10.
    """

    def __init__(self, scale: float = 20.0, scale_by_log_pairs: bool = False) -> None:
        super().__init__()
        self.scale = scale
        self.scale_by_log_pairs = scale_by_log_pairs

    def forward(self, emb_a: torch.Tensor, emb_b: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        a = F.normalize(emb_a.float(), p=2, dim=-1)
        b = F.normalize(emb_b.float(), p=2, dim=-1)
        s = scores.float()
        cos_sim = (a * b).sum(dim=-1) * self.scale
        diff = cos_sim[:, None] - cos_sim[None, :]
        mask = s[:, None] < s[None, :]
        n_pairs = int(mask.sum().item())
        if n_pairs == 0:
            return cos_sim.sum() * 0.0
        zeros = torch.zeros(1, device=cos_sim.device, dtype=torch.float32)
        loss = torch.logsumexp(torch.cat([zeros, diff[mask]]), dim=0)
        if self.scale_by_log_pairs:
            loss = loss / max(math.log(n_pairs), 1.0)
        return loss


def soft_cross_entropy(logits: torch.Tensor, target_probs: torch.Tensor) -> torch.Tensor:
    log_probs = F.log_softmax(logits.float(), dim=-1)
    return -(target_probs.float() * log_probs).sum(dim=-1).mean()


class _TinyDummyBackbone(nn.Module):
    """Tiny local encoder used only by --smoke-overfit / --smoke-export."""

    def __init__(self, vocab_size: int = 256, hidden_size: int = 64) -> None:
        super().__init__()
        self.config = type("Cfg", (), {"hidden_size": hidden_size})()
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.proj = nn.Linear(hidden_size, hidden_size)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        h = torch.tanh(self.proj(self.embed(input_ids)))
        return type("Out", (), {"last_hidden_state": h})()


class AlertFoldMultiTaskEncoder(nn.Module):
    """Shared backbone with dual 128d L2-normalized heads + pre-norm nature/kind heads."""

    def __init__(
        self,
        model_name: str,
        num_kinds: int,
        pooling: Literal["cls", "mean"],
        proj_dim: int = 128,
        revision: str | None = None,
        dropout: float = 0.1,
        attn_implementation: str = "eager",
        backbone: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.pooling = pooling
        self.proj_dim = proj_dim
        self.backbone = backbone or AutoModel.from_pretrained(
            model_name,
            revision=revision,
            attn_implementation=attn_implementation,
            dtype=torch.float32,
        )
        hidden = self.backbone.config.hidden_size
        self.dedup_proj = nn.Linear(hidden, proj_dim)
        self.issue_proj = nn.Linear(hidden, proj_dim)
        self.cls_norm = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(dropout)
        self.nature_head = nn.Linear(hidden, len(NATURE_LABELS))
        self.kind_head = nn.Linear(hidden, num_kinds)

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
        dedup_emb = F.normalize(self.dedup_proj(h).float(), p=2, dim=-1)
        issue_emb = F.normalize(self.issue_proj(h).float(), p=2, dim=-1)
        cls_h = self.drop(self.cls_norm(h))
        return dedup_emb, issue_emb, self.nature_head(cls_h), self.kind_head(cls_h)


class ClassificationDataset(Dataset):
    def __init__(
        self,
        jsonl_path: str | Path,
        preprocessor: LogPreprocessor,
        kind_to_id: dict[str, int],
    ) -> None:
        self.rows = [json.loads(line) for line in Path(jsonl_path).open(encoding="utf-8") if line.strip()]
        self.preprocessor = preprocessor
        self.kind_to_id = kind_to_id

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        r = self.rows[idx]
        text = self.preprocessor.mask_message(r["raw_message"])
        nature_probs = [0.0] * len(NATURE_LABELS)
        primary_id = NATURE_TO_ID[r["nature"]]
        also = r.get("also")
        if also and also in NATURE_TO_ID and also != r["nature"]:
            nature_probs[primary_id] = 0.7
            nature_probs[NATURE_TO_ID[also]] = 0.3
        else:
            nature_probs[primary_id] = 1.0
        return {
            "text": text,
            "nature_probs": nature_probs,
            "nature_id": primary_id,
            "also_id": NATURE_TO_ID[also] if (also and also in NATURE_TO_ID) else -1,
            "kind": self.kind_to_id[r["kind"]],
        }


class TextPairDataset(Dataset):
    def __init__(self, jsonl_path: str | Path, preprocessor: LogPreprocessor) -> None:
        self.rows = [json.loads(line) for line in Path(jsonl_path).open(encoding="utf-8") if line.strip()]
        self.preprocessor = preprocessor

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        r = self.rows[idx]
        return {
            "text_a": self.preprocessor.mask_message(_text_of(r["a"])),
            "text_b": self.preprocessor.mask_message(_text_of(r["b"])),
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


# Picklable top-level collate callables (safe under macOS/Windows spawn).
class ClsCollate:
    def __init__(self, preprocessor: LogPreprocessor, tokenizer: Any) -> None:
        self.preprocessor = preprocessor
        self.tokenizer = tokenizer
        self.pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        enc = [self.preprocessor.smart_tokenize(b["text"], self.tokenizer) for b in batch]
        input_ids, attention_mask = pad_tokenized(enc, self.pad_id)
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "nature_probs": torch.tensor([b["nature_probs"] for b in batch], dtype=torch.float32),
            "nature_id": torch.tensor([b["nature_id"] for b in batch], dtype=torch.long),
            "also_id": torch.tensor([b["also_id"] for b in batch], dtype=torch.long),
            "kind": torch.tensor([b["kind"] for b in batch], dtype=torch.long),
        }


class PairCollate:
    def __init__(self, preprocessor: LogPreprocessor, tokenizer: Any) -> None:
        self.preprocessor = preprocessor
        self.tokenizer = tokenizer
        self.pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        enc_a = [self.preprocessor.smart_tokenize(b["text_a"], self.tokenizer) for b in batch]
        enc_b = [self.preprocessor.smart_tokenize(b["text_b"], self.tokenizer) for b in batch]
        ids_a, mask_a = pad_tokenized(enc_a, self.pad_id)
        ids_b, mask_b = pad_tokenized(enc_b, self.pad_id)
        return {
            "input_ids_a": ids_a,
            "attention_mask_a": mask_a,
            "input_ids_b": ids_b,
            "attention_mask_b": mask_b,
            "score": torch.tensor([b["score"] for b in batch], dtype=torch.float32),
        }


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


def _pair_auc(sims: np.ndarray, scores: np.ndarray, hard_only: bool = False) -> float:
    if hard_only:
        mask = np.isclose(scores, 0.75) | np.isclose(scores, 0.15)
        sims, scores = sims[mask], scores[mask]
    y = (scores >= 0.5).astype(int)
    if len(y) == 0 or len(np.unique(y)) < 2:
        return 0.0
    return float(roc_auc_score(y, sims))


@torch.no_grad()
def evaluate(
    model: AlertFoldMultiTaskEncoder,
    cls_loader: DataLoader,
    dedup_loader: DataLoader | None,
    issue_loader: DataLoader | None,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    nat_t, nat_p, nat_also, kind_t, kind_p = [], [], [], [], []
    nat_conf, nat_ok = [], []
    for batch in cls_loader:
        _, _, nl, kl = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
        np_ = F.softmax(nl.float(), dim=-1).cpu().numpy()
        kp = F.softmax(kl.float(), dim=-1).cpu().numpy()
        nt = batch["nature_id"].numpy()
        na = batch["also_id"].numpy()
        ng = np_.argmax(axis=-1)
        nat_t.extend(nt.tolist())
        nat_p.extend(ng.tolist())
        nat_also.extend(na.tolist())
        nat_conf.extend(np_.max(axis=-1).tolist())
        nat_ok.extend(((ng == nt) | (ng == na)).tolist())
        kind_t.extend(batch["kind"].numpy().tolist())
        kind_p.extend(kp.argmax(axis=-1).tolist())

    nat_t_arr, nat_p_arr, nat_also_arr = np.array(nat_t), np.array(nat_p), np.array(nat_also)
    lenient_truth = np.where(nat_p_arr == nat_also_arr, nat_also_arr, nat_t_arr)
    conf_arr, ok_arr = np.array(nat_conf), np.array(nat_ok)
    sel80 = conf_arr >= 0.80

    strict_f1 = float(f1_score(nat_t_arr, nat_p_arr, average="macro", zero_division=0))
    lenient_f1 = float(f1_score(lenient_truth, nat_p_arr, average="macro", zero_division=0))
    kind_f1 = float(f1_score(kind_t, kind_p, average="macro", zero_division=0))

    dedup_auc = 0.0
    if dedup_loader is not None:
        ds, dy = [], []
        for batch in dedup_loader:
            da, _, _, _ = model(batch["input_ids_a"].to(device), batch["attention_mask_a"].to(device))
            db, _, _, _ = model(batch["input_ids_b"].to(device), batch["attention_mask_b"].to(device))
            ds.extend((da * db).sum(dim=-1).cpu().numpy().tolist())
            dy.extend(batch["score"].numpy().tolist())
        dedup_auc = _pair_auc(np.array(ds), np.array(dy))

    issue_auc, issue_hard_auc = 0.0, 0.0
    if issue_loader is not None:
        is_, iy = [], []
        for batch in issue_loader:
            _, ia, _, _ = model(batch["input_ids_a"].to(device), batch["attention_mask_a"].to(device))
            _, ib, _, _ = model(batch["input_ids_b"].to(device), batch["attention_mask_b"].to(device))
            is_.extend((ia * ib).sum(dim=-1).cpu().numpy().tolist())
            iy.extend(batch["score"].numpy().tolist())
        is_arr, iy_arr = np.array(is_), np.array(iy)
        issue_auc = _pair_auc(is_arr, iy_arr, hard_only=False)
        issue_hard_auc = _pair_auc(is_arr, iy_arr, hard_only=True)

    issue_score = issue_hard_auc if issue_hard_auc > 0.0 else issue_auc
    composite = 0.35 * issue_score + 0.25 * dedup_auc + 0.25 * strict_f1 + 0.15 * kind_f1
    return {
        "nature_strict_macro_f1": strict_f1,
        "nature_lenient_macro_f1": lenient_f1,
        "kind_macro_f1": kind_f1,
        "nature_cov_80": float(sel80.mean()),
        "nature_acc_80": float(ok_arr[sel80].mean()) if sel80.any() else 0.0,
        "dedup_roc_auc": dedup_auc,
        "issue_roc_auc": issue_auc,
        "issue_hard_roc_auc": issue_hard_auc,
        "composite": composite,
    }


def _smoke_overfit() -> None:
    torch.manual_seed(0)
    model = AlertFoldMultiTaskEncoder(
        "tiny-dummy", num_kinds=22, pooling="mean", proj_dim=128, dropout=0.0, backbone=_TinyDummyBackbone()
    )
    opt = torch.optim.AdamW(model.parameters(), lr=3e-2)
    cosent_fn = CoSENTLoss(scale=20.0, scale_by_log_pairs=True)
    ce_fn = nn.CrossEntropyLoss()

    ids = torch.randint(1, 255, (64, 16))
    mask = torch.ones((64, 16), dtype=torch.long)
    nat_probs = torch.zeros((64, len(NATURE_LABELS)))
    for i in range(64):
        p = i % 6
        if i % 5 == 0:
            nat_probs[i, p] = 0.7
            nat_probs[i, (p + 1) % 6] = 0.3
        else:
            nat_probs[i, p] = 1.0
    kinds = torch.arange(64) % 22
    ids_a = torch.randint(1, 255, (64, 16))
    ids_b = torch.where(torch.arange(64)[:, None] % 2 == 0, ids_a, torch.randint(1, 255, (64, 16)))
    scores = torch.where(torch.arange(64) % 2 == 0, torch.ones(64), torch.zeros(64))

    last_loss = float("inf")
    for _ in range(40):
        opt.zero_grad(set_to_none=True)
        _, _, nl, kl = model(ids, mask)
        da, _, _, _ = model(ids_a, mask)
        db, _, _, _ = model(ids_b, mask)
        _, ia, _, _ = model(ids_a, mask)
        _, ib, _, _ = model(ids_b, mask)
        loss = (
            cosent_fn(ia, ib, scores)
            + 0.8 * cosent_fn(da, db, scores)
            + 0.6 * soft_cross_entropy(nl, nat_probs)
            + 0.4 * ce_fn(kl, kinds)
        )
        loss.backward()
        opt.step()
        last_loss = float(loss.item())

    assert last_loss < 0.35, f"Expected smoke loss < 0.35 (with soft 0.7/0.3 targets), got {last_loss:.4f}"
    print(f"smoke_overfit OK: final_loss={last_loss:.4f} (dual 128d + soft nature/also + 22 kinds)")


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
    raw_rows = [json.loads(line) for line in Path(args.train_templates).open(encoding="utf-8") if line.strip()]
    kind_labels = sorted({r["kind"] for r in raw_rows})
    kind_to_id = {k: i for i, k in enumerate(kind_labels)}

    preprocessor = LogPreprocessor(max_length=256, head_tokens=180, tail_tokens=74)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, revision=args.revision)

    cls_collate = ClsCollate(preprocessor, tokenizer)
    pair_collate = PairCollate(preprocessor, tokenizer)
    g = torch.Generator().manual_seed(args.seed)
    workers = args.num_workers

    cls_train = ClassificationDataset(args.train_templates, preprocessor, kind_to_id)
    dedup_train = TextPairDataset(args.train_dedup_pairs, preprocessor)
    issue_train = TextPairDataset(args.train_issue_pairs, preprocessor)

    cls_loader = DataLoader(cls_train, batch_size=args.batch_size, shuffle=True, drop_last=True, collate_fn=cls_collate, num_workers=workers, worker_init_fn=seed_worker, generator=g)
    dedup_loader = DataLoader(dedup_train, batch_size=args.batch_size, shuffle=True, drop_last=True, collate_fn=pair_collate, num_workers=workers, worker_init_fn=seed_worker, generator=g)
    issue_loader = DataLoader(issue_train, batch_size=args.batch_size, shuffle=True, drop_last=True, collate_fn=pair_collate, num_workers=workers, worker_init_fn=seed_worker, generator=g)

    val_cls_loader = DataLoader(ClassificationDataset(args.val_templates, preprocessor, kind_to_id), batch_size=args.batch_size, shuffle=False, collate_fn=cls_collate)
    val_dedup_loader = DataLoader(TextPairDataset(args.val_dedup_pairs, preprocessor), batch_size=args.batch_size, shuffle=False, collate_fn=pair_collate) if args.val_dedup_pairs and Path(args.val_dedup_pairs).exists() else None
    val_issue_loader = DataLoader(TextPairDataset(args.val_issue_pairs, preprocessor), batch_size=args.batch_size, shuffle=False, collate_fn=pair_collate) if args.val_issue_pairs and Path(args.val_issue_pairs).exists() else None

    model = AlertFoldMultiTaskEncoder(
        model_name=args.model_name,
        num_kinds=len(kind_labels),
        pooling=pooling,
        proj_dim=args.proj_dim,
        revision=args.revision,
        attn_implementation=args.attn_impl,
    ).to(device)

    cosent_fn = CoSENTLoss(scale=20.0, scale_by_log_pairs=args.scale_cosent_by_batch)
    kind_w = class_weights([kind_to_id[r["kind"]] for r in cls_train.rows], len(kind_labels), device)
    kind_ce = nn.CrossEntropyLoss(weight=kind_w, label_smoothing=0.05)

    head_params = (
        list(model.dedup_proj.parameters())
        + list(model.issue_proj.parameters())
        + list(model.cls_norm.parameters())
        + list(model.nature_head.parameters())
        + list(model.kind_head.parameters())
    )
    optimizer = torch.optim.AdamW(
        [
            {"params": model.backbone.parameters(), "lr": args.backbone_lr, "weight_decay": 0.01},
            {"params": head_params, "lr": args.head_lr, "weight_decay": 0.01},
        ]
    )

    steps_per_epoch = max(len(cls_loader), len(dedup_loader), len(issue_loader))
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
        dedup_iter = itertools.cycle(dedup_loader) if len(dedup_loader) < steps_per_epoch else iter(dedup_loader)
        issue_iter = itertools.cycle(issue_loader) if len(issue_loader) < steps_per_epoch else iter(issue_loader)
        totals = {"issue": 0.0, "dedup": 0.0, "nature": 0.0, "kind": 0.0}

        for _ in range(steps_per_epoch):
            cb = {k: v.to(device) for k, v in next(cls_iter).items()}
            db = {k: v.to(device) for k, v in next(dedup_iter).items()}
            ib = {k: v.to(device) for k, v in next(issue_iter).items()}

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                _, _, nat_l, kind_l = model(cb["input_ids"], cb["attention_mask"])
                d_a, _, _, _ = model(db["input_ids_a"], db["attention_mask_a"])
                d_b, _, _, _ = model(db["input_ids_b"], db["attention_mask_b"])
                _, i_a, _, _ = model(ib["input_ids_a"], ib["attention_mask_a"])
                _, i_b, _, _ = model(ib["input_ids_b"], ib["attention_mask_b"])

            # Losses in float32 outside bf16 autocast.
            l_nature = soft_cross_entropy(nat_l, cb["nature_probs"])
            l_kind = kind_ce(kind_l.float(), cb["kind"])
            l_dedup = cosent_fn(d_a, d_b, db["score"])
            l_issue = cosent_fn(i_a, i_b, ib["score"])
            loss = l_issue + 0.8 * l_dedup + 0.6 * l_nature + 0.4 * l_kind

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            totals["issue"] += l_issue.item()
            totals["dedup"] += l_dedup.item()
            totals["nature"] += l_nature.item()
            totals["kind"] += l_kind.item()

        metrics = evaluate(model, val_cls_loader, val_dedup_loader, val_issue_loader, device)
        avg = {k: round(v / steps_per_epoch, 4) for k, v in totals.items()}
        print(f"Epoch {epoch}/{args.epochs} | loss={avg} | val={json.dumps({k: round(v, 4) for k, v in metrics.items()})}", flush=True)

        if metrics["composite"] > best_score:
            best_score = metrics["composite"]
            torch.save(
                {
                    "model_name": args.model_name,
                    "revision": args.revision,
                    "pooling": pooling,
                    "proj_dim": args.proj_dim,
                    "seed": args.seed,
                    "max_length": 256,
                    "head_tokens": 180,
                    "tail_tokens": 74,
                    "nature_labels": NATURE_LABELS,
                    "kind_labels": kind_labels,
                    "train_templates_sha256": sha256_file(args.train_templates),
                    "train_dedup_pairs_sha256": sha256_file(args.train_dedup_pairs),
                    "train_issue_pairs_sha256": sha256_file(args.train_issue_pairs),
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
    p.add_argument("--model-name", default="ibm-granite/granite-embedding-30m-english")
    p.add_argument("--revision", default=None)
    p.add_argument("--pooling", choices=["cls", "mean"], default=None)
    p.add_argument("--attn-impl", choices=["sdpa", "eager"], default="sdpa")
    p.add_argument("--proj-dim", type=int, default=128)
    p.add_argument("--train-templates", default="data/train_templates.jsonl")
    p.add_argument("--train-dedup-pairs", default="data/train_dedup_pairs.jsonl")
    p.add_argument("--train-issue-pairs", default="data/train_issue_pairs.jsonl")
    p.add_argument("--val-templates", default="data/val_templates.jsonl")
    p.add_argument("--val-dedup-pairs", default="data/val_dedup_pairs.jsonl")
    p.add_argument("--val-issue-pairs", default="data/val_issue_pairs.jsonl")
    p.add_argument("--output-dir", default="checkpoints/alertfold_multitask")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--backbone-lr", type=float, default=3e-5)
    p.add_argument("--head-lr", type=float, default=1e-4)
    p.add_argument("--scale-cosent-by-batch", action="store_true", default=True)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if args.smoke_overfit:
        _smoke_overfit()
        return
    train(args)


if __name__ == "__main__":
    main()
