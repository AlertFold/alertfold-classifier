"""AlertFold multi-task encoder trainer: dual 128d heads (dedup/issue) + 22-kind head with 22->7 rollup."""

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
from paths import safe_path
from taxonomy import KIND_LABELS, KIND_TO_NATURE, NATURE_LABELS

# Matches data/KINDS.md verbatim: 20 kinds roll up to 6 natures; `success` + `other` roll up to `none`.
NATURE_TO_ID = {k: i for i, k in enumerate(NATURE_LABELS)}
KIND_TO_ID = {k: i for i, k in enumerate(KIND_LABELS)}


def build_kind_to_nature_matrix(kind_labels: list[str] | None = None) -> np.ndarray:
    labels = kind_labels or KIND_LABELS
    mat = np.zeros((len(labels), len(NATURE_LABELS)), dtype=np.float32)
    for ki, kind in enumerate(labels):
        mat[ki, NATURE_TO_ID[KIND_TO_NATURE[kind]]] = 1.0
    return mat


KIND_TO_NATURE_MATRIX = build_kind_to_nature_matrix(KIND_LABELS)

# Verified per-backbone pooling modes (CLS for IBM Granite, mean for Ettin / LEAF-MT).
DEFAULT_POOLING: dict[str, Literal["cls", "mean"]] = {
    "ibm-granite/granite-embedding-english-r2": "cls",
    "ibm-granite/granite-embedding-97m-multilingual-r2": "cls",
    "ibm-granite/granite-embedding-small-english-r2": "cls",
    "ibm-granite/granite-embedding-30m-english": "cls",
    "jhu-clsp/ettin-encoder-17m": "mean",
    "jhu-clsp/ettin-encoder-32m": "mean",
    "jhu-clsp/ettin-encoder-68m": "mean",
    "MongoDB/mdbr-leaf-mt": "mean",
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
    """Numerically stable CoSENT loss computed strictly in float32.

    Optional `anchor_weight > 0` adds `anchor_weight * MSE(raw_cos, scores)` to
    prevent shift-invariant cone collapse on unscaled [-1, 1] cosine similarities.
    """

    def __init__(
        self,
        scale: float = 20.0,
        scale_by_log_pairs: bool = False,
        anchor_weight: float = 0.0,
    ) -> None:
        super().__init__()
        self.scale = scale
        self.scale_by_log_pairs = scale_by_log_pairs
        self.anchor_weight = anchor_weight

    def forward(self, emb_a: torch.Tensor, emb_b: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        a = F.normalize(emb_a.float(), p=2, dim=-1)
        b = F.normalize(emb_b.float(), p=2, dim=-1)
        s = scores.float()
        raw_cos = (a * b).sum(dim=-1)
        cos_sim = raw_cos * self.scale
        diff = cos_sim[:, None] - cos_sim[None, :]
        mask = s[:, None] < s[None, :]
        n_pairs = int(mask.sum().item())
        if n_pairs == 0:
            loss = cos_sim.sum() * 0.0
        else:
            zeros = torch.zeros(1, device=cos_sim.device, dtype=torch.float32)
            loss = torch.logsumexp(torch.cat([zeros, diff[mask]]), dim=0)
            if self.scale_by_log_pairs:
                loss = loss / max(math.log(n_pairs), 1.0)
        if self.anchor_weight > 0.0:
            loss = loss + self.anchor_weight * F.mse_loss(raw_cos, s)
        return loss


def rolled_up_nature_loss(
    kind_logits: torch.Tensor,
    target_probs_7: torch.Tensor,
    m_22_to_7: torch.Tensor,
) -> torch.Tensor:
    """Compute hierarchical 22->7 soft-target CE strictly in float32 with clamped log."""
    probs_22 = F.softmax(kind_logits.float(), dim=-1)
    probs_7 = probs_22 @ m_22_to_7.float()
    log_probs_7 = probs_7.clamp(min=1e-7).log()
    return -(target_probs_7.float() * log_probs_7).sum(dim=-1).mean()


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
    """Shared backbone -> dual 128d L2-normalized heads + single 22-kind head.

    Nature probabilities (6 natures + none) are computed deterministically by summing
    softmax(kind_logits) via KIND_TO_NATURE_MATRIX so outputs can never contradict.
    """

    def __init__(
        self,
        model_name: str,
        pooling: Literal["cls", "mean"],
        num_kinds: int = len(KIND_LABELS),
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
        # Disable transformers v5 hub-kernel auto-download so training uses native PyTorch ops offline.
        if hasattr(self.backbone, "use_kernels"):
            self.backbone.use_kernels = False
        hidden = self.backbone.config.hidden_size
        self.dedup_proj = nn.Linear(hidden, proj_dim)
        self.issue_proj = nn.Linear(hidden, proj_dim)
        self.cls_norm = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(dropout)
        self.kind_head = nn.Linear(hidden, num_kinds)

    def pool(self, last_hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        if self.pooling == "cls":
            return last_hidden[:, 0]
        mask = attention_mask.unsqueeze(-1).to(last_hidden.dtype)
        return (last_hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        h = self.pool(out, attention_mask)
        dedup_emb = F.normalize(self.dedup_proj(h).float(), p=2, dim=-1)
        issue_emb = F.normalize(self.issue_proj(h).float(), p=2, dim=-1)
        cls_h = self.drop(self.cls_norm(h))
        return dedup_emb, issue_emb, self.kind_head(cls_h)


class ClassificationDataset(Dataset):
    def __init__(self, jsonl_path: str | Path, preprocessor: LogPreprocessor) -> None:
        self.rows = [json.loads(line) for line in Path(jsonl_path).open(encoding="utf-8") if line.strip()]
        self.preprocessor = preprocessor

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        r = self.rows[idx]
        text = self.preprocessor.mask_message(r["raw_message"])
        kind_str = r.get("kind")
        kind_id = KIND_TO_ID[kind_str] if (kind_str and kind_str in KIND_TO_ID) else -1
        nature_str = r.get("nature") or (KIND_TO_NATURE[kind_str] if kind_id >= 0 else "none")
        primary_id = NATURE_TO_ID[nature_str]
        also = r.get("also")
        nature_probs = [0.0] * len(NATURE_LABELS)
        if also and also in NATURE_TO_ID and also != nature_str:
            nature_probs[primary_id] = 0.7
            nature_probs[NATURE_TO_ID[also]] = 0.3
        else:
            nature_probs[primary_id] = 1.0
        # Parse optional 22-kind soft_probs dict for KL-divergence distillation.
        raw_soft = r.get("soft_probs") or r.get("soft_kind_probs")
        soft_kind_probs = [0.0] * len(KIND_LABELS)
        has_soft_kind = 0.0
        if isinstance(raw_soft, dict) and raw_soft:
            s_vals = [max(0.0, float(raw_soft.get(k, 0.0))) for k in KIND_LABELS]
            s_sum = sum(s_vals)
            if s_sum > 0.0:
                soft_kind_probs = [v / s_sum for v in s_vals]
                has_soft_kind = 1.0
        return {
            "text": text,
            "nature_probs": nature_probs,
            "nature_id": primary_id,
            "also_id": NATURE_TO_ID[also] if (also and also in NATURE_TO_ID) else -1,
            "kind_id": kind_id,
            "soft_kind_probs": soft_kind_probs,
            "has_soft_kind": has_soft_kind,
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
            "kind_id": torch.tensor([b["kind_id"] for b in batch], dtype=torch.long),
            "soft_kind_probs": torch.tensor([b["soft_kind_probs"] for b in batch], dtype=torch.float32),
            "has_soft_kind": torch.tensor([b["has_soft_kind"] for b in batch], dtype=torch.float32),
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
    valid = [v for v in values if v >= 0]
    if not valid:
        return torch.ones(num_classes, dtype=torch.float32, device=device)
    counts = np.maximum(np.bincount(np.array(valid), minlength=num_classes), 1)
    w = np.minimum(np.sqrt(len(valid) / (num_classes * counts)), max_weight)
    w = w / max(float(w.mean()), 1e-8)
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
    m_22_to_7: torch.Tensor,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    nat_t, nat_p, nat_also, kind_t, kind_p = [], [], [], [], []
    nat_conf, nat_ok = [], []
    for batch in cls_loader:
        _, _, kl = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
        probs_22 = F.softmax(kl.float(), dim=-1)
        probs_7 = (probs_22 @ m_22_to_7).cpu().numpy()
        kp = probs_22.cpu().numpy()
        nt = batch["nature_id"].numpy()
        na = batch["also_id"].numpy()
        ng = probs_7.argmax(axis=-1)
        nat_t.extend(nt.tolist())
        nat_p.extend(ng.tolist())
        nat_also.extend(na.tolist())
        nat_conf.extend(probs_7.max(axis=-1).tolist())
        nat_ok.extend(((ng == nt) | (ng == na)).tolist())
        kt = batch["kind_id"].numpy()
        kg = kp.argmax(axis=-1)
        for true_k, pred_k in zip(kt, kg):
            if true_k >= 0:
                kind_t.append(int(true_k))
                kind_p.append(int(pred_k))

    nat_t_arr, nat_p_arr, nat_also_arr = np.array(nat_t), np.array(nat_p), np.array(nat_also)
    lenient_truth = np.where(nat_p_arr == nat_also_arr, nat_also_arr, nat_t_arr)
    conf_arr, ok_arr = np.array(nat_conf), np.array(nat_ok)
    sel80 = conf_arr >= 0.80

    strict_f1 = float(f1_score(nat_t_arr, nat_p_arr, average="macro", zero_division=0))
    lenient_f1 = float(f1_score(lenient_truth, nat_p_arr, average="macro", zero_division=0))
    kind_f1 = float(f1_score(kind_t, kind_p, average="macro", zero_division=0)) if kind_t else 0.0

    dedup_auc = 0.0
    if dedup_loader is not None:
        ds, dy = [], []
        for batch in dedup_loader:
            da, _, _ = model(batch["input_ids_a"].to(device), batch["attention_mask_a"].to(device))
            db, _, _ = model(batch["input_ids_b"].to(device), batch["attention_mask_b"].to(device))
            ds.extend((da * db).sum(dim=-1).cpu().numpy().tolist())
            dy.extend(batch["score"].numpy().tolist())
        dedup_auc = _pair_auc(np.array(ds), np.array(dy))

    issue_auc, issue_hard_auc = 0.0, 0.0
    if issue_loader is not None:
        is_, iy = [], []
        for batch in issue_loader:
            _, ia, _ = model(batch["input_ids_a"].to(device), batch["attention_mask_a"].to(device))
            _, ib, _ = model(batch["input_ids_b"].to(device), batch["attention_mask_b"].to(device))
            is_.extend((ia * ib).sum(dim=-1).cpu().numpy().tolist())
            iy.extend(batch["score"].numpy().tolist())
        is_arr, iy_arr = np.array(is_), np.array(iy)
        issue_auc = _pair_auc(is_arr, iy_arr, hard_only=False)
        issue_hard_auc = _pair_auc(is_arr, iy_arr, hard_only=True)

    issue_score = issue_hard_auc if issue_hard_auc > 0.0 else issue_auc
    if dedup_loader is None and issue_loader is None:
        composite = 0.60 * strict_f1 + 0.40 * kind_f1
    else:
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
        "tiny-dummy", pooling="mean", num_kinds=len(KIND_LABELS), proj_dim=128, dropout=0.0, backbone=_TinyDummyBackbone()
    )
    opt = torch.optim.AdamW(model.parameters(), lr=3e-2)
    cosent_fn = CoSENTLoss(scale=20.0, scale_by_log_pairs=True)
    ce_fn = nn.CrossEntropyLoss()
    m_22_to_7 = torch.tensor(KIND_TO_NATURE_MATRIX, dtype=torch.float32)

    ids = torch.randint(1, 255, (64, 16))
    mask = torch.ones((64, 16), dtype=torch.long)
    kinds = torch.arange(64) % len(KIND_LABELS)
    nat_probs = torch.zeros((64, len(NATURE_LABELS)))
    for i in range(64):
        p = NATURE_TO_ID[KIND_TO_NATURE[KIND_LABELS[int(kinds[i])]]]
        if i % 5 == 0:
            nat_probs[i, p] = 0.7
            nat_probs[i, (p + 1) % len(NATURE_LABELS)] = 0.3
        else:
            nat_probs[i, p] = 1.0
    ids_a = torch.randint(1, 255, (64, 16))
    ids_b = torch.where(torch.arange(64)[:, None] % 2 == 0, ids_a, torch.randint(1, 255, (64, 16)))
    scores = torch.where(torch.arange(64) % 2 == 0, torch.ones(64), torch.zeros(64))

    last_loss = float("inf")
    for _ in range(40):
        opt.zero_grad(set_to_none=True)
        _, _, kl = model(ids, mask)
        da, _, _ = model(ids_a, mask)
        db, _, _ = model(ids_b, mask)
        _, ia, _ = model(ids_a, mask)
        _, ib, _ = model(ids_b, mask)
        l_nature = rolled_up_nature_loss(kl, nat_probs, m_22_to_7)
        loss = cosent_fn(ia, ib, scores) + 0.8 * cosent_fn(da, db, scores) + 0.6 * l_nature + 0.4 * ce_fn(kl, kinds)
        loss.backward()
        opt.step()
        last_loss = float(loss.item())

    assert last_loss < 0.35, f"Expected smoke loss < 0.35, got {last_loss:.4f}"
    print(f"smoke_overfit OK: final_loss={last_loss:.4f} (dual 128d + 22->7 rollup + soft also)")


def _atomic_torch_save(obj: dict[str, Any], path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


# What may differ between a run and the one that resumes it.
_NOT_IN_FINGERPRINT = {"output_dir", "resume", "num_workers", "smoke_overfit"}
_DATA_ARGS = (
    "train_templates", "train_dedup_pairs", "train_issue_pairs",
    "val_templates", "val_dedup_pairs", "val_issue_pairs",
)


def training_fingerprint(args: argparse.Namespace) -> dict[str, Any]:
    """The options of a run, with the hash of each data file in place of its path."""
    found = {k: v for k, v in vars(args).items() if k not in _NOT_IN_FINGERPRINT and k not in _DATA_ARGS}
    for name in _DATA_ARGS:
        path = getattr(args, name)
        found[name] = sha256_file(path) if path and Path(path).is_file() else None
    return found


def check_resumable(checkpoint: dict[str, Any], fingerprint: dict[str, Any], path: Path) -> None:
    """Refuses a checkpoint of other data or options: its epochs would count as done."""
    saved = checkpoint.get("fingerprint")
    if saved is None:
        raise ValueError(f"{path} does not say what it was trained on; train without --resume")
    changed = sorted(k for k in saved.keys() | fingerprint.keys() if saved.get(k) != fingerprint.get(k))
    if changed:
        raise ValueError(f"{path} was trained with another {', '.join(changed)}; train without --resume")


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
    m_22_to_7 = torch.tensor(KIND_TO_NATURE_MATRIX, dtype=torch.float32, device=device)

    preprocessor = LogPreprocessor(
        max_length=args.max_length,
        head_tokens=args.head_tokens,
        tail_tokens=args.tail_tokens,
    )
    if args.dummy_backbone:
        class _DummyTok:
            pad_token_id = 0
            def num_special_tokens_to_add(self, pair: bool = False) -> int:
                return 0
            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                return [(hash(w) % 250) + 1 for w in text.split()][: args.max_length] or [1]
            def build_inputs_with_special_tokens(self, ids: list[int]) -> list[int]:
                return ids
        tokenizer = _DummyTok()
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.model_name, revision=args.revision)
    cls_collate = ClsCollate(preprocessor, tokenizer)
    pair_collate = PairCollate(preprocessor, tokenizer)
    g = torch.Generator().manual_seed(args.seed)

    classify_only = bool(getattr(args, "classify_only", False))
    use_dedup = (not classify_only) and args.dedup_weight > 0.0
    use_issue = (not classify_only) and args.issue_weight > 0.0

    cls_train = ClassificationDataset(args.train_templates, preprocessor)
    if len(cls_train) == 0:
        raise ValueError(f"{args.train_templates} has no rows to train on")
    cls_loader = DataLoader(cls_train, batch_size=args.batch_size, shuffle=True, drop_last=False, collate_fn=cls_collate, num_workers=args.num_workers, worker_init_fn=seed_worker, generator=g)

    dedup_loader = None
    if use_dedup:
        if not args.train_dedup_pairs:
            raise ValueError("--train-dedup-pairs is required when dedup_weight > 0 (or pass --classify-only)")
        dedup_train = TextPairDataset(args.train_dedup_pairs, preprocessor)
        if len(dedup_train) == 0:
            raise ValueError(f"{args.train_dedup_pairs} has no rows to train on")
        dedup_loader = DataLoader(dedup_train, batch_size=args.batch_size, shuffle=True, drop_last=False, collate_fn=pair_collate, num_workers=args.num_workers, worker_init_fn=seed_worker, generator=g)

    issue_loader = None
    if use_issue:
        if not args.train_issue_pairs:
            raise ValueError("--train-issue-pairs is required when issue_weight > 0 (or pass --classify-only)")
        issue_train = TextPairDataset(args.train_issue_pairs, preprocessor)
        if len(issue_train) == 0:
            raise ValueError(f"{args.train_issue_pairs} has no rows to train on")
        issue_loader = DataLoader(issue_train, batch_size=args.batch_size, shuffle=True, drop_last=False, collate_fn=pair_collate, num_workers=args.num_workers, worker_init_fn=seed_worker, generator=g)

    val_cls_loader = DataLoader(ClassificationDataset(args.val_templates, preprocessor), batch_size=args.batch_size, shuffle=False, collate_fn=cls_collate)
    val_dedup_loader = DataLoader(TextPairDataset(args.val_dedup_pairs, preprocessor), batch_size=args.batch_size, shuffle=False, collate_fn=pair_collate) if use_dedup and args.val_dedup_pairs and Path(args.val_dedup_pairs).exists() else None
    val_issue_loader = DataLoader(TextPairDataset(args.val_issue_pairs, preprocessor), batch_size=args.batch_size, shuffle=False, collate_fn=pair_collate) if use_issue and args.val_issue_pairs and Path(args.val_issue_pairs).exists() else None

    if args.dummy_backbone:
        backbone = _TinyDummyBackbone()
        model = AlertFoldMultiTaskEncoder(
            model_name="tiny-dummy",
            pooling=pooling,
            num_kinds=len(KIND_LABELS),
            proj_dim=args.proj_dim,
            backbone=backbone,
        ).to(device)
        tokenizer = None
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.model_name, revision=args.revision)
        model = AlertFoldMultiTaskEncoder(
            model_name=args.model_name,
            pooling=pooling,
            num_kinds=len(KIND_LABELS),
            proj_dim=args.proj_dim,
            revision=args.revision,
            attn_implementation=args.attn_impl,
        ).to(device)

    dedup_cosent_fn = CoSENTLoss(
        scale=20.0,
        scale_by_log_pairs=args.scale_cosent_by_batch,
        anchor_weight=args.dedup_anchor_weight,
    )
    issue_cosent_fn = CoSENTLoss(
        scale=20.0,
        scale_by_log_pairs=args.scale_cosent_by_batch,
        anchor_weight=args.issue_anchor_weight,
    )
    kind_w = class_weights(
        [KIND_TO_ID[r["kind"]] for r in cls_train.rows if r.get("kind") in KIND_TO_ID],
        len(KIND_LABELS),
        device,
        max_weight=args.max_class_weight,
    )
    kind_ce = nn.CrossEntropyLoss(weight=kind_w, label_smoothing=0.05)

    head_params = (
        list(model.dedup_proj.parameters())
        + list(model.issue_proj.parameters())
        + list(model.cls_norm.parameters())
        + list(model.kind_head.parameters())
    )
    optimizer = torch.optim.AdamW(
        [
            {"params": model.backbone.parameters(), "lr": args.backbone_lr, "weight_decay": 0.01},
            {"params": head_params, "lr": args.head_lr, "weight_decay": 0.01},
        ]
    )

    steps_per_epoch = max(
        len(cls_loader),
        len(dedup_loader) if dedup_loader is not None else 0,
        len(issue_loader) if issue_loader is not None else 0,
    )
    total_steps = steps_per_epoch * args.epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps
    )
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    last_ckpt_path = out / "last_checkpoint.pt"
    best_score = -1.0
    start_epoch = 1
    fingerprint = training_fingerprint(args)

    if args.resume and last_ckpt_path.exists():
        resumed = torch.load(last_ckpt_path, map_location=device, weights_only=True)
        check_resumable(resumed, fingerprint, last_ckpt_path)
        model.load_state_dict(resumed["state_dict"])
        optimizer.load_state_dict(resumed["optimizer_state_dict"])
        scheduler.load_state_dict(resumed["scheduler_state_dict"])
        best_score = float(resumed.get("best_score", -1.0))
        start_epoch = int(resumed.get("epoch", 0)) + 1
        print(f"Resumed from {last_ckpt_path} at epoch {start_epoch}/{args.epochs} (best={best_score:.4f})", flush=True)
    elif args.resume:
        print(f"WARN: --resume set but {last_ckpt_path} not found; starting from epoch 1", flush=True)

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        cls_iter = itertools.cycle(cls_loader) if len(cls_loader) < steps_per_epoch else iter(cls_loader)
        dedup_iter = (itertools.cycle(dedup_loader) if len(dedup_loader) < steps_per_epoch else iter(dedup_loader)) if dedup_loader is not None else None
        issue_iter = (itertools.cycle(issue_loader) if len(issue_loader) < steps_per_epoch else iter(issue_loader)) if issue_loader is not None else None
        totals = {"issue": 0.0, "dedup": 0.0, "nature": 0.0, "kind": 0.0, "kind_soft": 0.0}
        soft_steps = 0

        for step_idx in range(steps_per_epoch):
            if args.max_steps and step_idx >= args.max_steps:
                break
            cb = {k: v.to(device) for k, v in next(cls_iter).items()}
            db = {k: v.to(device) for k, v in next(dedup_iter).items()} if dedup_iter is not None else None
            ib = {k: v.to(device) for k, v in next(issue_iter).items()} if issue_iter is not None else None

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                _, _, kind_l = model(cb["input_ids"], cb["attention_mask"])
                d_a, d_b = (model(db["input_ids_a"], db["attention_mask_a"])[0], model(db["input_ids_b"], db["attention_mask_b"])[0]) if db is not None else (None, None)
                i_a, i_b = (model(ib["input_ids_a"], ib["attention_mask_a"])[1], model(ib["input_ids_b"], ib["attention_mask_b"])[1]) if ib is not None else (None, None)

            # Hierarchical 22->7 rollup & CoSENT strictly in float32 outside bf16 autocast.
            l_nature = rolled_up_nature_loss(kind_l, cb["nature_probs"], m_22_to_7)
            valid_k = cb["kind_id"] >= 0
            l_kind_ce = kind_ce(kind_l[valid_k].float(), cb["kind_id"][valid_k]) if valid_k.any() else kind_l.sum().float() * 0.0
            has_sk = cb["has_soft_kind"] > 0.5
            if has_sk.any():
                log_p = F.log_softmax(kind_l[has_sk].float(), dim=-1)
                l_kind_soft = -(cb["soft_kind_probs"][has_sk] * log_p).sum(dim=-1).mean()
                l_kind = 0.5 * l_kind_ce + 0.5 * l_kind_soft
                totals["kind_soft"] += l_kind_soft.item()
                soft_steps += 1
            else:
                l_kind = l_kind_ce
            l_dedup = dedup_cosent_fn(d_a, d_b, db["score"]) if db is not None and d_a is not None and d_b is not None else kind_l.sum().float() * 0.0
            l_issue = issue_cosent_fn(i_a, i_b, ib["score"]) if ib is not None and i_a is not None and i_b is not None else kind_l.sum().float() * 0.0
            loss = (
                (args.issue_weight * l_issue if use_issue else 0.0)
                + (args.dedup_weight * l_dedup if use_dedup else 0.0)
                + args.nature_weight * l_nature
                + args.kind_weight * l_kind
            )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            totals["issue"] += l_issue.item()
            totals["dedup"] += l_dedup.item()
            totals["nature"] += l_nature.item()
            totals["kind"] += l_kind.item()

        metrics = evaluate(model, val_cls_loader, val_dedup_loader, val_issue_loader, m_22_to_7, device)
        ran_steps = min(steps_per_epoch, args.max_steps) if args.max_steps else steps_per_epoch
        avg = {k: round(v / max(ran_steps, 1), 4) for k, v in totals.items() if k != "kind_soft"}
        avg["kind_soft"] = round(totals["kind_soft"] / max(soft_steps, 1), 4) if soft_steps else 0.0
        avg["soft_batches"] = soft_steps
        print(f"Epoch {epoch}/{args.epochs} | loss={avg} | val={json.dumps({k: round(v, 4) for k, v in metrics.items()})}", flush=True)

        payload = {
            "model_name": "tiny-dummy" if args.dummy_backbone else args.model_name,
            "revision": args.revision,
            "pooling": pooling,
            "proj_dim": args.proj_dim,
            "dummy_backbone": bool(args.dummy_backbone),
            "seed": args.seed,
            "max_length": args.max_length,
            "head_tokens": args.head_tokens,
            "tail_tokens": args.tail_tokens,
            "nature_labels": NATURE_LABELS,
            "kind_labels": KIND_LABELS,
            "kind_to_nature": KIND_TO_NATURE,
            "train_templates_sha256": fingerprint["train_templates"],
            "train_dedup_pairs_sha256": fingerprint["train_dedup_pairs"],
            "train_issue_pairs_sha256": fingerprint["train_issue_pairs"],
            "val_metrics": metrics,
            "state_dict": model.state_dict(),
        }
        if metrics["composite"] > best_score:
            best_score = metrics["composite"]
            _atomic_torch_save(payload, out / "best_model.pt")
            if tokenizer is not None and hasattr(tokenizer, "save_pretrained"):
                tokenizer.save_pretrained(out)
            print(f"  -> saved best_model.pt (composite={best_score:.4f})", flush=True)

        _atomic_torch_save(
            {
                **payload,
                "epoch": epoch,
                "best_score": best_score,
                "fingerprint": fingerprint,
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
            },
            last_ckpt_path,
        )


def _encoder_defaults() -> dict[str, Any]:
    try:
        from config import SHARED

        return dict(SHARED.get("encoder", {}))
    except Exception:
        return {}


def main() -> None:
    cfg = _encoder_defaults()
    p = argparse.ArgumentParser()
    p.add_argument("--smoke-overfit", action="store_true")
    p.add_argument("--model-name", default=cfg.get("model", "jhu-clsp/ettin-encoder-17m"))
    p.add_argument("--revision", default=cfg.get("revision"))
    p.add_argument("--pooling", choices=["cls", "mean"], default=cfg.get("pooling"))
    p.add_argument("--attn-impl", choices=["sdpa", "eager"], default=cfg.get("attn_impl", "sdpa"))
    p.add_argument("--proj-dim", type=int, default=int(cfg.get("proj_dim", 128)))
    p.add_argument("--max-length", type=int, default=int(cfg.get("max_length", 256)))
    p.add_argument("--head-tokens", type=int, default=int(cfg.get("head_tokens", 180)))
    p.add_argument("--tail-tokens", type=int, default=int(cfg.get("tail_tokens", 74)))
    p.add_argument("--train-templates", default="data/train_templates.jsonl")
    p.add_argument("--train-dedup-pairs", default="data/train_dedup_pairs.jsonl")
    p.add_argument("--train-issue-pairs", default="data/train_issue_pairs.jsonl")
    p.add_argument("--val-templates", default="data/val_templates.jsonl")
    p.add_argument("--val-dedup-pairs", default="data/val_dedup_pairs.jsonl")
    p.add_argument("--val-issue-pairs", default="data/val_issue_pairs.jsonl")
    p.add_argument("--output-dir", default="checkpoints/alertfold_multitask")
    p.add_argument("--epochs", type=int, default=int(cfg.get("epochs", 4)))
    p.add_argument("--batch-size", type=int, default=int(cfg.get("batch_size", 128)))
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--backbone-lr", type=float, default=float(cfg.get("backbone_lr", 3e-5)))
    p.add_argument("--head-lr", type=float, default=float(cfg.get("head_lr", 1e-4)))
    p.add_argument("--issue-weight", type=float, default=1.0)
    p.add_argument("--dedup-weight", type=float, default=0.8)
    p.add_argument("--issue-anchor-weight", type=float, default=0.1)
    p.add_argument("--dedup-anchor-weight", type=float, default=0.0)
    p.add_argument("--nature-weight", type=float, default=0.6)
    p.add_argument("--kind-weight", type=float, default=0.4)
    p.add_argument("--max-class-weight", type=float, default=3.0)
    p.add_argument("--scale-cosent-by-batch", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--resume", action="store_true", help="Resume from <output-dir>/last_checkpoint.pt if present.")
    p.add_argument("--max-steps", type=int, default=0, help="Optional cap on steps per epoch (smoke tests).")
    p.add_argument("--dummy-backbone", action="store_true", help="Use tiny local dummy encoder (offline smoke tests only).")
    p.add_argument("--classify-only", action="store_true", help="Train only the 22-kind + 7-nature classification heads (no pair files needed).")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if args.smoke_overfit:
        _smoke_overfit()
        return
    try:
        args.train_templates = safe_path(args.train_templates)
        args.train_dedup_pairs = safe_path(args.train_dedup_pairs) if (not args.classify_only and args.dedup_weight > 0 and args.train_dedup_pairs) else None
        args.train_issue_pairs = safe_path(args.train_issue_pairs) if (not args.classify_only and args.issue_weight > 0 and args.train_issue_pairs) else None
        args.val_templates = safe_path(args.val_templates)
        args.val_dedup_pairs = safe_path(args.val_dedup_pairs) if (not args.classify_only and args.dedup_weight > 0 and args.val_dedup_pairs) else None
        args.val_issue_pairs = safe_path(args.val_issue_pairs) if (not args.classify_only and args.issue_weight > 0 and args.val_issue_pairs) else None
        args.output_dir = safe_path(args.output_dir)
    except ValueError as error:
        p.error(str(error))
    train(args)


if __name__ == "__main__":
    main()
