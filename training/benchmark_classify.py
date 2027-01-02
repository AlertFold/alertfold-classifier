"""Data-independent classification benchmark & comparison CLI.

Evaluates one or more ONNX bundles or PyTorch checkpoints (`best_model.pt`) on one or more
evaluation JSONLs (single-label `kind`/`nature` OR multi-label `kinds`/`natures` like
`data/heldout.jsonl`). Emits reproducible JSON + Markdown comparison tables with:
  - 6-nature renorm & full 7-nature accuracy (strict & lenient), Macro F1, acc@0.80 (coverage), ECE, Brier
  - 22-kind accuracy (strict & lenient), Macro F1 (on single-label rows), per-kind F1
  - Per-source accuracy breakdown, single-thread latency, and SHA-256 provenance
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import f1_score

from log_preprocessor import LogPreprocessor
from paths import safe_path
from taxonomy import KIND_LABELS, KIND_TO_NATURE, NATURE_LABELS

SIX_NATURES = NATURE_LABELS[:6]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _softmax(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    scaled = logits.astype(np.float64) / max(temp, 1e-6)
    scaled -= scaled.max(axis=-1, keepdims=True)
    e = np.exp(scaled)
    return (e / e.sum(axis=-1, keepdims=True)).astype(np.float32)


def _ece(probs: np.ndarray, correct: np.ndarray, bins: int = 15) -> float:
    conf = probs.max(axis=-1)
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = 0.0
    n = len(conf)
    if n == 0:
        return 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if mask.any():
            total += (mask.sum() / n) * abs(float(correct[mask].mean()) - float(conf[mask].mean()))
    return float(total)


def _brier(probs: np.ndarray, y_true: np.ndarray, n_classes: int) -> float:
    if len(y_true) == 0:
        return 0.0
    oh = np.eye(n_classes, dtype=np.float32)[y_true]
    return float(np.mean(np.sum((probs - oh) ** 2, axis=-1)))


def _fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    valid = y >= 0
    if not valid.any():
        return 1.0
    lv = logits[valid].astype(np.float64)
    yv = y[valid]
    best_t, best_nll = 1.0, float("inf")
    for t in np.geomspace(0.25, 4.0, 61):
        p = _softmax(lv, float(t))
        nll = -float(np.mean(np.log(np.clip(p[np.arange(len(yv)), yv], 1e-7, 1.0))))
        if nll < best_nll:
            best_nll, best_t = nll, float(t)
    return round(best_t, 4)


def _row_text(row: dict[str, Any]) -> str:
    if row.get("raw_message"):
        return str(row["raw_message"])
    t = str(row.get("title") or "").strip()
    s = str(row.get("summary") or "").strip()
    return f"{t}\n{s}".strip()


def _row_truth(row: dict[str, Any]) -> tuple[list[str], list[str], str]:
    """Return (accepted_natures, accepted_kinds, source_label)."""
    src = str(row.get("source_system") or row.get("source") or "unknown")
    kinds = [str(k) for k in (row.get("kinds") or []) if k in KIND_TO_NATURE]
    if not kinds and row.get("kind") in KIND_TO_NATURE:
        kinds = [str(row["kind"])]
    if row.get("secondary_kind") in KIND_TO_NATURE and row["secondary_kind"] not in kinds:
        kinds.append(str(row["secondary_kind"]))

    natures = [str(n) for n in (row.get("natures") or []) if n in NATURE_LABELS]
    if not natures:
        if row.get("nature") in NATURE_LABELS:
            natures = [str(row["nature"])]
        elif kinds:
            natures = list(dict.fromkeys(KIND_TO_NATURE[k] for k in kinds))
    if row.get("also") in NATURE_LABELS and row["also"] not in natures:
        natures.append(str(row["also"]))
    if row.get("secondary_nature") in NATURE_LABELS and row["secondary_nature"] not in natures:
        natures.append(str(row["secondary_nature"]))
    return natures, kinds, src


def load_eval_rows(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


class ClassifyModel:
    """Uniform inference wrapper for ONNX bundles (22-kind or legacy) and PyTorch `.pt` checkpoints."""

    def __init__(self, path: str | Path, tokenizer_dir: str | Path | None = None, threads: int = 1) -> None:
        path = Path(path)
        tokenizer_dir = Path(tokenizer_dir) if tokenizer_dir is not None else None
        self.path = path
        self.threads = threads
        self.kind_labels: list[str] = list(KIND_LABELS)
        self.nature_labels: list[str] = list(NATURE_LABELS)
        self.temperature = 1.0
        self.max_length = 256
        self.head_tokens = 180
        self.tail_tokens = 74
        self.model_sha256 = ""

        if path.suffix == ".pt":
            self._init_pt(path, tokenizer_dir)
        else:
            self._init_onnx(path, tokenizer_dir)

        self.pp = LogPreprocessor(
            max_length=self.max_length,
            head_tokens=self.head_tokens,
            tail_tokens=self.tail_tokens,
        )
        self.m_22_to_7 = np.zeros((len(self.kind_labels), len(self.nature_labels)), dtype=np.float32)
        nat_idx = {n: i for i, n in enumerate(self.nature_labels)}
        for ki, k in enumerate(self.kind_labels):
            self.m_22_to_7[ki, nat_idx[KIND_TO_NATURE[k]]] = 1.0

    def _init_onnx(self, path: Path, tokenizer_dir: Path | None) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        onnx_path = path
        bundle_dir = path if path.is_dir() else path.parent
        if path.is_dir():
            for cand in ("model-gather-i8.onnx", "model-fp32.onnx", "model.onnx"):
                if (path / cand).exists():
                    onnx_path = path / cand
                    break
        self.model_sha256 = _sha256_file(onnx_path)
        manifest_path = bundle_dir / "manifest.json"
        if manifest_path.exists():
            m = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.kind_labels = list(m.get("kind_labels") or KIND_LABELS)
            self.nature_labels = list(m.get("nature_labels") or NATURE_LABELS)
            self.temperature = float(m.get("kind_temperature") or 1.0)
            self.max_length = int(m.get("max_length") or 256)
            self.head_tokens = int(m.get("head_tokens") or 180)
            self.tail_tokens = int(m.get("tail_tokens") or 74)
        tdir = tokenizer_dir or bundle_dir
        tok_file = tdir / "tokenizer.json"
        if not tok_file.exists():
            raise FileNotFoundError(f"tokenizer.json not found in {tdir}")
        self._backend = "onnx"
        self._tok = Tokenizer.from_file(str(tok_file))
        self._tok.no_padding()
        self._tok.no_truncation()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = self.threads
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self._sess = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])
        self._input_names = {i.name for i in self._sess.get_inputs()}

    def _init_pt(self, path: Path, tokenizer_dir: Path | None) -> None:
        import torch
        from transformers import AutoTokenizer
        from train_multitask import AlertFoldMultiTaskEncoder

        self.model_sha256 = _sha256_file(path)
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        self.kind_labels = list(ckpt.get("kind_labels") or KIND_LABELS)
        self.nature_labels = list(ckpt.get("nature_labels") or NATURE_LABELS)
        self.max_length = int(ckpt.get("max_length") or 256)
        self.head_tokens = int(ckpt.get("head_tokens") or 180)
        self.tail_tokens = int(ckpt.get("tail_tokens") or 74)
        model_name = ckpt["model_name"]
        tdir = tokenizer_dir or path.parent
        self._tok = AutoTokenizer.from_pretrained(str(tdir) if (tdir / "tokenizer.json").exists() else model_name, revision=ckpt.get("revision"))
        self._model = AlertFoldMultiTaskEncoder(
            model_name=model_name,
            pooling=ckpt.get("pooling", "mean"),
            num_kinds=len(self.kind_labels),
            proj_dim=int(ckpt.get("proj_dim") or 128),
            revision=ckpt.get("revision"),
        )
        self._model.load_state_dict(ckpt["state_dict"])
        self._model.eval()
        self._backend = "pt"

    def predict_kind_logits(self, texts: list[str], batch_size: int = 64) -> tuple[np.ndarray, float]:
        t0 = time.monotonic()
        chunks: list[np.ndarray] = []
        if self._backend == "onnx":
            pad_id = 0
            for i in range(0, len(texts), batch_size):
                batch_ids = [self.pp.smart_tokenize(t, self._tok)["input_ids"] for t in texts[i : i + batch_size]]
                max_len = max(len(x) for x in batch_ids)
                ids = np.full((len(batch_ids), max_len), pad_id, dtype=np.int64)
                mask = np.zeros((len(batch_ids), max_len), dtype=np.int64)
                for r, seq in enumerate(batch_ids):
                    ids[r, : len(seq)] = seq
                    mask[r, : len(seq)] = 1
                feed = {"input_ids": ids, "attention_mask": mask}
                if "token_type_ids" in self._input_names:
                    feed["token_type_ids"] = np.zeros_like(ids)
                out = self._sess.run(["kind_logits"], feed)[0]
                chunks.append(out.astype(np.float32))
        else:
            import torch

            pad_id = int(self._tok.pad_token_id or 0)
            with torch.no_grad():
                for i in range(0, len(texts), batch_size):
                    batch_ids = [self.pp.smart_tokenize(t, self._tok)["input_ids"] for t in texts[i : i + batch_size]]
                    max_len = max(len(x) for x in batch_ids)
                    ids = torch.full((len(batch_ids), max_len), pad_id, dtype=torch.long)
                    mask = torch.zeros((len(batch_ids), max_len), dtype=torch.long)
                    for r, seq in enumerate(batch_ids):
                        ids[r, : len(seq)] = torch.tensor(seq, dtype=torch.long)
                        mask[r, : len(seq)] = 1
                    _, _, logits = self._model(ids, mask)
                    chunks.append(logits.cpu().numpy().astype(np.float32))
        dt = time.monotonic() - t0
        return (np.concatenate(chunks, axis=0) if chunks else np.zeros((0, len(self.kind_labels)), dtype=np.float32)), dt


def evaluate_logits(
    kind_logits: np.ndarray,
    rows: list[dict[str, Any]],
    *,
    kind_labels: list[str],
    nature_labels: list[str],
    m_22_to_7: np.ndarray,
    temperature: float = 1.0,
) -> dict[str, Any]:
    k_probs = _softmax(kind_logits, temp=temperature)
    n_probs_7 = k_probs @ m_22_to_7
    six_idx = [nature_labels.index(n) for n in SIX_NATURES]
    n_probs_6 = n_probs_7[:, six_idx]
    n_probs_6 = n_probs_6 / np.clip(n_probs_6.sum(axis=-1, keepdims=True), 1e-8, None)

    nat_idx = {n: i for i, n in enumerate(nature_labels)}
    kind_idx = {k: i for i, k in enumerate(kind_labels)}

    # 7-nature & 6-nature & 22-kind scoring (supports multi-label truth like heldout.jsonl)
    n7_strict = n7_lenient = n7_total = 0
    n6_strict = n6_lenient = n6_total = 0
    k_strict = k_lenient = k_total = 0
    y7_single, p7_single, probs7_single, ok7_single = [], [], [], []
    y6_single, p6_single, probs6_single, ok6_single = [], [], [], []
    yk_single, pk_single = [], []
    by_src: dict[str, list[int]] = collections.defaultdict(list)
    by_src_6: dict[str, list[int]] = collections.defaultdict(list)

    for i, row in enumerate(rows):
        acc_n, acc_k, src = _row_truth(row)
        if not acc_n:
            continue
        p7 = int(np.argmax(n_probs_7[i]))
        p7_name = nature_labels[p7]
        hit7_len = p7_name in acc_n
        hit7_str = p7_name == acc_n[0]
        n7_total += 1
        n7_strict += int(hit7_str)
        n7_lenient += int(hit7_len)
        by_src[src].append(int(hit7_len))

        if len(acc_n) == 1:
            y7_single.append(nat_idx[acc_n[0]])
            p7_single.append(p7)
            probs7_single.append(n_probs_7[i])
            ok7_single.append(int(hit7_str))

        acc_n6 = [n for n in acc_n if n in SIX_NATURES]
        if acc_n6:
            p6 = int(np.argmax(n_probs_6[i]))
            p6_name = SIX_NATURES[p6]
            hit6_len = p6_name in acc_n6
            hit6_str = p6_name == acc_n6[0]
            n6_total += 1
            n6_strict += int(hit6_str)
            n6_lenient += int(hit6_len)
            by_src_6[src].append(int(hit6_len))
            if len(acc_n6) == 1:
                y6_single.append(SIX_NATURES.index(acc_n6[0]))
                p6_single.append(p6)
                probs6_single.append(n_probs_6[i])
                ok6_single.append(int(hit6_str))

        if acc_k:
            pk = int(np.argmax(k_probs[i]))
            pk_name = kind_labels[pk]
            k_total += 1
            k_strict += int(pk_name == acc_k[0])
            k_lenient += int(pk_name in acc_k)
            if len(acc_k) == 1:
                yk_single.append(kind_idx[acc_k[0]])
                pk_single.append(pk)

    def _conf80(probs_list: list[np.ndarray], ok_list: list[int]) -> tuple[float, float]:
        if not probs_list:
            return 0.0, 0.0
        pa = np.stack(probs_list, axis=0)
        oa = np.array(ok_list, dtype=np.float32)
        sel = pa.max(axis=-1) >= 0.80
        return float(sel.mean()), (float(oa[sel].mean()) if sel.any() else 0.0)

    cov7, acc7_80 = _conf80(probs7_single, ok7_single)
    cov6, acc6_80 = _conf80(probs6_single, ok6_single)
    p7a = np.stack(probs7_single) if probs7_single else np.zeros((0, len(nature_labels)))
    p6a = np.stack(probs6_single) if probs6_single else np.zeros((0, 6))
    y7a = np.array(y7_single, dtype=np.int64)
    y6a = np.array(y6_single, dtype=np.int64)

    per_kind_f1: dict[str, float] = {}
    if yk_single:
        present = sorted(set(yk_single))
        f1s = f1_score(yk_single, pk_single, labels=present, average=None, zero_division=0)
        per_kind_f1 = {kind_labels[idx]: round(float(val), 4) for idx, val in zip(present, f1s)}

    return {
        "n_7nat": n7_total,
        "nat7_acc_strict": round(n7_strict / max(n7_total, 1), 4),
        "nat7_acc_lenient": round(n7_lenient / max(n7_total, 1), 4),
        "nat7_macro_f1": round(float(f1_score(y7_single, p7_single, average="macro", zero_division=0)), 4) if y7_single else 0.0,
        "nat7_cov_80": round(cov7, 4),
        "nat7_acc_80": round(acc7_80, 4),
        "nat7_ece": round(_ece(p7a, np.array(ok7_single, dtype=np.float32)), 4),
        "nat7_brier": round(_brier(p7a, y7a, len(nature_labels)), 4),
        "n_6nat": n6_total,
        "nat6_acc_strict": round(n6_strict / max(n6_total, 1), 4),
        "nat6_acc_lenient": round(n6_lenient / max(n6_total, 1), 4),
        "nat6_macro_f1": round(float(f1_score(y6_single, p6_single, average="macro", zero_division=0)), 4) if y6_single else 0.0,
        "nat6_cov_80": round(cov6, 4),
        "nat6_acc_80": round(acc6_80, 4),
        "nat6_ece": round(_ece(p6a, np.array(ok6_single, dtype=np.float32)), 4),
        "nat6_brier": round(_brier(p6a, y6a, 6), 4),
        "n_kind": k_total,
        "kind_acc_strict": round(k_strict / max(k_total, 1), 4),
        "kind_acc_lenient": round(k_lenient / max(k_total, 1), 4),
        "kind_macro_f1_single": round(float(f1_score(yk_single, pk_single, average="macro", zero_division=0)), 4) if yk_single else 0.0,
        "per_kind_f1_single": per_kind_f1,
        "per_source_nat7_lenient": {s: round(sum(v) / len(v), 4) for s, v in sorted(by_src.items())},
        "per_source_nat6_lenient": {s: round(sum(v) / len(v), 4) for s, v in sorted(by_src_6.items())},
    }


def _parse_specs(specs: list[str]) -> list[tuple[str, Path]]:
    out = []
    for s in specs:
        if "=" in s:
            label, p = s.split("=", 1)
            out.append((label.strip(), safe_path(p.strip())))
        else:
            path = safe_path(s.strip())
            out.append((path.stem, path))
    return out


def render_markdown(report: dict[str, Any]) -> str:
    lines = ["# Classification Benchmark Report", ""]
    for ds_name, ds_info in report["datasets"].items():
        lines.append(f"## Dataset: `{ds_name}` (n={ds_info['rows']}, sha256=`{ds_info['sha256'][:12]}`)")
        lines.append("")
        lines.append("| Model | T | 6-Nat Acc (L) | 6-Nat F1 | 7-Nat Acc (L) | 7-Nat F1 | Kind Acc (L) | Kind F1 | ECE (7) | ms/item |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for m_name, res in report["results"][ds_name].items():
            lines.append(
                f"| `{m_name}` | {res['temperature']:.3f} | "
                f"{res['nat6_acc_lenient']*100:.1f}% | {res['nat6_macro_f1']:.3f} | "
                f"{res['nat7_acc_lenient']*100:.1f}% | {res['nat7_macro_f1']:.3f} | "
                f"{res['kind_acc_lenient']*100:.1f}% | {res['kind_macro_f1_single']:.3f} | "
                f"{res['nat7_ece']:.3f} | {res['ms_per_item']:.2f} |"
            )
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description="Data-independent classify benchmark across ONNX bundles and/or PyTorch .pt checkpoints.")
    p.add_argument("--model", required=True, action="append", help="label=/path/to/onnx_dir_or_model.pt (repeatable).")
    p.add_argument("--dataset", required=True, action="append", help="label=/path/to/eval.jsonl (repeatable).")
    p.add_argument("--temperature-from", default=None, help="Optional val_templates.jsonl to fit temperature T per model.")
    p.add_argument("--tokenizer-dir", default=None, help="Optional shared tokenizer directory override.")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--out-json", default=None)
    p.add_argument("--out-md", default=None)
    args = p.parse_args()

    models = _parse_specs(args.model)
    datasets = _parse_specs(args.dataset)
    val_rows = load_eval_rows(safe_path(args.temperature_from)) if args.temperature_from else None
    tdir = safe_path(args.tokenizer_dir) if args.tokenizer_dir else None

    report: dict[str, Any] = {
        "models": {},
        "datasets": {name: {"path": str(path), "sha256": _sha256_file(path), "rows": len(load_eval_rows(path))} for name, path in datasets},
        "results": {name: {} for name, _ in datasets},
    }

    loaded_ds = {name: load_eval_rows(path) for name, path in datasets}
    for m_name, m_path in models:
        cm = ClassifyModel(m_path, tokenizer_dir=tdir, threads=args.threads)
        temp = cm.temperature
        if val_rows:
            val_logits, _ = cm.predict_kind_logits([_row_text(r) for r in val_rows], batch_size=args.batch_size)
            k2i = {k: i for i, k in enumerate(cm.kind_labels)}
            vy = np.array([k2i.get(_row_truth(r)[1][0], -1) if _row_truth(r)[1] else -1 for r in val_rows], dtype=np.int64)
            temp = _fit_temperature(val_logits, vy)
        report["models"][m_name] = {
            "path": str(m_path),
            "sha256": cm.model_sha256,
            "max_length": cm.max_length,
            "temperature": temp,
        }
        for ds_name, rows in loaded_ds.items():
            logits, dt = cm.predict_kind_logits([_row_text(r) for r in rows], batch_size=args.batch_size)
            metrics = evaluate_logits(
                logits,
                rows,
                kind_labels=cm.kind_labels,
                nature_labels=cm.nature_labels,
                m_22_to_7=cm.m_22_to_7,
                temperature=temp,
            )
            metrics["temperature"] = temp
            metrics["elapsed_s"] = round(dt, 3)
            metrics["ms_per_item"] = round(1000.0 * dt / max(len(rows), 1), 2)
            report["results"][ds_name][m_name] = metrics

    md = render_markdown(report)
    print(md)
    if args.out_json:
        out_j = safe_path(args.out_json)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.out_md:
        out_m = safe_path(args.out_md)
        out_m.parent.mkdir(parents=True, exist_ok=True)
        out_m.write_text(md + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
