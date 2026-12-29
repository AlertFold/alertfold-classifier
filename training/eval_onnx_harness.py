"""Batched INT8 ONNX evaluation harness reading manifest.json and enforcing commercial-safe gates."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from scipy.stats import spearmanr
from sklearn.metrics import adjusted_rand_score, f1_score, precision_recall_curve, roc_auc_score
from transformers import AutoTokenizer

from log_preprocessor import DrainTemplateExtractor, LogPreprocessor, LogRecord
from train_multitask import DOMAIN_LABELS, DOMAIN_TO_ID, SEVERITY_LABELS, SEVERITY_TO_ID, to_record


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(shifted)
    return e / e.sum(axis=-1, keepdims=True)


def compute_ece_brier(probs: np.ndarray, truth: np.ndarray, n_bins: int = 15) -> tuple[float, float]:
    conf = probs.max(axis=-1)
    pred = probs.argmax(axis=-1)
    acc = (pred == truth).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (conf > lo) & (conf <= hi)
        if mask.any():
            ece += mask.mean() * abs(acc[mask].mean() - conf[mask].mean())
    one_hot = np.eye(probs.shape[-1])[truth]
    brier = float(np.mean(np.sum((probs - one_hot) ** 2, axis=-1)))
    return float(ece), brier


class OnnxLogEvaluator:
    def __init__(
        self,
        onnx_path: str | Path,
        tokenizer_dir: str | Path | None = None,
        intra_op_threads: int = 1,
    ) -> None:
        onnx_path = Path(onnx_path)
        tok_dir = Path(tokenizer_dir) if tokenizer_dir else onnx_path.parent
        meta_path = onnx_path.parent / "manifest.json"
        if not meta_path.exists():
            meta_path = onnx_path.parent / "card.json"

        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            pp = meta.get("preprocess", {})
            self.preprocessor = LogPreprocessor(
                max_length=int(pp.get("max_length", 256)),
                head_tokens=int(pp.get("head_tokens", 180)),
                tail_tokens=int(pp.get("tail_tokens", 74)),
            )
            self.noise_threshold = float(meta.get("noise_threshold", 0.5))
        else:
            self.preprocessor = LogPreprocessor(max_length=256, head_tokens=180, tail_tokens=74)
            self.noise_threshold = 0.5

        self.tokenizer = AutoTokenizer.from_pretrained(str(tok_dir))
        self.pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = intra_op_threads
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.enable_mem_pattern = False
        opts.log_severity_level = 3
        self.session = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])

    def predict_batch(
        self,
        records: list[LogRecord],
        batch_size: int = 64,
        drop_all_metadata: bool = False,
    ) -> dict[str, np.ndarray]:
        all_emb, all_dom, all_sev, all_noise = [], [], [], []
        drop_p = 1.0 if drop_all_metadata else 0.0

        for i in range(0, len(records), batch_size):
            chunk = records[i : i + batch_size]
            encoded = [
                self.preprocessor.smart_tokenize(
                    self.preprocessor.preprocess_text(r, metadata_dropout=0.0, drop_all_prob=drop_p),
                    self.tokenizer,
                )
                for r in chunk
            ]
            max_len = max(len(x["input_ids"]) for x in encoded)
            input_ids = np.full((len(chunk), max_len), self.pad_id, dtype=np.int64)
            attn_mask = np.zeros((len(chunk), max_len), dtype=np.int64)
            for row_idx, x in enumerate(encoded):
                n = len(x["input_ids"])
                input_ids[row_idx, :n] = x["input_ids"]
                attn_mask[row_idx, :n] = x["attention_mask"]

            emb, dom_logits, sev_logits, noise_logit = self.session.run(
                ["embedding", "domain_logits", "severity_logits", "noise_logit"],
                {"input_ids": input_ids, "attention_mask": attn_mask},
            )
            all_emb.append(emb)
            all_dom.append(dom_logits)
            all_sev.append(sev_logits)
            all_noise.append(noise_logit)

        return {
            "embedding": np.concatenate(all_emb, axis=0),
            "domain_logits": np.concatenate(all_dom, axis=0),
            "severity_logits": np.concatenate(all_sev, axis=0),
            "noise_logit": np.concatenate(all_noise, axis=0),
        }


def eval_categorization(
    evaluator: OnnxLogEvaluator,
    templates_jsonl: str | Path,
    drop_all_metadata: bool = False,
) -> dict[str, Any]:
    rows = [json.loads(line) for line in Path(templates_jsonl).open(encoding="utf-8") if line.strip()]
    records = [to_record(r) for r in rows]
    preds = evaluator.predict_batch(records, drop_all_metadata=drop_all_metadata)

    y_dom_true = np.array([DOMAIN_TO_ID[r["domain"]] for r in rows])
    y_sev_true = np.array([SEVERITY_TO_ID[r["severity_inferred"]] for r in rows])
    y_noise_true = np.array([int(r["is_noise"]) for r in rows])

    dom_probs = softmax(preds["domain_logits"])
    sev_probs = softmax(preds["severity_logits"])
    y_dom_pred = dom_probs.argmax(axis=-1)
    y_sev_pred = sev_probs.argmax(axis=-1)
    noise_logit_thr = float(np.log(evaluator.noise_threshold / (1.0 - evaluator.noise_threshold)))
    y_noise_pred = (preds["noise_logit"] >= noise_logit_thr).astype(int)

    dom_ece, dom_brier = compute_ece_brier(dom_probs, y_dom_true)
    dom_conf = dom_probs.max(axis=-1)
    sel80 = dom_conf >= 0.80
    dom_per_class = f1_score(
        y_dom_true, y_dom_pred, labels=list(range(len(DOMAIN_LABELS))), average=None, zero_division=0
    )
    sev_per_class = f1_score(
        y_sev_true, y_sev_pred, labels=list(range(len(SEVERITY_LABELS))), average=None, zero_division=0
    )

    return {
        "domain_macro_f1": float(f1_score(y_dom_true, y_dom_pred, average="macro")),
        "severity_macro_f1": float(f1_score(y_sev_true, y_sev_pred, average="macro")),
        "noise_f1": float(f1_score(y_noise_true, y_noise_pred, average="binary", zero_division=0)),
        "domain_ece": dom_ece,
        "domain_brier": dom_brier,
        "domain_cov_80": float(sel80.mean()),
        "domain_acc_80": float((y_dom_pred[sel80] == y_dom_true[sel80]).mean()) if sel80.any() else 0.0,
        "domain_per_class_f1": {lbl: round(float(v), 4) for lbl, v in zip(DOMAIN_LABELS, dom_per_class)},
        "severity_per_class_f1": {lbl: round(float(v), 4) for lbl, v in zip(SEVERITY_LABELS, sev_per_class)},
    }


def _pair_cosines(evaluator: OnnxLogEvaluator, rows: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, float]:
    emb_a = evaluator.predict_batch([to_record(r["a"]) for r in rows])["embedding"]
    emb_b = evaluator.predict_batch([to_record(r["b"]) for r in rows])["embedding"]
    norm_a = np.linalg.norm(emb_a, axis=-1)
    norm_b = np.linalg.norm(emb_b, axis=-1)
    max_norm_err = float(max(np.max(np.abs(norm_a - 1.0)), np.max(np.abs(norm_b - 1.0))))
    cos = np.sum(emb_a * emb_b, axis=-1) / (norm_a * norm_b + 1e-12)
    scores = np.array([float(r["score"]) for r in rows])
    return cos, scores, max_norm_err


def calibrate_pair_threshold(evaluator: OnnxLogEvaluator, val_pairs_jsonl: str | Path) -> float:
    rows = [json.loads(line) for line in Path(val_pairs_jsonl).open(encoding="utf-8") if line.strip()]
    cos, scores, _ = _pair_cosines(evaluator, rows)
    y_true = (scores >= 0.5).astype(int)
    prec, rec, thr = precision_recall_curve(y_true, cos)
    f1s = (2 * prec[:-1] * rec[:-1]) / np.clip(prec[:-1] + rec[:-1], 1e-9, None)
    return float(thr[int(np.argmax(f1s))])


def eval_incident_pairs(
    evaluator: OnnxLogEvaluator,
    test_pairs_jsonl: str | Path,
    locked_threshold: float,
) -> dict[str, float]:
    rows = [json.loads(line) for line in Path(test_pairs_jsonl).open(encoding="utf-8") if line.strip()]
    cos, scores, max_norm_err = _pair_cosines(evaluator, rows)
    y_all = (scores >= 0.5).astype(int)
    overall_auc = float(roc_auc_score(y_all, cos))
    locked_f1 = float(f1_score(y_all, (cos >= locked_threshold).astype(int), zero_division=0))

    hard_mask = np.isclose(scores, 0.75) | np.isclose(scores, 0.15)
    if hard_mask.any() and len(np.unique(scores[hard_mask] >= 0.5)) == 2:
        y_hard = (scores[hard_mask] >= 0.5).astype(int)
        hard_auc = float(roc_auc_score(y_hard, cos[hard_mask]))
        hard_f1 = float(f1_score(y_hard, (cos[hard_mask] >= locked_threshold).astype(int), zero_division=0))
    else:
        hard_auc, hard_f1 = 0.0, 0.0

    rho = float(spearmanr(scores, cos).statistic)
    return {
        "pair_roc_auc": overall_auc,
        "pair_hard_roc_auc": hard_auc,
        "pair_hard_f1_at_val_thr": hard_f1,
        "pair_f1_at_val_thr": locked_f1,
        "pair_val_threshold": locked_threshold,
        "pair_spearman": rho,
        "embedding_max_norm_err": max_norm_err,
    }


def compute_grouping_accuracy(true_ids: list[str], pred_ids: list[int]) -> float:
    true_groups: dict[str, set[int]] = defaultdict(set)
    pred_groups: dict[int, set[int]] = defaultdict(set)
    for idx, (t, p) in enumerate(zip(true_ids, pred_ids)):
        true_groups[t].add(idx)
        pred_groups[p].add(idx)
    pred_sets = {frozenset(g) for g in pred_groups.values()}
    correct = sum(len(idxs) for idxs in true_groups.values() if frozenset(idxs) in pred_sets)
    return correct / max(len(true_ids), 1)


def eval_loghub_2k_dir(loghub_dir: str | Path) -> dict[str, Any]:
    """Optional research-only diagnostic sweep across Loghub-2k *_structured.csv files."""
    files = sorted(Path(loghub_dir).glob("*_structured.csv"))
    per_system: dict[str, dict[str, float]] = {}
    for csv_path in files:
        true_ids, pred_ids = [], []
        extractor = DrainTemplateExtractor(sim_th=0.5, depth=4)
        with csv_path.open(encoding="utf-8", errors="replace") as f:
            for row in csv.DictReader(f):
                masked_body = extractor.preprocessor.mask_message(row["Content"])
                res = extractor.miner.add_log_message(masked_body)
                true_ids.append(row["EventId"])
                pred_ids.append(res["cluster_id"])
        per_system[csv_path.name] = {
            "ga": round(compute_grouping_accuracy(true_ids, pred_ids), 4),
            "ari": round(float(adjusted_rand_score(true_ids, pred_ids)), 4),
        }
    gas = [v["ga"] for v in per_system.values()]
    aris = [v["ari"] for v in per_system.values()]
    return {
        "systems": len(per_system),
        "macro_ga": round(float(np.mean(gas)), 4) if gas else 0.0,
        "macro_ari": round(float(np.mean(aris)), 4) if aris else 0.0,
        "per_system": per_system,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--onnx", required=True)
    p.add_argument("--tokenizer-dir", default=None)
    p.add_argument("--val-pairs", required=True, help="Calibrate cosine threshold on Val (never Test).")
    p.add_argument("--test-templates", required=True)
    p.add_argument("--test-pairs", required=True)
    p.add_argument("--write-manifest", action="store_true", help="Write Val-calibrated threshold to manifest.json.")
    p.add_argument("--loghub-dir", default=None, help="Optional research-only diagnostic directory (not gated).")
    p.add_argument("--out", default="eval_report.json")
    args = p.parse_args()

    ev = OnnxLogEvaluator(args.onnx, args.tokenizer_dir, intra_op_threads=1)
    thr = calibrate_pair_threshold(ev, args.val_pairs)
    if args.write_manifest:
        mpath = Path(args.onnx).parent / "manifest.json"
        if mpath.exists():
            manifest = json.loads(mpath.read_text(encoding="utf-8"))
            manifest["pair_optimal_threshold"] = round(thr, 4)
            mpath.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    cat_meta = eval_categorization(ev, args.test_templates, drop_all_metadata=False)
    cat_text_only = eval_categorization(ev, args.test_templates, drop_all_metadata=True)
    pairs = eval_incident_pairs(ev, args.test_pairs, locked_threshold=thr)

    report: dict[str, Any] = {
        "with_metadata": cat_meta,
        "text_only": cat_text_only,
        "pairs": pairs,
    }
    if args.loghub_dir and Path(args.loghub_dir).exists():
        report["research_only_loghub_2k"] = eval_loghub_2k_dir(args.loghub_dir)

    gates = [
        ("Domain Macro F1 (meta)", cat_meta["domain_macro_f1"], 0.88),
        ("Severity Macro F1 (meta)", cat_meta["severity_macro_f1"], 0.85),
        ("Noise Detection F1 (meta)", cat_meta["noise_f1"], 0.94),
        ("Cross-Service ROC-AUC (all)", pairs["pair_roc_auc"], 0.90),
        ("Cross-Service ROC-AUC (0.75 vs 0.15)", pairs["pair_hard_roc_auc"], 0.85),
    ]

    all_ok = True
    print("\n=== Commercial-Safe Release Gate Summary ===")
    for name, val, target in gates:
        ok = val >= target
        all_ok = all_ok and ok
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:<38} {val:.4f}  (gate >= {target:.2f})")

    print(
        f"  [INFO] Text-only Domain/Sev/Noise F1      "
        f"{cat_text_only['domain_macro_f1']:.4f} / {cat_text_only['severity_macro_f1']:.4f} / {cat_text_only['noise_f1']:.4f}"
    )
    print(
        f"  [INFO] Domain ECE / Brier / Acc@0.80      "
        f"{cat_meta['domain_ece']:.4f} / {cat_meta['domain_brier']:.4f} / "
        f"{cat_meta['domain_acc_80']:.4f} (cov {cat_meta['domain_cov_80']:.1%})"
    )
    print(
        f"  [INFO] Pair Spearman / F1@val_thr({thr:.3f})  "
        f"{pairs['pair_spearman']:.4f} / {pairs['pair_f1_at_val_thr']:.4f} "
        f"(hard F1 {pairs['pair_hard_f1_at_val_thr']:.4f})"
    )
    if "research_only_loghub_2k" in report:
        lh = report["research_only_loghub_2k"]
        print(f"  [DIAGNOSTIC / RESEARCH-ONLY] Loghub-2k    {lh['systems']} systems | GA={lh['macro_ga']:.4f} | ARI={lh['macro_ari']:.4f}")

    Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
