"""Batched ONNX evaluation harness for dual-head (dedup/issue) + 22-kind (22->7 nature rollup) models."""

from __future__ import annotations

import argparse
import hashlib
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from scipy.stats import spearmanr
from sklearn.metrics import adjusted_rand_score, f1_score, roc_auc_score
from transformers import AutoTokenizer

from log_preprocessor import DrainTemplateExtractor, LogPreprocessor
from paths import ROOT, safe_path
from train_multitask import (
    KIND_LABELS,
    KIND_TO_NATURE,
    NATURE_LABELS,
    _text_of,
    build_kind_to_nature_matrix,
)

OUTPUT_NAMES = ["dedup_emb", "issue_emb", "kind_logits"]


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


class OnnxAlertFoldEvaluator:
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

        self.nature_labels = NATURE_LABELS
        self.kind_labels = KIND_LABELS
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            pp = meta.get("preprocess", {})
            self.preprocessor = LogPreprocessor(
                max_length=int(pp.get("max_length", 256)),
                head_tokens=int(pp.get("head_tokens", 180)),
                tail_tokens=int(pp.get("tail_tokens", 74)),
            )
            self.nature_labels = list(meta.get("nature_labels", NATURE_LABELS))
            self.kind_labels = list(meta.get("kind_labels", KIND_LABELS))
        else:
            self.preprocessor = LogPreprocessor(max_length=256, head_tokens=180, tail_tokens=74)

        self.m_22_to_7 = build_kind_to_nature_matrix(self.kind_labels)
        self.tokenizer = AutoTokenizer.from_pretrained(str(tok_dir))
        self.pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = intra_op_threads
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.enable_mem_pattern = False
        opts.log_severity_level = 3
        self.session = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])

    def predict_batch(self, texts: list[str], batch_size: int = 64) -> dict[str, np.ndarray]:
        all_d, all_i, all_k = [], [], []
        for idx in range(0, len(texts), batch_size):
            chunk = texts[idx : idx + batch_size]
            encoded = [
                self.preprocessor.smart_tokenize(self.preprocessor.mask_message(t), self.tokenizer)
                for t in chunk
            ]
            max_len = max(len(x["input_ids"]) for x in encoded)
            input_ids = np.full((len(chunk), max_len), self.pad_id, dtype=np.int64)
            attn_mask = np.zeros((len(chunk), max_len), dtype=np.int64)
            for row_idx, x in enumerate(encoded):
                n = len(x["input_ids"])
                input_ids[row_idx, :n] = x["input_ids"]
                attn_mask[row_idx, :n] = x["attention_mask"]

            d, i, kl = self.session.run(
                OUTPUT_NAMES, {"input_ids": input_ids, "attention_mask": attn_mask}
            )
            all_d.append(d)
            all_i.append(i)
            all_k.append(kl)

        return {
            "dedup_emb": np.concatenate(all_d, axis=0),
            "issue_emb": np.concatenate(all_i, axis=0),
            "kind_logits": np.concatenate(all_k, axis=0),
        }


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Fit post-hoc scalar temperature T > 0 on val kind_logits to minimize NLL (preserves argmax)."""
    from scipy.optimize import minimize_scalar

    valid = labels >= 0
    if not np.any(valid):
        return 1.0
    z = logits[valid].astype(np.float64)
    y = labels[valid]

    def _nll(log_t: float) -> float:
        t = math.exp(log_t)
        zt = z / t
        zt -= zt.max(axis=-1, keepdims=True)
        log_probs = zt - np.log(np.exp(zt).sum(axis=-1, keepdims=True))
        return float(-log_probs[np.arange(len(y)), y].mean())

    res = minimize_scalar(_nll, bounds=(math.log(0.25), math.log(4.0)), method="bounded")
    return float(math.exp(res.x)) if res.success else 1.0


def is_checked(row: dict[str, Any]) -> bool:
    """Whether the label isn't only from the keyword rules (rough.py): a model that learned from those repeats them."""
    return row.get("label_source") != "matched"


def eval_heldout(evaluator: OnnxAlertFoldEvaluator, path: str | Path, *, temperature: float = 1.0) -> dict[str, Any]:
    """Alerts that other people labeled (data/heldout.jsonl). Each can have more than one right nature."""
    rows = [json.loads(line) for line in Path(path).open(encoding="utf-8") if line.strip()]
    logits = evaluator.predict_batch([f"{r['title']}\n{r['summary']}".strip() for r in rows])["kind_logits"]
    probs = softmax(logits.astype(np.float64) / max(temperature, 1e-4)) @ evaluator.m_22_to_7
    said = [evaluator.nature_labels[i] for i in probs.argmax(axis=-1)]
    right: dict[str, list[bool]] = defaultdict(list)
    for row, nature in zip(rows, said):
        right[row["natures"][0]].append(nature in row["natures"])
    return {
        "rows": len(rows),
        "nature_acc": float(np.mean([ok for oks in right.values() for ok in oks])),
        "nature_acc_by_nature": {n: float(np.mean(oks)) for n, oks in sorted(right.items())},
    }


def eval_categorization(
    evaluator: OnnxAlertFoldEvaluator,
    templates_jsonl: str | Path,
    *,
    temperature: float = 1.0,
    checked_only: bool = False,
    kind_logits: np.ndarray | None = None,
) -> dict[str, Any]:
    """`kind_logits` has the answers for every row of the file, if the model already gave them."""
    rows = [json.loads(line) for line in Path(templates_jsonl).open(encoding="utf-8") if line.strip()]
    if kind_logits is None:
        kind_logits = evaluator.predict_batch([r["raw_message"] for r in rows])["kind_logits"]
    if checked_only:
        kind_logits = kind_logits[[is_checked(r) for r in rows]]
        rows = [r for r in rows if is_checked(r)]
    if not rows:
        return {"rows": 0, "nature_strict_macro_f1": 0.0, "kind_macro_f1": 0.0}
    nat_map = {k: i for i, k in enumerate(evaluator.nature_labels)}
    kind_map = {k: i for i, k in enumerate(evaluator.kind_labels)}

    y_nat = np.array([nat_map[r.get("nature") or KIND_TO_NATURE[r["kind"]]] for r in rows])
    y_also = np.array([nat_map[r["also"]] if (r.get("also") and r["also"] in nat_map) else -1 for r in rows])

    kind_probs = softmax(kind_logits.astype(np.float64) / max(temperature, 1e-4))
    nat_probs = kind_probs @ evaluator.m_22_to_7
    nat_pred = nat_probs.argmax(axis=-1)
    lenient_truth = np.where(nat_pred == y_also, y_also, y_nat)

    kind_t, kind_p = [], []
    for r, pk in zip(rows, kind_probs.argmax(axis=-1)):
        if r.get("kind") in kind_map:
            kind_t.append(kind_map[r["kind"]])
            kind_p.append(int(pk))

    ece, brier = compute_ece_brier(nat_probs, y_nat)
    conf = nat_probs.max(axis=-1)
    sel80 = conf >= 0.80
    ok_lenient = (nat_pred == y_nat) | (nat_pred == y_also)

    # Firehose noise score derives cleanly from p(none) = p(success) + p(other).
    none_idx = nat_map["none"]
    other_idx = kind_map["other"]
    return {
        "rows": len(rows),
        "nature_strict_macro_f1": float(f1_score(y_nat, nat_pred, average="macro", zero_division=0)),
        "nature_lenient_macro_f1": float(f1_score(lenient_truth, nat_pred, average="macro", zero_division=0)),
        "kind_macro_f1": float(f1_score(kind_t, kind_p, average="macro", zero_division=0)) if kind_t else 0.0,
        "nature_ece": ece,
        "nature_brier": brier,
        "nature_cov_80": float(sel80.mean()),
        "nature_lenient_acc_80": float(ok_lenient[sel80].mean()) if sel80.any() else 0.0,
        "mean_p_none": float(nat_probs[:, none_idx].mean()),
        "mean_p_other": float(kind_probs[:, other_idx].mean()),
    }


def _pair_cosines(evaluator: OnnxAlertFoldEvaluator, rows: list[dict[str, Any]], key: str) -> tuple[np.ndarray, np.ndarray, float]:
    ea = evaluator.predict_batch([_text_of(r["a"]) for r in rows])[key]
    eb = evaluator.predict_batch([_text_of(r["b"]) for r in rows])[key]
    na, nb = np.linalg.norm(ea, axis=-1), np.linalg.norm(eb, axis=-1)
    norm_err = float(max(np.max(np.abs(na - 1.0)), np.max(np.abs(nb - 1.0))))
    cos = np.sum(ea * eb, axis=-1) / (na * nb + 1e-12)
    scores = np.array([float(r["score"]) for r in rows])
    return cos, scores, norm_err


# A wrong merge hides an alert, a missed one only shows it twice. So the thresholds are chosen for
# precision, not for the best F1: with mostly positive pairs, that one accepts nearly everything.
MIN_PRECISION = {"dedup_emb": 0.95, "issue_emb": 0.80}


def threshold_for_precision(y: np.ndarray, cos: np.ndarray, min_precision: float) -> float:
    """The lowest threshold with this precision, as if there were as many negatives as positives.

    If none has it, the threshold is just above the most similar negative pair.
    """
    pos, neg = np.sort(cos[y == 1]), np.sort(cos[y == 0])
    if not len(pos) or not len(neg):
        raise ValueError("the thresholds need validation pairs of both classes")
    thr = np.unique(pos)
    tpr = 1.0 - np.searchsorted(pos, thr, side="left") / len(pos)
    fpr = 1.0 - np.searchsorted(neg, thr, side="left") / len(neg)
    good = thr[tpr / (tpr + fpr) >= min_precision]
    return float(good[0]) if len(good) else float(neg[-1]) + 1e-4


def calibrate_threshold(evaluator: OnnxAlertFoldEvaluator, val_pairs_jsonl: str | Path, key: str) -> float:
    rows = [json.loads(line) for line in Path(val_pairs_jsonl).open(encoding="utf-8") if line.strip()]
    cos, scores, _ = _pair_cosines(evaluator, rows, key)
    y = (scores >= 0.5).astype(int)
    return threshold_for_precision(y, cos, MIN_PRECISION[key])


def eval_pairs(
    evaluator: OnnxAlertFoldEvaluator,
    pairs_jsonl: str | Path,
    key: str,
    locked_threshold: float,
) -> dict[str, float]:
    rows = [json.loads(line) for line in Path(pairs_jsonl).open(encoding="utf-8") if line.strip()]
    cos, scores, norm_err = _pair_cosines(evaluator, rows, key)
    y_all = (scores >= 0.5).astype(int)
    overall_auc = float(roc_auc_score(y_all, cos)) if len(np.unique(y_all)) == 2 else 0.0
    locked_f1 = float(f1_score(y_all, (cos >= locked_threshold).astype(int), zero_division=0))

    hard_mask = np.isclose(scores, 0.75) | np.isclose(scores, 0.15)
    if hard_mask.any() and len(np.unique(scores[hard_mask] >= 0.5)) == 2:
        y_hard = (scores[hard_mask] >= 0.5).astype(int)
        hard_auc = float(roc_auc_score(y_hard, cos[hard_mask]))
        hard_f1 = float(f1_score(y_hard, (cos[hard_mask] >= locked_threshold).astype(int), zero_division=0))
    else:
        hard_auc, hard_f1 = 0.0, 0.0

    rho = float(spearmanr(scores, cos).statistic) if len(scores) > 1 else 0.0
    return {
        "roc_auc": overall_auc,
        "hard_roc_auc": hard_auc,
        "f1_at_val_thr": locked_f1,
        "hard_f1_at_val_thr": hard_f1,
        "val_threshold": locked_threshold,
        "spearman": rho,
        "max_norm_err": norm_err,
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
    p.add_argument("--val-templates", default=None, help="Optional val_templates.jsonl for post-hoc temperature scaling T.")
    p.add_argument("--val-dedup-pairs", required=True)
    p.add_argument("--val-issue-pairs", required=True)
    p.add_argument("--test-templates", required=True)
    p.add_argument("--test-dedup-pairs", required=True)
    p.add_argument("--test-issue-pairs", required=True)
    p.add_argument("--write-manifest", action="store_true")
    p.add_argument("--heldout", default=str(Path(ROOT) / "data/heldout.jsonl"), help="Alerts that other people labeled (not gated).")
    p.add_argument("--loghub-dir", default=None, help="Optional research-only diagnostic directory (not gated).")
    p.add_argument("--out", default="eval_report.json")
    args = p.parse_args()

    args.onnx = safe_path(args.onnx)
    args.tokenizer_dir = safe_path(args.tokenizer_dir) if args.tokenizer_dir else None
    args.val_templates = safe_path(args.val_templates) if args.val_templates else None
    args.val_dedup_pairs = safe_path(args.val_dedup_pairs)
    args.val_issue_pairs = safe_path(args.val_issue_pairs)
    args.test_templates = safe_path(args.test_templates)
    args.test_dedup_pairs = safe_path(args.test_dedup_pairs)
    args.test_issue_pairs = safe_path(args.test_issue_pairs)
    args.heldout = safe_path(args.heldout)
    args.loghub_dir = safe_path(args.loghub_dir) if args.loghub_dir else None
    args.out = safe_path(args.out)

    ev = OnnxAlertFoldEvaluator(args.onnx, args.tokenizer_dir, intra_op_threads=1)
    dedup_thr = calibrate_threshold(ev, args.val_dedup_pairs, "dedup_emb")
    issue_thr = calibrate_threshold(ev, args.val_issue_pairs, "issue_emb")

    mpath = args.onnx.parent / "manifest.json"
    manifest = json.loads(mpath.read_text(encoding="utf-8")) if mpath.exists() else None
    # Without new validation data, evaluate with the temperature that the service applies.
    kind_temp = float((manifest or {}).get("kind_temperature") or 1.0)
    recalibrate = bool(args.val_templates and args.val_templates.exists())
    if recalibrate:
        val_rows = [json.loads(ln) for ln in args.val_templates.open(encoding="utf-8") if ln.strip()]
        val_logits = ev.predict_batch([r["raw_message"] for r in val_rows])["kind_logits"]
        kind_to_id = {k: i for i, k in enumerate(ev.kind_labels)}
        val_y = np.array([kind_to_id.get(r.get("kind", ""), -1) for r in val_rows], dtype=np.int64)
        kind_temp = fit_temperature(val_logits, val_y)

    if args.write_manifest and manifest is not None:
        manifest["dedup_threshold"] = round(dedup_thr, 4)
        manifest["issue_threshold"] = round(issue_thr, 4)
        if recalibrate:
            manifest["kind_temperature"] = round(kind_temp, 4)
        mpath.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    test_rows = [json.loads(ln) for ln in args.test_templates.open(encoding="utf-8") if ln.strip()]
    test_logits = ev.predict_batch([r["raw_message"] for r in test_rows])["kind_logits"]
    cat = eval_categorization(ev, args.test_templates, temperature=kind_temp, kind_logits=test_logits)
    if not math.isclose(kind_temp, 1.0) or recalibrate:
        unscaled = eval_categorization(ev, args.test_templates, temperature=1.0, kind_logits=test_logits)
        cat["kind_temperature"] = round(kind_temp, 4)
        cat["nature_ece_unscaled"] = unscaled["nature_ece"]
        cat["nature_brier_unscaled"] = unscaled["nature_brier"]
    dedup = eval_pairs(ev, args.test_dedup_pairs, "dedup_emb", dedup_thr)
    issue = eval_pairs(ev, args.test_issue_pairs, "issue_emb", issue_thr)

    sure = eval_categorization(ev, args.test_templates, temperature=kind_temp, checked_only=True, kind_logits=test_logits)
    report: dict[str, Any] = {"classification": cat, "classification_checked": sure, "dedup": dedup, "issue": issue}
    if args.heldout.exists():
        report["heldout"] = eval_heldout(ev, args.heldout, temperature=kind_temp)
    if args.loghub_dir and args.loghub_dir.exists():
        report["research_only_loghub_2k"] = eval_loghub_2k_dir(args.loghub_dir)

    gates = [
        ("Nature Strict Macro F1", sure["nature_strict_macro_f1"], 0.85),
        ("Kind Macro F1", sure["kind_macro_f1"], 0.78),
        ("Dedup ROC-AUC", dedup["roc_auc"], 0.95),
        ("Issue ROC-AUC (all)", issue["roc_auc"], 0.90),
        ("Issue ROC-AUC (0.75 vs 0.15)", issue["hard_roc_auc"], 0.85),
    ]
    all_ok = True
    print("\n=== AlertFold ONNX Evaluation Summary ===")
    for name, val, target in gates:
        ok = val >= target
        all_ok = all_ok and ok
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:<32} {val:.4f}  (gate >= {target:.2f})")

    print(
        f"  [INFO] Nature and kind are gated on {sure['rows']:,} test rows; with keyword labels ({cat['rows']:,}): "
        f"{cat['nature_strict_macro_f1']:.4f} / {cat['kind_macro_f1']:.4f}"
    )
    if held := report.get("heldout"):
        print(f"  [INFO] Nature accuracy, {held['rows']:,} alerts labeled by other people: {held['nature_acc']:.4f}")
    print(
        f"  [INFO] Nature Lenient F1 / Acc@0.80  {cat['nature_lenient_macro_f1']:.4f} / "
        f"{cat['nature_lenient_acc_80']:.4f} (cov {cat['nature_cov_80']:.1%})"
    )
    print(f"  [INFO] Dedup F1@val_thr({dedup_thr:.3f})       {dedup['f1_at_val_thr']:.4f}")
    print(
        f"  [INFO] Issue F1@val_thr({issue_thr:.3f})       {issue['f1_at_val_thr']:.4f} "
        f"(hard F1 {issue['hard_f1_at_val_thr']:.4f}, spearman {issue['spearman']:.4f})"
    )
    if "research_only_loghub_2k" in report:
        lh = report["research_only_loghub_2k"]
        print(f"  [DIAGNOSTIC / RESEARCH-ONLY] Loghub-2k  {lh['systems']} systems | GA={lh['macro_ga']:.4f} | ARI={lh['macro_ari']:.4f}")

    # scripts/image.sh publishes only a model that passed.
    report["passed"] = all_ok
    report["failed_gates"] = [name for name, val, target in gates if not val >= target]
    report["model_sha256"] = hashlib.sha256(args.onnx.read_bytes()).hexdigest()
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
