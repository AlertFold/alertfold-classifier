#!/usr/bin/env python3
"""Head-to-head benchmark: alertfold-classifier:0.0.1 (mdbr-leaf-mt) vs ettin17m_v2_prepanel_anchored."""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from sklearn.metrics import f1_score, precision_recall_fscore_support
from tokenizers import Tokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "training"))

from eval_onnx_harness import OnnxAlertFoldEvaluator, compute_ece_brier, softmax  # noqa: E402
from log_preprocessor import LogPreprocessor, template_hash  # noqa: E402
from paths import safe_path  # noqa: E402

NATURES_6 = ["outage", "degradation", "security", "vulnerability", "update", "task"]
NATURES_7 = ["outage", "degradation", "security", "vulnerability", "update", "task", "none"]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def format_alert_text(row: dict[str, Any]) -> str:
    if row.get("title") or row.get("summary"):
        title = str(row.get("title") or "").strip()
        summary = str(row.get("summary") or "").strip()
        return f"{title}\n{summary}" if (title and summary) else (title or summary)
    return str(row.get("raw_message") or row.get("masked_template") or "")


def predict_v0_onnx(
    model_dir: Path,
    texts: list[str],
    *,
    max_length: int = 128,
    batch_size: int = 64,
    intra_threads: int = 1,
) -> tuple[np.ndarray, float]:
    tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    tok.enable_truncation(max_length=max_length)
    tok.no_padding()
    pad_id = tok.token_to_id("[PAD]") or 0

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = intra_threads
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.enable_mem_pattern = False
    opts.log_severity_level = 3
    sess = ort.InferenceSession(str(model_dir / "model.onnx"), opts, providers=["CPUExecutionProvider"])

    all_probs: list[np.ndarray] = []
    t0 = time.perf_counter()
    for start in range(0, len(texts), batch_size):
        chunk = texts[start : start + batch_size]
        encs = tok.encode_batch(chunk)
        max_len = max(len(e.ids) for e in encs)
        ids = np.full((len(chunk), max_len), pad_id, dtype=np.int64)
        mask = np.zeros((len(chunk), max_len), dtype=np.int64)
        for i, e in enumerate(encs):
            n = len(e.ids)
            ids[i, :n] = e.ids
            mask[i, :n] = 1
        logits = sess.run(["logits"], {"input_ids": ids, "attention_mask": mask})[0]
        all_probs.append(softmax(logits.astype(np.float64)))
    elapsed_s = time.perf_counter() - t0
    return np.concatenate(all_probs, axis=0), elapsed_s


def verify_v0_http(
    port: int,
    rows: list[dict[str, Any]],
    onnx_probs: np.ndarray,
) -> dict[str, Any]:
    url = f"http://127.0.0.1:{int(port)}/v1/classify"
    latencies_ms: list[float] = []
    mismatches = 0
    max_prob_diff = 0.0
    # Warmup 10 requests
    for r in rows[:10]:
        payload = json.dumps({"title": str(r.get("title") or ""), "summary": str(r.get("summary") or "")}).encode()
        req = urllib.request.Request(url, data=payload, headers={"content-type": "application/json"})
        urllib.request.urlopen(req, timeout=10).read()

    for idx, r in enumerate(rows):
        payload = json.dumps({"title": str(r.get("title") or ""), "summary": str(r.get("summary") or "")}).encode()
        req = urllib.request.Request(url, data=payload, headers={"content-type": "application/json"})
        t0 = time.perf_counter()
        resp = json.loads(urllib.request.urlopen(req, timeout=10).read())
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        p_idx = int(onnx_probs[idx].argmax())
        if resp["nature"] != NATURES_6[p_idx]:
            mismatches += 1
        max_prob_diff = max(max_prob_diff, abs(float(resp["probability"]) - float(onnx_probs[idx, p_idx])))

    arr = np.array(latencies_ms)
    return {
        "rows_checked": len(rows),
        "label_mismatches": mismatches,
        "max_prob_diff": round(max_prob_diff, 6),
        "http_p50_ms": round(float(np.percentile(arr, 50)), 2),
        "http_p95_ms": round(float(np.percentile(arr, 95)), 2),
        "http_p99_ms": round(float(np.percentile(arr, 99)), 2),
    }


def predict_v2_onnx(
    bundle_dir: Path,
    texts: list[str],
    *,
    model_name: str = "model-gather-i8.onnx",
    batch_size: int = 64,
    intra_threads: int = 1,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    temp = float(manifest.get("kind_temperature") or 1.0)
    ev = OnnxAlertFoldEvaluator(
        bundle_dir / model_name,
        tokenizer_dir=bundle_dir,
        intra_op_threads=intra_threads,
    )
    assert ev.nature_labels == NATURES_7, f"Unexpected nature order: {ev.nature_labels}"
    t0 = time.perf_counter()
    out = ev.predict_batch(texts, batch_size=batch_size)
    elapsed_s = time.perf_counter() - t0
    kind_probs = softmax(out["kind_logits"].astype(np.float64) / temp)
    nat_probs_7 = kind_probs @ ev.m_22_to_7.astype(np.float64)
    # Renormalize to 6 natures (exclude `none`)
    p6 = nat_probs_7[:, :6]
    row_sums = np.clip(p6.sum(axis=1, keepdims=True), 1e-12, None)
    nat_probs_6 = p6 / row_sums
    return nat_probs_7, nat_probs_6, temp, elapsed_s


def compute_metrics(
    probs: np.ndarray,
    rows: list[dict[str, Any]],
    labels: list[str],
    *,
    include_sources: bool = False,
) -> dict[str, Any]:
    label_to_id = {name: i for i, name in enumerate(labels)}
    y_true = np.array([label_to_id[str(r["nature"])] for r in rows], dtype=np.int64)
    also_ids = np.array(
        [
            label_to_id[str(r["also"])]
            if (r.get("also") and str(r["also"]) in label_to_id)
            else -1
            for r in rows
        ],
        dtype=np.int64,
    )
    pred = probs.argmax(axis=1)
    conf = probs.max(axis=1)

    strict_ok = pred == y_true
    lenient_ok = strict_ok | ((also_ids >= 0) & (pred == also_ids))
    # For lenient macro F1, credit secondary nature predictions as matching ground truth.
    y_lenient = np.where((also_ids >= 0) & (pred == also_ids), pred, y_true)

    present_ids = list(range(len(labels)))
    strict_f1 = float(f1_score(y_true, pred, labels=present_ids, average="macro", zero_division=0))
    lenient_f1 = float(f1_score(y_lenient, pred, labels=present_ids, average="macro", zero_division=0))

    ece, brier = compute_ece_brier(probs, y_true)
    mask_80 = conf >= 0.80
    cov_80 = float(mask_80.mean())
    acc_80_strict = float(strict_ok[mask_80].mean()) if mask_80.any() else 0.0
    acc_80_lenient = float(lenient_ok[mask_80].mean()) if mask_80.any() else 0.0

    p_cls, r_cls, f_cls, sup_cls = precision_recall_fscore_support(
        y_true, pred, labels=present_ids, zero_division=0
    )
    per_nature = {
        name: {
            "support": int(sup_cls[i]),
            "precision": round(float(p_cls[i]), 4),
            "recall": round(float(r_cls[i]), 4),
            "f1": round(float(f_cls[i]), 4),
        }
        for i, name in enumerate(labels)
    }

    res: dict[str, Any] = {
        "n": len(rows),
        "acc_strict": round(float(strict_ok.mean()), 4),
        "acc_lenient": round(float(lenient_ok.mean()), 4),
        "macro_f1_strict": round(strict_f1, 4),
        "macro_f1_lenient": round(lenient_f1, 4),
        "cov_80": round(cov_80, 4),
        "acc_80_strict": round(acc_80_strict, 4),
        "acc_80_lenient": round(acc_80_lenient, 4),
        "ece": round(float(ece), 4),
        "brier": round(float(brier), 4),
        "per_nature": per_nature,
    }
    if include_sources:
        by_src: dict[str, dict[str, Any]] = {}
        sources = sorted({str(r.get("source") or r.get("source_system") or "unknown") for r in rows})
        for src in sources:
            idxs = [i for i, r in enumerate(rows) if str(r.get("source") or r.get("source_system") or "unknown") == src]
            by_src[src] = {
                "n": len(idxs),
                "acc_strict": round(float(strict_ok[idxs].mean()), 4),
                "acc_lenient": round(float(lenient_ok[idxs].mean()), 4),
            }
        res["per_source"] = by_src
    return res


def check_overlap(
    rows_292: list[dict[str, Any]],
    train_templates_path: Path,
) -> dict[str, Any]:
    pp = LogPreprocessor()
    train_rows = load_jsonl(train_templates_path)
    train_hashes = {str(r["template_hash"]) for r in train_rows}
    train_raw_norm = {str(r.get("raw_message") or "").strip().lower() for r in train_rows}

    hash_hits = 0
    raw_hits = 0
    hit_sources: Counter[str] = Counter()
    for r in rows_292:
        txt = format_alert_text(r)
        th = template_hash(pp.mask_message(txt))
        if th in train_hashes or txt.strip().lower() in train_raw_norm:
            if th in train_hashes:
                hash_hits += 1
            if txt.strip().lower() in train_raw_norm:
                raw_hits += 1
            hit_sources[str(r.get("source") or "unknown")] += 1
    return {
        "train_templates_n": len(train_rows),
        "hash_overlap_with_v1_train": hash_hits,
        "exact_text_overlap_with_v1_train": raw_hits,
        "overlap_by_source": dict(hit_sources),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--v0-dir",
        type=Path,
        default=Path.home() / ".cache/alertfold-classifier/af_001_model",
    )
    p.add_argument("--v0-port", type=int, default=8090, help="where 0.0.1 answers on this computer, 0 to skip")
    p.add_argument("--v2-dir", type=Path, default=REPO_ROOT / "onnx_artifacts/ettin17m_v2_prepanel_anchored")
    p.add_argument("--set-292", type=Path, default=REPO_ROOT / "dist/dataset/test.jsonl")
    p.add_argument("--v0-train", type=Path, default=REPO_ROOT / "dist/dataset/train.jsonl")
    p.add_argument("--set-test-tpl", type=Path, default=REPO_ROOT / "data/splits/v1/test_templates.jsonl")
    p.add_argument("--train-tpl", type=Path, default=REPO_ROOT / "data/splits/v1/train_templates.jsonl")
    p.add_argument("--out-json", type=Path, default=REPO_ROOT / "bench/v0_vs_v2_prepanel_anchored.json")
    p.add_argument("--out-md", type=Path, default=REPO_ROOT / "bench/v0_vs_v2_prepanel_anchored.md")
    args = p.parse_args()
    args.v0_dir = safe_path(args.v0_dir)
    args.v2_dir = safe_path(args.v2_dir)
    args.set_292 = safe_path(args.set_292)
    args.v0_train = safe_path(args.v0_train)
    args.set_test_tpl = safe_path(args.set_test_tpl)
    args.train_tpl = safe_path(args.train_tpl)
    args.out_json = safe_path(args.out_json)
    args.out_md = safe_path(args.out_md)

    rows_292 = load_jsonl(args.set_292)
    texts_292 = [format_alert_text(r) for r in rows_292]

    rows_5104 = load_jsonl(args.set_test_tpl)
    texts_5104 = [format_alert_text(r) for r in rows_5104]
    idx_6 = [i for i, r in enumerate(rows_5104) if r["nature"] != "none"]
    rows_4810 = [rows_5104[i] for i in idx_6]

    print(f"Loaded 292-alert set (n={len(rows_292)}) and test_templates (n={len(rows_5104)}, non-none={len(rows_4810)})")

    # 1. Run v0.0.1 (mdbr-leaf-mt)
    v0_p292, v0_t292 = predict_v0_onnx(args.v0_dir, texts_292, max_length=128, intra_threads=1)
    v0_p5104, v0_t5104 = predict_v0_onnx(args.v0_dir, texts_5104, max_length=128, intra_threads=1)
    v0_http = verify_v0_http(args.v0_port, rows_292, v0_p292) if args.v0_port else None
    print(f"v0.0.1 HTTP parity: {v0_http}")

    # 2. Run ettin17m_v2_prepanel_anchored (T = manifest.kind_temperature)
    v2_p292_7, v2_p292_6, v2_temp, v2_t292 = predict_v2_onnx(args.v2_dir, texts_292, intra_threads=1)
    v2_p5104_7, v2_p5104_6, _, v2_t5104 = predict_v2_onnx(args.v2_dir, texts_5104, intra_threads=1)
    v2_none_on_292 = int((v2_p292_7.argmax(axis=1) == 6).sum())

    # 3. Check 292-alert overlap with v1 train_templates.jsonl
    overlap = check_overlap(rows_292, args.train_tpl)
    print(f"292-alert overlap with v1 train_templates: {overlap}")

    # 4. Also check test_templates overlap with 0.0.1's train.jsonl (if present)
    v0_train_path = args.v0_train
    v0_overlap_5104 = None
    if v0_train_path.exists():
        v0_tr = load_jsonl(v0_train_path)
        v0_tr_txts = {format_alert_text(r).strip().lower() for r in v0_tr}
        pp = LogPreprocessor()
        v0_tr_h = {template_hash(pp.mask_message(format_alert_text(r))) for r in v0_tr}
        exact_h = sum(1 for r in rows_5104 if str(r.get("raw_message") or "").strip().lower() in v0_tr_txts)
        tpl_h = sum(1 for r in rows_5104 if str(r.get("template_hash") or "") in v0_tr_h)
        v0_overlap_5104 = {"v0_train_n": len(v0_tr), "exact_text_overlap": exact_h, "template_hash_overlap": tpl_h}
        print(f"test_templates overlap with v0 train.jsonl: {v0_overlap_5104}")

    # 5. Compute metrics
    results: dict[str, Any] = {
        "models": {
            "v0_0_1": {
                "base": "MongoDB/mdbr-leaf-mt",
                "max_length": 128,
                "model_onnx_mb": round((args.v0_dir / "model.onnx").stat().st_size / (1024 * 1024), 2),
                "tokenizer_mb": round((args.v0_dir / "tokenizer.json").stat().st_size / (1024 * 1024), 2),
                "http_verify": v0_http,
                "ort_1t_5104_s": round(v0_t5104, 2),
            },
            "v2_prepanel_anchored": {
                "base": "jhu-clsp/ettin-encoder-17m",
                "artifact": "model-gather-i8.onnx",
                "max_length": 256,
                "kind_temperature": v2_temp,
                "model_onnx_mb": round((args.v2_dir / "model-gather-i8.onnx").stat().st_size / (1024 * 1024), 2),
                "tokenizer_mb": round((args.v2_dir / "tokenizer.json").stat().st_size / (1024 * 1024), 2),
                "ort_1t_5104_s": round(v2_t5104, 2),
            },
        },
        "overlap": {
            "set_292_vs_v1_train": overlap,
            "set_5104_vs_v0_train": v0_overlap_5104,
        },
        "set_292": {
            "v0_6_nature": compute_metrics(v0_p292, rows_292, NATURES_6, include_sources=True),
            "v2_6_nature_renorm": compute_metrics(v2_p292_6, rows_292, NATURES_6, include_sources=True),
            "v2_7_nature_raw": compute_metrics(v2_p292_7, rows_292, NATURES_7, include_sources=True),
            "v2_predicted_none_count": v2_none_on_292,
        },
        "set_test_templates": {
            "v0_6_nature_non_none_4810": compute_metrics(v0_p5104[idx_6], rows_4810, NATURES_6, include_sources=False),
            "v2_6_nature_non_none_4810": compute_metrics(v2_p5104_6[idx_6], rows_4810, NATURES_6, include_sources=False),
            "v2_7_nature_full_5104": compute_metrics(v2_p5104_7, rows_5104, NATURES_7, include_sources=False),
        },
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Build markdown report
    def row_line(label: str, m: dict[str, Any]) -> str:
        return (
            f"| {label} | {m['acc_strict']:.4f} | {m['acc_lenient']:.4f} | "
            f"{m['macro_f1_strict']:.4f} | {m['macro_f1_lenient']:.4f} | "
            f"{m['cov_80']*100:.1f}% | {m['acc_80_strict']:.4f} / {m['acc_80_lenient']:.4f} | "
            f"{m['ece']:.4f} | {m['brier']:.4f} |"
        )

    md_lines = [
        "# Head-to-Head Benchmark: `alertfold-classifier:0.0.1` vs `ettin17m_v2_prepanel_anchored`",
        "",
        "## Models & Footprint",
        "",
        "| Model | Backbone | Quant / ONNX Size | Tokenizer Size | Max Len | Temp `T` | ORT 1-thread (5,104 rows) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        f"| `0.0.1` (`ghcr.io/alertfold/alertfold-classifier:0.0.1`) | `MongoDB/mdbr-leaf-mt` | {results['models']['v0_0_1']['model_onnx_mb']:.2f} MB | {results['models']['v0_0_1']['tokenizer_mb']:.2f} MB | 128 | 1.000 | {v0_t5104:.2f}s |",
        f"| `ettin17m_v2_prepanel_anchored` | `jhu-clsp/ettin-encoder-17m` | {results['models']['v2_prepanel_anchored']['model_onnx_mb']:.2f} MB | {results['models']['v2_prepanel_anchored']['tokenizer_mb']:.2f} MB | 256 | {v2_temp:.4f} | {v2_t5104:.2f}s |",
        "",
    ]
    if v0_http:
        md_lines += [
            f"- **0.0.1 Docker HTTP parity (`--cpus=1 --memory=512m`):** `{v0_http['label_mismatches']}/{v0_http['rows_checked']}` mismatches, `max_prob_diff={v0_http['max_prob_diff']}`, HTTP latency `p50={v0_http['http_p50_ms']}ms / p95={v0_http['http_p95_ms']}ms / p99={v0_http['http_p99_ms']}ms`.",
        ]
    md_lines += [
        f"- **Overlap check (292-alert vs `v1/train_templates.jsonl`):** `hash_overlap={overlap['hash_overlap_with_v1_train']}`, `exact_text_overlap={overlap['exact_text_overlap_with_v1_train']}` ({overlap['overlap_by_source']}).",
    ]
    if v0_overlap_5104:
        md_lines.append(
            f"- **Overlap check (`test_templates.jsonl` vs `0.0.1` train.jsonl):** `template_hash_overlap={v0_overlap_5104['template_hash_overlap']}`, `exact_text_overlap={v0_overlap_5104['exact_text_overlap']}`."
        )
    md_lines += [
        "",
        "## 1. Original 292-Alert Test Set (6 Natures, `also` Secondary Natures on 23 Rows)",
        "",
        f"> `ettin17m_v2_prepanel_anchored` predicted `none` on **{v2_none_on_292}/292** alerts in raw 7-nature mode.",
        "",
        "| Model / View | Acc (Strict) | Acc (Lenient) | Macro F1 (Strict) | Macro F1 (Lenient) | `cov@0.80` | `acc@0.80` (S / L) | ECE | Brier |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        row_line("`0.0.1` (`mdbr-leaf-mt`, 6-nature)", results["set_292"]["v0_6_nature"]),
        row_line("`v2_prepanel_anchored` (6-nature renorm)", results["set_292"]["v2_6_nature_renorm"]),
        row_line("`v2_prepanel_anchored` (raw 7-nature)", results["set_292"]["v2_7_nature_raw"]),
        "",
        "### Per-Nature F1 on 292-Alert Set (6-Nature)",
        "",
        "| Nature | Sup | `0.0.1` F1 (P / R) | `v2_prepanel_anchored` 6-nat F1 (P / R) | Delta F1 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for nat in NATURES_6:
        a = results["set_292"]["v0_6_nature"]["per_nature"][nat]
        b = results["set_292"]["v2_6_nature_renorm"]["per_nature"][nat]
        md_lines.append(
            f"| `{nat}` | {a['support']} | {a['f1']:.4f} ({a['precision']:.3f}/{a['recall']:.3f}) | "
            f"{b['f1']:.4f} ({b['precision']:.3f}/{b['recall']:.3f}) | {b['f1'] - a['f1']:+.4f} |"
        )
    md_lines += [
        "",
        "### Per-Source Strict Accuracy on 292-Alert Set (6-Nature)",
        "",
        "| Source | n | `0.0.1` | `v2_prepanel_anchored` (6-nat) | Delta |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for src in sorted(results["set_292"]["v0_6_nature"]["per_source"]):
        sa = results["set_292"]["v0_6_nature"]["per_source"][src]
        sb = results["set_292"]["v2_6_nature_renorm"]["per_source"][src]
        md_lines.append(f"| `{src}` | {sa['n']} | {sa['acc_strict']:.4f} | {sb['acc_strict']:.4f} | {sb['acc_strict'] - sa['acc_strict']:+.4f} |")

    md_lines += [
        "",
        "## 2. `data/splits/v1/test_templates.jsonl` (n = 5,104; Non-`none` 6-Nature Subset n = 4,810)",
        "",
        "| Model / View | Acc (Strict) | Acc (Lenient) | Macro F1 (Strict) | Macro F1 (Lenient) | `cov@0.80` | `acc@0.80` (S / L) | ECE | Brier |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        row_line("`0.0.1` (6-nat non-`none`, n=4,810)", results["set_test_templates"]["v0_6_nature_non_none_4810"]),
        row_line("`v2_prepanel_anchored` (6-nat renorm, n=4,810)", results["set_test_templates"]["v2_6_nature_non_none_4810"]),
        row_line("`v2_prepanel_anchored` (raw 7-nat, n=5,104)", results["set_test_templates"]["v2_7_nature_full_5104"]),
        "",
        "### Per-Nature F1 on `test_templates.jsonl` (6-Nature Non-`none`, n = 4,810)",
        "",
        "| Nature | Sup | `0.0.1` F1 (P / R) | `v2_prepanel_anchored` 6-nat F1 (P / R) | Delta F1 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for nat in NATURES_6:
        a = results["set_test_templates"]["v0_6_nature_non_none_4810"]["per_nature"][nat]
        b = results["set_test_templates"]["v2_6_nature_non_none_4810"]["per_nature"][nat]
        md_lines.append(
            f"| `{nat}` | {a['support']} | {a['f1']:.4f} ({a['precision']:.3f}/{a['recall']:.3f}) | "
            f"{b['f1']:.4f} ({b['precision']:.3f}/{b['recall']:.3f}) | {b['f1'] - a['f1']:+.4f} |"
        )

    args.out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"\nWrote {args.out_json} and {args.out_md}")
    print("\n" + "\n".join(md_lines))


if __name__ == "__main__":
    main()
