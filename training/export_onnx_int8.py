"""Multi-output ONNX export, 4-step quantization ladder, drift/latency checks, and manifest.json."""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_dynamic,
    quantize_static,
)
from sklearn.metrics import f1_score
from transformers import AutoTokenizer

from log_preprocessor import LogPreprocessor, preprocessor_sha256
from train_multitask import (
    DOMAIN_TO_ID,
    SEVERITY_TO_ID,
    MultiTaskLogEncoder,
    _TinyDummyBackbone,
    to_record,
)


class LogCalibrationReader(CalibrationDataReader):
    def __init__(self, encoded: list[dict[str, np.ndarray]]) -> None:
        self._iter = iter(encoded)

    def get_next(self) -> dict[str, np.ndarray] | None:
        return next(self._iter, None)


def make_ort_session(path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.enable_mem_pattern = False
    opts.log_severity_level = 3
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(shifted)
    return e / e.sum(axis=-1, keepdims=True)


def run_dataset(
    sess: ort.InferenceSession,
    encoded: list[dict[str, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    embs, doms, sevs, noises = [], [], [], []
    for item in encoded:
        e, d, s, n = sess.run(None, item)
        embs.append(e[0])
        doms.append(d[0])
        sevs.append(s[0])
        noises.append(float(n[0]))
    return np.stack(embs), np.stack(doms), np.stack(sevs), np.array(noises)


def benchmark_buckets(
    sess: ort.InferenceSession,
    pad_id: int,
    buckets: tuple[int, ...] = (64, 128, 256),
    n_runs: int = 100,
) -> dict[str, dict[str, float]]:
    results = {}
    for seq_len in buckets:
        feed = {
            "input_ids": np.full((1, seq_len), pad_id if pad_id > 0 else 10, dtype=np.int64),
            "attention_mask": np.ones((1, seq_len), dtype=np.int64),
        }
        for _ in range(10):
            sess.run(None, feed)
        times = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            sess.run(None, feed)
            times.append((time.perf_counter() - t0) * 1000.0)
        results[str(seq_len)] = {
            "p50_ms": round(float(np.percentile(times, 50)), 2),
            "p95_ms": round(float(np.percentile(times, 95)), 2),
            "p99_ms": round(float(np.percentile(times, 99)), 2),
        }
    return results


def export_fp32_graph(
    model: MultiTaskLogEncoder,
    fp32_path: Path,
    dummy_ids: torch.Tensor,
    dummy_mask: torch.Tensor,
    opset: int = 17,
) -> None:
    torch.onnx.export(
        model,
        (dummy_ids, dummy_mask),
        str(fp32_path),
        opset_version=opset,
        dynamo=False,
        do_constant_folding=True,
        input_names=["input_ids", "attention_mask"],
        output_names=["embedding", "domain_logits", "severity_logits", "noise_logit"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "embedding": {0: "batch"},
            "domain_logits": {0: "batch"},
            "severity_logits": {0: "batch"},
            "noise_logit": {0: "batch"},
        },
    )


def _smoke_export() -> None:
    model = MultiTaskLogEncoder("tiny-dummy", pooling="mean", dropout=0.0, backbone=_TinyDummyBackbone()).eval()
    dummy_ids = torch.tensor([[1, 2, 3, 4, 0, 0], [1, 5, 6, 7, 8, 9]], dtype=torch.long)
    dummy_mask = torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1]], dtype=torch.long)
    with tempfile.TemporaryDirectory() as tmp:
        fp32 = Path(tmp) / "model-fp32.onnx"
        dyn = Path(tmp) / "model-dynamic-i8.onnx"
        export_fp32_graph(model, fp32, dummy_ids, dummy_mask, opset=17)
        quantize_dynamic(fp32, dyn, weight_type=QuantType.QInt8)
        sess = make_ort_session(dyn)
        outs = sess.run(
            ["embedding", "domain_logits", "severity_logits", "noise_logit"],
            {"input_ids": np.array([[1, 2, 3, 4]], dtype=np.int64), "attention_mask": np.ones((1, 4), dtype=np.int64)},
        )
        assert outs[0].shape == (1, 64)
        assert outs[1].shape == (1, 8)
        assert outs[2].shape == (1, 4)
        assert outs[3].shape == (1,)
        norm = float(np.linalg.norm(outs[0][0]))
        assert abs(norm - 1.0) < 1e-4, f"Expected unit norm, got {norm}"
    print("smoke_export OK: multi-output FP32 -> dynamic INT8 -> ORT verified")


def export_and_evaluate(args: argparse.Namespace) -> None:
    ckpt_dir = Path(args.checkpoint_dir)
    ckpt = torch.load(ckpt_dir / "best_model.pt", map_location="cpu", weights_only=True)

    model = MultiTaskLogEncoder(
        model_name=ckpt["model_name"],
        pooling=ckpt["pooling"],
        revision=ckpt.get("revision"),
        dropout=0.0,
        attn_implementation="eager",
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(ckpt_dir)
    preprocessor = LogPreprocessor(
        max_length=ckpt["max_length"],
        head_tokens=ckpt["head_tokens"],
        tail_tokens=ckpt["tail_tokens"],
    )
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    out = Path(args.onnx_dir)
    out.mkdir(parents=True, exist_ok=True)
    fp32_path = out / "model-fp32.onnx"
    gather_path = out / "model-gather-i8.onnx"
    dyn_path = out / "model-dynamic-i8.onnx"
    static_path = out / "model-static-i8.onnx"

    ex = ["short log message", "a longer log message with extra context for dynamic padding verification"]
    tok_dummy = tokenizer(ex, padding=True, truncation=True, max_length=64, return_tensors="pt")
    export_fp32_graph(model, fp32_path, tok_dummy["input_ids"], tok_dummy["attention_mask"], opset=args.opset)

    val_rows = [json.loads(line) for line in Path(args.val_templates).open(encoding="utf-8") if line.strip()]
    encoded_val = []
    for r in val_rows:
        txt = preprocessor.preprocess_text(to_record(r), metadata_dropout=0.0, drop_all_prob=0.0)
        tok = preprocessor.smart_tokenize(txt, tokenizer)
        encoded_val.append({
            "input_ids": np.array([tok["input_ids"]], dtype=np.int64),
            "attention_mask": np.array([tok["attention_mask"]], dtype=np.int64),
        })

    quantize_dynamic(fp32_path, gather_path, weight_type=QuantType.QInt8, op_types_to_quantize=["Gather"])
    quantize_dynamic(fp32_path, dyn_path, weight_type=QuantType.QInt8)
    cal_subset = encoded_val[: min(500, len(encoded_val))]
    quantize_static(
        fp32_path,
        static_path,
        LogCalibrationReader(cal_subset),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
    )

    dom_truth = np.array([DOMAIN_TO_ID[r["domain"]] for r in val_rows])
    sev_truth = np.array([SEVERITY_TO_ID[r["severity_inferred"]] for r in val_rows])
    noise_truth = np.array([int(r["is_noise"]) for r in val_rows])

    fp32_emb, fp32_dom, _, _ = run_dataset(make_ort_session(fp32_path), encoded_val)
    fp32_dom_p = softmax(fp32_dom)
    report: dict[str, dict] = {}

    for path in (fp32_path, gather_path, dyn_path, static_path):
        sess = make_ort_session(path)
        emb, dom, sev, noise = run_dataset(sess, encoded_val)
        dom_p = softmax(dom)
        cos = (emb * fp32_emb).sum(axis=-1) / (
            np.linalg.norm(emb, axis=-1) * np.linalg.norm(fp32_emb, axis=-1) + 1e-12
        )
        max_norm_err = float(np.max(np.abs(np.linalg.norm(emb, axis=-1) - 1.0)))
        dp_drift = np.max(np.abs(dom_p - fp32_dom_p), axis=-1)
        entry = {
            "size_mb": round(path.stat().st_size / 1e6, 2),
            "cos_mean": round(float(cos.mean()), 5),
            "cos_p01": round(float(np.percentile(cos, 1)), 5),
            "max_norm_err": round(max_norm_err, 6),
            "dom_prob_drift_p99": round(float(np.percentile(dp_drift, 99)), 5),
            "domain_macro_f1": round(float(f1_score(dom_truth, dom.argmax(axis=-1), average="macro")), 4),
            "severity_macro_f1": round(float(f1_score(sev_truth, sev.argmax(axis=-1), average="macro")), 4),
            "noise_f1": round(float(f1_score(noise_truth, (noise >= 0.0).astype(int), zero_division=0)), 4),
            "latency": benchmark_buckets(sess, pad_id),
        }
        report[path.name] = entry
        print(path.name, json.dumps(entry), flush=True)

    manifest = {
        "model_name": ckpt["model_name"],
        "revision": ckpt.get("revision"),
        "pooling": ckpt["pooling"],
        "domain_labels": ckpt["domain_labels"],
        "severity_labels": ckpt["severity_labels"],
        "pair_optimal_threshold": None,
        "noise_threshold": 0.5,
        "preprocessor_version": preprocessor_sha256(),
        "preprocess": {
            "max_length": ckpt["max_length"],
            "head_tokens": ckpt["head_tokens"],
            "tail_tokens": ckpt["tail_tokens"],
        },
        "train_templates_sha256": ckpt["train_templates_sha256"],
        "train_pairs_sha256": ckpt["train_pairs_sha256"],
        "val_fp32_pt": ckpt["val_metrics"],
        "quantization_report": report,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    tokenizer.save_pretrained(out)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--smoke-export", action="store_true")
    p.add_argument("--checkpoint-dir", default="checkpoints/granite_r2_multitask")
    p.add_argument("--val-templates", default="data/val_templates.jsonl")
    p.add_argument("--onnx-dir", default="onnx_artifacts/granite_r2")
    p.add_argument("--opset", type=int, default=17)
    args = p.parse_args()
    if args.smoke_export:
        _smoke_export()
        return
    export_and_evaluate(args)


if __name__ == "__main__":
    main()
