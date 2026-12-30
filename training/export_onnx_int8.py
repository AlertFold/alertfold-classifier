"""Multi-output ONNX export (dedup_emb, issue_emb, kind_logits) + quantization ladder."""

from __future__ import annotations

import argparse
import hashlib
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
from onnxruntime.quantization.shape_inference import quant_pre_process
from sklearn.metrics import f1_score, roc_auc_score
from transformers import AutoTokenizer

from log_preprocessor import LogPreprocessor, preprocessor_sha256
from paths import safe_path
from train_multitask import (
    KIND_LABELS,
    KIND_TO_ID,
    KIND_TO_NATURE,
    KIND_TO_NATURE_MATRIX,
    NATURE_TO_ID,
    AlertFoldMultiTaskEncoder,
    _TinyDummyBackbone,
    _text_of,
)

OUTPUT_NAMES = ["dedup_emb", "issue_emb", "kind_logits"]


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
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    dedups, issues, kinds = [], [], []
    for item in encoded:
        d, i, k = sess.run(OUTPUT_NAMES, item)
        dedups.append(d[0])
        issues.append(i[0])
        kinds.append(k[0])
    return np.stack(dedups), np.stack(issues), np.stack(kinds)


def _cosine_stats(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    na = np.linalg.norm(a, axis=-1)
    nb = np.linalg.norm(b, axis=-1)
    cos = (a * b).sum(axis=-1) / (na * nb + 1e-12)
    norm_err = float(np.max(np.abs(na - 1.0)))
    return float(cos.mean()), float(np.percentile(cos, 1)), norm_err


def _pair_auc_for_sess(
    sess: ort.InferenceSession,
    pairs: list[dict],
    head_idx: int,
    preprocessor: LogPreprocessor,
    tokenizer: AutoTokenizer,
) -> float:
    sims, labels = [], []
    for row in pairs:
        ta = preprocessor.smart_tokenize(preprocessor.mask_message(_text_of(row["a"])), tokenizer)
        tb = preprocessor.smart_tokenize(preprocessor.mask_message(_text_of(row["b"])), tokenizer)
        ea = sess.run(
            [OUTPUT_NAMES[head_idx]],
            {"input_ids": np.array([ta["input_ids"]], dtype=np.int64), "attention_mask": np.array([ta["attention_mask"]], dtype=np.int64)},
        )[0][0]
        eb = sess.run(
            [OUTPUT_NAMES[head_idx]],
            {"input_ids": np.array([tb["input_ids"]], dtype=np.int64), "attention_mask": np.array([tb["attention_mask"]], dtype=np.int64)},
        )[0][0]
        sims.append(float(np.dot(ea, eb) / (np.linalg.norm(ea) * np.linalg.norm(eb) + 1e-12)))
        labels.append(1 if float(row["score"]) >= 0.5 else 0)
    arr = np.array(labels)
    if len(arr) == 0 or len(np.unique(arr)) < 2:
        return 0.0
    return float(roc_auc_score(arr, sims))


def benchmark_buckets(
    sess: ort.InferenceSession,
    token_id: int = 10,
    buckets: tuple[int, ...] = (64, 128, 256),
    n_runs: int = 100,
) -> dict[str, dict[str, float]]:
    results = {}
    for seq_len in buckets:
        feed = {
            "input_ids": np.full((1, seq_len), token_id, dtype=np.int64),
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
    model: AlertFoldMultiTaskEncoder,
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
        output_names=OUTPUT_NAMES,
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "dedup_emb": {0: "batch"},
            "issue_emb": {0: "batch"},
            "kind_logits": {0: "batch"},
        },
    )


def _smoke_export() -> None:
    model = AlertFoldMultiTaskEncoder(
        "tiny-dummy", pooling="mean", num_kinds=len(KIND_LABELS), proj_dim=128, dropout=0.0, backbone=_TinyDummyBackbone()
    ).eval()
    dummy_ids = torch.tensor([[1, 2, 3, 4, 0, 0], [1, 5, 6, 7, 8, 9]], dtype=torch.long)
    dummy_mask = torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1]], dtype=torch.long)
    with tempfile.TemporaryDirectory() as tmp:
        fp32 = Path(tmp) / "model-fp32.onnx"
        dyn = Path(tmp) / "model-dynamic-i8.onnx"
        export_fp32_graph(model, fp32, dummy_ids, dummy_mask, opset=17)
        quantize_dynamic(fp32, dyn, weight_type=QuantType.QInt8)
        sess = make_ort_session(dyn)
        d, i, k = sess.run(
            OUTPUT_NAMES,
            {"input_ids": np.array([[1, 2, 3, 4]], dtype=np.int64), "attention_mask": np.ones((1, 4), dtype=np.int64)},
        )
        assert d.shape == (1, 128) and i.shape == (1, 128) and k.shape == (1, 22)
        assert abs(float(np.linalg.norm(d[0])) - 1.0) < 1e-4
        assert abs(float(np.linalg.norm(i[0])) - 1.0) < 1e-4
    print("smoke_export OK: dual 128d + kind(22) FP32 -> dynamic INT8 -> ORT verified")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def export_and_evaluate(args: argparse.Namespace) -> None:
    ckpt_dir = safe_path(args.checkpoint_dir)
    val_templates = safe_path(args.val_templates)
    val_issue_pairs = safe_path(args.val_issue_pairs) if args.val_issue_pairs else None
    ckpt_path = ckpt_dir / "best_model.pt"
    ckpt_sha = _sha256_file(ckpt_path)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)

    is_dummy = bool(ckpt.get("dummy_backbone", False))
    if is_dummy:
        model = AlertFoldMultiTaskEncoder(
            model_name="tiny-dummy",
            pooling=ckpt["pooling"],
            num_kinds=len(ckpt["kind_labels"]),
            proj_dim=ckpt["proj_dim"],
            dropout=0.0,
            backbone=_TinyDummyBackbone(),
        )
    else:
        model = AlertFoldMultiTaskEncoder(
            model_name=ckpt["model_name"],
            pooling=ckpt["pooling"],
            num_kinds=len(ckpt["kind_labels"]),
            proj_dim=ckpt["proj_dim"],
            revision=ckpt.get("revision"),
            dropout=0.0,
            attn_implementation="eager",
        )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    if is_dummy:
        class _DummyTok:
            pad_token_id = 0
            def num_special_tokens_to_add(self, pair: bool = False) -> int:
                return 0
            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                return [(hash(w) % 250) + 1 for w in text.split()][: ckpt["max_length"]] or [1]
            def build_inputs_with_special_tokens(self, ids: list[int]) -> list[int]:
                return ids
            def __call__(self, texts: list[str], **_: Any) -> dict[str, torch.Tensor]:
                enc = [self.encode(t) for t in texts]
                ml = max(len(x) for x in enc)
                ids = [x + [0] * (ml - len(x)) for x in enc]
                msk = [[1] * len(x) + [0] * (ml - len(x)) for x in enc]
                return {"input_ids": torch.tensor(ids, dtype=torch.long), "attention_mask": torch.tensor(msk, dtype=torch.long)}
            def save_pretrained(self, *_: Any, **__: Any) -> None:
                return None
        tokenizer = _DummyTok()
    else:
        tokenizer = AutoTokenizer.from_pretrained(ckpt_dir)
    preprocessor = LogPreprocessor(
        max_length=ckpt["max_length"],
        head_tokens=ckpt["head_tokens"],
        tail_tokens=ckpt["tail_tokens"],
    )
    bench_tok = 10 if (tokenizer.pad_token_id or 0) != 10 else 11

    out = safe_path(args.onnx_dir)
    out.mkdir(parents=True, exist_ok=True)
    # Which checkpoint each file was made from: they are replaced one by one.
    sources_path = out / ".sources.json"
    sources: dict[str, str] = json.loads(sources_path.read_text(encoding="utf-8")) if sources_path.exists() else {}

    def _is_current(path: Path) -> bool:
        return bool(
            args.resume and sources.get(path.name) == ckpt_sha and path.exists() and path.stat().st_size > 0
        )

    def _publish(tmp: Path, path: Path) -> None:
        # Forget the old source first, so that a stop in between only repeats the work.
        if sources.pop(path.name, None):
            _atomic_write_text(sources_path, json.dumps(sources, indent=2) + "\n")
        tmp.replace(path)
        sources[path.name] = ckpt_sha
        _atomic_write_text(sources_path, json.dumps(sources, indent=2) + "\n")

    fp32_path = out / "model-fp32.onnx"
    prep_path = out / "model-fp32-prep.onnx"
    gather_path = out / "model-gather-i8.onnx"
    dyn_path = out / "model-dynamic-i8.onnx"
    static_path = out / "model-static-i8.onnx"

    if not _is_current(fp32_path):
        ex = ["short alert text", "a longer alert message with extra tokens for dynamic padding verification"]
        tok_dummy = tokenizer(ex, padding=True, truncation=True, max_length=64, return_tensors="pt")
        fp32_tmp = fp32_path.with_suffix(".onnx.tmp")
        export_fp32_graph(model, fp32_tmp, tok_dummy["input_ids"], tok_dummy["attention_mask"], opset=args.opset)
        _publish(fp32_tmp, fp32_path)
    else:
        print(f"Resumed: keeping existing {fp32_path.name}", flush=True)

    val_rows = [json.loads(line) for line in val_templates.open(encoding="utf-8") if line.strip()]
    encoded_val = []
    for r in val_rows:
        tok = preprocessor.smart_tokenize(preprocessor.mask_message(r["raw_message"]), tokenizer)
        encoded_val.append({
            "input_ids": np.array([tok["input_ids"]], dtype=np.int64),
            "attention_mask": np.array([tok["attention_mask"]], dtype=np.int64),
        })

    want_all = args.quant_mode == "all"
    want_gather = want_all or args.quant_mode == "gather-i8"
    want_dyn = want_all or args.quant_mode == "dynamic-i8"
    want_static = want_all or args.quant_mode == "static-i8"

    if want_gather:
        if not _is_current(gather_path):
            tmp_g = gather_path.with_suffix(".onnx.tmp")
            quantize_dynamic(fp32_path, tmp_g, weight_type=QuantType.QInt8, op_types_to_quantize=["Gather"])
            _publish(tmp_g, gather_path)
        else:
            print(f"Resumed: keeping existing {gather_path.name}", flush=True)

    if want_dyn:
        if not _is_current(dyn_path):
            tmp_d = dyn_path.with_suffix(".onnx.tmp")
            quantize_dynamic(fp32_path, tmp_d, weight_type=QuantType.QInt8)
            _publish(tmp_d, dyn_path)
        else:
            print(f"Resumed: keeping existing {dyn_path.name}", flush=True)

    static_ok = False
    if want_static:
        static_ok = _is_current(static_path)
        if not static_ok:
            try:
                quant_pre_process(str(fp32_path), str(prep_path))
                src_for_static = prep_path
            except Exception:
                src_for_static = fp32_path
            try:
                cal_subset = encoded_val[: min(500, len(encoded_val))]
                tmp_s = static_path.with_suffix(".onnx.tmp")
                quantize_static(
                    src_for_static,
                    tmp_s,
                    LogCalibrationReader(cal_subset),
                    quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QUInt8,
                    weight_type=QuantType.QInt8,
                )
                _publish(tmp_s, static_path)
                static_ok = True
            except Exception as err:
                print(f"WARN: static quantization skipped ({err})", flush=True)
            if prep_path.exists():
                prep_path.unlink()
        else:
            print(f"Resumed: keeping existing {static_path.name}", flush=True)

    m_22_to_7 = KIND_TO_NATURE_MATRIX
    nat_truth = np.array([
        NATURE_TO_ID[r.get("nature") or KIND_TO_NATURE[r["kind"]]] for r in val_rows
    ])
    kind_idx = [KIND_TO_ID[r["kind"]] if r.get("kind") in KIND_TO_ID else -1 for r in val_rows]
    has_kind = np.array([idx >= 0 for idx in kind_idx])
    kind_truth = np.array([idx for idx in kind_idx if idx >= 0])
    issue_pairs = (
        [json.loads(line) for line in val_issue_pairs.open(encoding="utf-8") if line.strip()]
        if val_issue_pairs and val_issue_pairs.exists()
        else []
    )

    fp32_dedup, fp32_issue, fp32_kind = run_dataset(make_ort_session(fp32_path), encoded_val)
    fp32_kind_p = softmax(fp32_kind)
    fp32_nat_p = fp32_kind_p @ m_22_to_7

    candidates = [fp32_path]
    if want_gather and gather_path.exists():
        candidates.append(gather_path)
    if want_dyn and dyn_path.exists():
        candidates.append(dyn_path)
    if want_static and static_ok:
        candidates.append(static_path)
    report: dict[str, dict] = {}
    for path in candidates:
        sess = make_ort_session(path)
        dedup, issue, kind = run_dataset(sess, encoded_val)
        d_mean, d_p01, d_norm_err = _cosine_stats(dedup, fp32_dedup)
        i_mean, i_p01, i_norm_err = _cosine_stats(issue, fp32_issue)
        kind_p = softmax(kind)
        nat_p = kind_p @ m_22_to_7
        nat_drift = float(np.percentile(np.max(np.abs(nat_p - fp32_nat_p), axis=-1), 99))
        kind_drift = float(np.percentile(np.max(np.abs(kind_p - fp32_kind_p), axis=-1), 99))
        entry: dict = {
            "size_mb": round(path.stat().st_size / 1e6, 2),
            "dedup_cos_mean": round(d_mean, 5),
            "dedup_cos_p01": round(d_p01, 5),
            "dedup_norm_err": round(d_norm_err, 6),
            "issue_cos_mean": round(i_mean, 5),
            "issue_cos_p01": round(i_p01, 5),
            "issue_norm_err": round(i_norm_err, 6),
            "nature_prob_drift_p99": round(nat_drift, 5),
            "kind_prob_drift_p99": round(kind_drift, 5),
            "nature_macro_f1": round(float(f1_score(nat_truth, nat_p.argmax(axis=-1), average="macro", zero_division=0)), 4),
            "kind_macro_f1": round(float(f1_score(kind_truth, kind.argmax(axis=-1)[has_kind], average="macro", zero_division=0)), 4) if has_kind.any() else 0.0,
            "latency": benchmark_buckets(sess, token_id=bench_tok),
        }
        if issue_pairs:
            entry["issue_pair_roc_auc"] = round(_pair_auc_for_sess(sess, issue_pairs, 1, preprocessor, tokenizer), 4)
        report[path.name] = entry
        print(path.name, json.dumps(entry), flush=True)

    stride = max(len(val_rows) // 40, 1)
    parity_target = gather_path if gather_path in candidates else candidates[-1]
    parity_sess = make_ort_session(parity_target)
    expected = []
    for r in val_rows[::stride][:40]:
        masked = preprocessor.mask_message(r["raw_message"])
        tok = preprocessor.smart_tokenize(masked, tokenizer)
        d, i, k = parity_sess.run(
            OUTPUT_NAMES,
            {"input_ids": np.array([tok["input_ids"]], dtype=np.int64), "attention_mask": np.array([tok["attention_mask"]], dtype=np.int64)},
        )
        kp = softmax(k[0])
        np_ = kp @ m_22_to_7
        expected.append({
            "text": masked,
            "dedup_emb": np.round(d[0].astype(float), 5).tolist(),
            "issue_emb": np.round(i[0].astype(float), 5).tolist(),
            "kind_probs": np.round(kp.astype(float), 5).tolist(),
            "nature_probs": np.round(np_.astype(float), 5).tolist(),
        })
    _atomic_write_text(out / "expected.json", json.dumps(expected, ensure_ascii=False))

    manifest = {
        "model_name": ckpt["model_name"],
        "revision": ckpt.get("revision"),
        "pooling": ckpt["pooling"],
        "proj_dim": ckpt["proj_dim"],
        "output_names": OUTPUT_NAMES,
        "nature_labels": ckpt["nature_labels"],
        "kind_labels": ckpt["kind_labels"],
        "kind_to_nature": ckpt["kind_to_nature"],
        "dedup_threshold": None,
        "issue_threshold": None,
        "preprocessor_sha256": preprocessor_sha256(),
        "preprocess": {
            "max_length": ckpt["max_length"],
            "head_tokens": ckpt["head_tokens"],
            "tail_tokens": ckpt["tail_tokens"],
        },
        "train_templates_sha256": ckpt["train_templates_sha256"],
        "train_dedup_pairs_sha256": ckpt["train_dedup_pairs_sha256"],
        "train_issue_pairs_sha256": ckpt["train_issue_pairs_sha256"],
        "val_fp32_pt": ckpt["val_metrics"],
        "quantization_report": report,
    }
    _atomic_write_text(out / "manifest.json", json.dumps(manifest, indent=2) + "\n")
    tokenizer.save_pretrained(out)


def _encoder_defaults() -> dict:
    try:
        from config import SHARED

        return dict(SHARED.get("encoder", {}))
    except Exception:
        return {}


def main() -> None:
    cfg = _encoder_defaults()
    p = argparse.ArgumentParser()
    p.add_argument("--smoke-export", action="store_true")
    p.add_argument("--checkpoint-dir", default="checkpoints/alertfold_multitask")
    p.add_argument("--val-templates", default="data/val_templates.jsonl")
    p.add_argument("--val-issue-pairs", default="data/val_issue_pairs.jsonl")
    p.add_argument("--onnx-dir", default="onnx_artifacts/alertfold_v1")
    p.add_argument("--opset", type=int, default=int(cfg.get("opset", 17)))
    p.add_argument(
        "--quant-mode",
        choices=["all", "gather-i8", "dynamic-i8", "static-i8"],
        default=str(cfg.get("quant_mode", "all")),
        help="Quantization variant(s) to build (default: all).",
    )
    p.add_argument("--resume", action="store_true", help="Reuse the ONNX files that were made from this best_model.pt.")
    args = p.parse_args()
    if args.smoke_export:
        _smoke_export()
        return
    export_and_evaluate(args)


if __name__ == "__main__":
    main()
