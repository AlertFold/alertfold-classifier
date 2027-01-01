"""Portable 1-thread CPU ONNX (FP32 + INT8) speed & memory benchmark for candidate encoders.

Supports two workflows:
  1. Local export + benchmark (requires torch, transformers, onnxruntime):
       uv run --group train python bench/bench_backbone_speed.py \\
         --models MongoDB/mdbr-leaf-mt,jhu-clsp/ettin-encoder-17m,... \\
         --onnx-dir bench/out/onnx_speed \\
         --alerts data/heldout.jsonl \\
         --out-json bench/out/speed_mac_1thread.json \\
         --out-md bench/out/speed_mac_1thread.md

  2. Measure exported ONNX bundles on a Raspberry Pi or 1-core VPS (no torch/transformers needed!):
       python3 bench/bench_backbone_speed.py \\
         --bench-only --onnx-dir ./onnx_speed \\
         --alerts ./heldout.jsonl \\
         --out-json ./speed_pi5_1core.json \\
         --out-md ./speed_pi5_1core.md

Uses the same single-thread ONNX Runtime configuration as the Rust classifier service
(`intra_op=1, inter_op=1, ORT_SEQUENTIAL, enable_mem_pattern=False, CPUExecutionProvider`).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

DEFAULT_POOLING = {
    "ibm-granite/granite-embedding-english-r2": "cls",
    "ibm-granite/granite-embedding-97m-multilingual-r2": "cls",
    "ibm-granite/granite-embedding-small-english-r2": "cls",
    "ibm-granite/granite-embedding-30m-english": "cls",
    "jhu-clsp/ettin-encoder-17m": "mean",
    "jhu-clsp/ettin-encoder-32m": "mean",
    "jhu-clsp/ettin-encoder-68m": "mean",
    "MongoDB/mdbr-leaf-mt": "mean",
}


def _slug(model_name: str) -> str:
    return model_name.replace("/", "__")


def _host_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "system": platform.system(),
        "machine": platform.machine(),
        "platform": platform.platform(),
        "cores": os.cpu_count(),
    }
    try:
        if platform.system() == "Darwin":
            info["cpu"] = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        elif Path("/proc/cpuinfo").exists():
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith(("model name", "Model", "Hardware")):
                    info.setdefault("cpu", line.split(":", 1)[1].strip())
                    break
            dt_model = Path("/proc/device-tree/model")
            if dt_model.exists():
                info["board"] = dt_model.read_text(encoding="utf-8", errors="ignore").strip("\x00\n")
    except Exception:
        pass
    return info


def _process_rss_mb() -> float:
    """Process-lifetime peak RSS (high-water mark)."""
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if platform.system() == "Darwin":
        return round(usage / (1024.0 * 1024.0), 1)
    return round(usage / 1024.0, 1)


def _current_rss_mb() -> float | None:
    """Current resident set size on Linux via /proc/self/status (None on macOS)."""
    status = Path("/proc/self/status")
    if status.exists():
        for line in status.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("VmRSS:"):
                kb = int(line.split()[1])
                return round(kb / 1024.0, 1)
    return None


def _load_alert_texts(path: Path, limit: int) -> list[str]:
    texts: list[str] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("raw_message"):
                t = str(r["raw_message"])
            else:
                t = f"{str(r.get('title') or '').strip()}\n{str(r.get('summary') or '').strip()}".strip()
            if t:
                texts.append(t)
            if len(texts) >= limit:
                break
    return texts


def _make_ort_session(onnx_path: Path, threads: int = 1) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.enable_mem_pattern = False
    opts.log_severity_level = 3
    return ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])


def _export_backbone(model_name: str, out_dir: Path, max_length: int, opset: int = 17) -> dict[str, Any]:
    import torch
    import torch.nn as nn
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from transformers import AutoModel, AutoTokenizer

    pooling = DEFAULT_POOLING.get(model_name, "mean")
    bundle = out_dir / _slug(model_name)
    bundle.mkdir(parents=True, exist_ok=True)
    fp32_path = bundle / "model-fp32.onnx"
    i8_path = bundle / "model-i8.onnx"
    meta_path = bundle / "meta.json"

    if fp32_path.exists() and i8_path.exists() and meta_path.exists():
        print(f"[skip export] {model_name} already exported at {bundle}", flush=True)
        return json.loads(meta_path.read_text(encoding="utf-8"))

    print(f"[export] {model_name} (pooling={pooling}) -> {bundle}", flush=True)
    tok = AutoTokenizer.from_pretrained(model_name)
    tok.save_pretrained(bundle)

    backbone = AutoModel.from_pretrained(model_name, attn_implementation="eager", dtype=torch.float32).float()
    if hasattr(backbone, "use_kernels"):
        backbone.use_kernels = False
    backbone.eval()

    class _Wrapped(nn.Module):
        def __init__(self, enc: nn.Module, pool: str) -> None:
            super().__init__()
            self.enc = enc
            self.pool = pool

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
            h = self.enc(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            if self.pool == "cls":
                emb = h[:, 0]
            else:
                m = attention_mask.unsqueeze(-1).to(h.dtype)
                emb = (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
            return torch.nn.functional.normalize(emb, p=2, dim=-1)

    wrapped = _Wrapped(backbone, pooling).eval()
    dummy_ids = torch.ones((1, 32), dtype=torch.long)
    dummy_mask = torch.ones((1, 32), dtype=torch.long)

    with torch.no_grad():
        torch.onnx.export(
            wrapped,
            (dummy_ids, dummy_mask),
            str(fp32_path),
            input_names=["input_ids", "attention_mask"],
            output_names=["embedding"],
            dynamic_axes={
                "input_ids": {0: "batch", 1: "seq"},
                "attention_mask": {0: "batch", 1: "seq"},
                "embedding": {0: "batch"},
            },
            opset_version=opset,
            dynamo=False,
        )

    try:
        quantize_dynamic(
            model_input=str(fp32_path),
            model_output=str(i8_path),
            weight_type=QuantType.QInt8,
        )
        i8_ok = True
        i8_err = None
    except Exception as exc:
        i8_ok = False
        i8_err = str(exc)

    meta = {
        "model": model_name,
        "slug": _slug(model_name),
        "pooling": pooling,
        "hidden_size": int(backbone.config.hidden_size),
        "params": int(sum(p.numel() for p in backbone.parameters())),
        "max_length": max_length,
        "fp32_mb": round(fp32_path.stat().st_size / (1024.0 * 1024.0), 1),
        "i8_mb": round(i8_path.stat().st_size / (1024.0 * 1024.0), 1) if i8_ok and i8_path.exists() else None,
        "i8_error": i8_err,
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def _encode_with_tokenizer_json(tok_path: Path, texts: list[str], max_length: int) -> list[dict[str, np.ndarray]]:
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tok_path))
    if hasattr(tok, "no_padding"):
        tok.no_padding()
    if hasattr(tok, "enable_truncation"):
        tok.enable_truncation(max_length=max_length)
    # tokenizers >= 1.0 separates Tokenizer (config) from CompiledTokenizer (encode/decode).
    if not hasattr(tok, "encode") and hasattr(tok, "compile"):
        tok.padding = None
        tok = tok.compile()
    encoded: list[dict[str, np.ndarray]] = []
    for t in texts:
        enc = tok.encode(t)
        ids_list = list(enc.ids)[:max_length]
        ids = np.array([ids_list], dtype=np.int64)
        mask = np.ones_like(ids, dtype=np.int64)
        encoded.append({"input_ids": ids, "attention_mask": mask})
    return encoded


def _bench_onnx_file(
    onnx_path: Path,
    encoded: list[dict[str, np.ndarray]],
    *,
    threads: int,
    warmup: int,
    runs: int,
) -> dict[str, Any]:
    sess = _make_ort_session(onnx_path, threads=threads)
    in_names = {i.name for i in sess.get_inputs()}

    def _feed(item: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        f = {"input_ids": item["input_ids"], "attention_mask": item["attention_mask"]}
        if "token_type_ids" in in_names:
            f["token_type_ids"] = np.zeros_like(item["input_ids"])
        return f

    n = len(encoded)
    for k in range(warmup):
        sess.run(None, _feed(encoded[k % n]))

    lat_ms: list[float] = []
    t_all0 = time.perf_counter()
    for _ in range(runs):
        for item in encoded:
            t0 = time.perf_counter()
            sess.run(None, _feed(item))
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
    total_s = time.perf_counter() - t_all0
    arr = np.array(lat_ms, dtype=np.float64)
    cur_rss = _current_rss_mb()
    del sess
    gc.collect()
    return {
        "file_mb": round(onnx_path.stat().st_size / (1024.0 * 1024.0), 1),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "p99_ms": round(float(np.percentile(arr, 99)), 2),
        "mean_ms": round(float(arr.mean()), 2),
        "alerts_per_s": round(len(lat_ms) / max(total_s, 1e-9), 1),
        "samples": len(lat_ms),
        "session_rss_mb": cur_rss,
    }


def render_markdown(report: dict[str, Any]) -> str:
    h = report["host"]
    cpu_desc = h.get("board") or h.get("cpu") or h.get("machine")
    lines = [
        "# Single-Thread CPU ONNX Speed Benchmark",
        "",
        f"- Host: `{cpu_desc}` (`{h.get('machine')}`, `{h.get('cores')}` cores, `{h.get('system')}`)",
        f"- Settings: `threads={report['settings']['threads']}`, `alerts={report['settings']['alerts']}`, `warmup={report['settings']['warmup']}`, `runs={report['settings']['runs']}`, `max_length={report['settings']['max_length']}`",
        "",
        "| Model | Params | FP32 MB | FP32 p50 (ms) | FP32 p95 | FP32 /s | INT8 MB | INT8 p50 (ms) | INT8 p95 | INT8 /s |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in report["models"]:
        fp = r.get("fp32") or {}
        i8 = r.get("int8") or {}
        def _v(d: dict[str, Any], k: str) -> str:
            if not d:
                return "n/a"
            if d.get("error"):
                return "err"
            val = d.get(k)
            return f"{val}" if val is not None else "n/a"
        p_m = f"{r['params']/1e6:.1f}M" if isinstance(r.get("params"), int) else "?"
        lines.append(
            f"| `{r['model']}` | {p_m} | {_v(fp,'file_mb')} | **{_v(fp,'p50_ms')}** | {_v(fp,'p95_ms')} | {_v(fp,'alerts_per_s')} | "
            f"{_v(i8,'file_mb')} | **{_v(i8,'p50_ms')}** | {_v(i8,'p95_ms')} | {_v(i8,'alerts_per_s')} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description="Export and benchmark 1-thread CPU ONNX encoder latency.")
    p.add_argument("--models", default="", help="Comma-separated HF model IDs (for export mode).")
    p.add_argument("--onnx-dir", required=True, help="Directory holding exported <slug>/model-{fp32,i8}.onnx bundles.")
    p.add_argument("--alerts", required=True, help="JSONL with alert texts (e.g. data/heldout.jsonl).")
    p.add_argument("--limit", type=int, default=200, help="Number of alerts per run.")
    p.add_argument("--warmup", type=int, default=25)
    p.add_argument("--runs", type=int, default=1)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--export-only", action="store_true")
    p.add_argument("--bench-only", action="store_true")
    p.add_argument("--out-json", default=None)
    p.add_argument("--out-md", default=None)
    args = p.parse_args()

    onnx_dir = Path(args.onnx_dir)
    onnx_dir.mkdir(parents=True, exist_ok=True)
    model_list = [m.strip() for m in args.models.split(",") if m.strip()]

    metas: list[dict[str, Any]] = []
    if not args.bench_only:
        if not model_list:
            sys.exit("Pass --models ... or --bench-only")
        for m in model_list:
            metas.append(_export_backbone(m, onnx_dir, max_length=args.max_length))
    else:
        for meta_file in sorted(onnx_dir.glob("*/meta.json")):
            metas.append(json.loads(meta_file.read_text(encoding="utf-8")))
        if model_list:
            wanted = {_slug(m) for m in model_list}
            metas = [m for m in metas if m.get("slug") in wanted]

    if args.export_only:
        print(f"Exported {len(metas)} bundles to {onnx_dir}")
        return

    texts = _load_alert_texts(Path(args.alerts), args.limit)
    results: list[dict[str, Any]] = []
    for meta in metas:
        bundle = onnx_dir / meta["slug"]
        tok_path = bundle / "tokenizer.json"
        if not tok_path.exists():
            print(f"[skip] missing tokenizer.json in {bundle}", flush=True)
            continue
        encoded = _encode_with_tokenizer_json(tok_path, texts, max_length=args.max_length)
        entry = dict(meta)
        fp32_path = bundle / "model-fp32.onnx"
        i8_path = bundle / "model-i8.onnx"
        print(f"[bench] {meta['model']} (threads={args.threads}, n={len(encoded)}, runs={args.runs})", flush=True)
        if fp32_path.exists():
            try:
                entry["fp32"] = _bench_onnx_file(fp32_path, encoded, threads=args.threads, warmup=args.warmup, runs=args.runs)
            except Exception as exc:
                entry["fp32"] = {"error": str(exc)}
        if i8_path.exists():
            try:
                entry["int8"] = _bench_onnx_file(i8_path, encoded, threads=args.threads, warmup=args.warmup, runs=args.runs)
            except Exception as exc:
                entry["int8"] = {"error": str(exc)}
        entry["process_peak_rss_mb"] = _process_rss_mb()
        results.append(entry)

    report = {
        "host": _host_info(),
        "settings": {
            "threads": args.threads,
            "alerts": len(texts),
            "warmup": args.warmup,
            "runs": args.runs,
            "max_length": args.max_length,
        },
        "models": results,
    }
    md = render_markdown(report)
    print("\n" + md, flush=True)
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.out_md:
        Path(args.out_md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_md).write_text(md, encoding="utf-8")


if __name__ == "__main__":
    main()
