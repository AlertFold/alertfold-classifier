"""Zero-training base-level benchmark for candidate Hugging Face encoder backbones.

Evaluates each backbone's frozen representations (CLS or mean pooling, L2-normalized) across
all three AlertFold tasks before spending GPU/MPS time on fine-tuning:

  1. Zero-shot Dedup      : raw cosine similarity on `real_dedup_pairs.jsonl` (ROC-AUC, PR-AUC, Spearman)
  2. Zero-shot Grouping   : online centroid `emb_time` and `hybrid_meta_emb` on `timelines.jsonl`
  3. Frozen Classify Probe: LogisticRegression fit on frozen train embeddings, scored on val & heldout
                            (6-nature, 7-nature strict/lenient, 22-kind strict/lenient, Macro F1)
"""

from __future__ import annotations

import argparse
import inspect
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from transformers import AutoModel, AutoTokenizer

from benchmark_classify import _row_text, _row_truth, load_eval_rows
from eval_grouping import _aggregate_scores, _cluster_events, score_timeline_predictions
from log_preprocessor import LogPreprocessor
from paths import safe_path
from taxonomy import KIND_LABELS, KIND_TO_NATURE, NATURE_LABELS
from train_multitask import resolve_pooling

SIX_NATURES = NATURE_LABELS[:6]


def _pick_device(explicit: str | None) -> torch.device:
    if explicit:
        return torch.device(explicit)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.inference_mode()
def encode_texts(
    model: AutoModel,
    tokenizer: Any,
    pp: LogPreprocessor,
    texts: list[str],
    *,
    pooling: str,
    device: torch.device,
    batch_size: int = 128,
) -> tuple[np.ndarray, float]:
    """Encode texts into L2-normalized float32 embeddings; returns (embeddings, ms_per_text)."""
    if not texts:
        return np.zeros((0, model.config.hidden_size), dtype=np.float32), 0.0
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    # Tokenize once on CPU, sort by length for minimal padding overhead
    encoded = [pp.smart_tokenize(t, tokenizer)["input_ids"] for t in texts]
    order = sorted(range(len(encoded)), key=lambda i: len(encoded[i]))
    out = np.zeros((len(texts), model.config.hidden_size), dtype=np.float32)

    t0 = time.perf_counter()
    for start in range(0, len(order), batch_size):
        idxs = order[start : start + batch_size]
        ml = max(len(encoded[i]) for i in idxs)
        ids = torch.full((len(idxs), ml), pad_id, dtype=torch.long)
        mask = torch.zeros((len(idxs), ml), dtype=torch.long)
        for r, i in enumerate(idxs):
            seq = encoded[i]
            ids[r, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            mask[r, : len(seq)] = 1
        ids = ids.to(device)
        mask = mask.to(device)
        hidden = model(input_ids=ids, attention_mask=mask).last_hidden_state.float()
        if pooling == "cls":
            emb = hidden[:, 0]
        else:
            m = mask.unsqueeze(-1).float()
            emb = (hidden * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        emb = torch.nn.functional.normalize(emb, p=2, dim=-1).cpu().numpy()
        for r, i in enumerate(idxs):
            out[i] = emb[r]
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return out, dt_ms / max(len(texts), 1)


def eval_zero_shot_dedup(
    emb_map: dict[str, np.ndarray],
    pairs: list[dict[str, Any]],
) -> dict[str, Any]:
    if not pairs:
        return {}
    cos = np.array([float(np.dot(emb_map[p["a"]], emb_map[p["b"]])) for p in pairs], dtype=np.float32)
    scores = np.array([float(p["score"]) for p in pairs], dtype=np.float32)
    is_pos = (scores >= 0.5).astype(np.int32)

    out: dict[str, Any] = {
        "pairs": len(pairs),
        "spearman": round(float(spearmanr(cos, scores).statistic), 4),
        "roc_auc": round(float(roc_auc_score(is_pos, cos)), 4) if len(set(is_pos)) > 1 else None,
        "pr_auc": round(float(average_precision_score(is_pos, cos)), 4) if len(set(is_pos)) > 1 else None,
    }
    pos_cos = cos[scores >= 0.99]
    fr_cos = cos[(scores >= 0.85) & (scores < 0.99)]
    neg_cos = cos[scores <= 0.01]
    if len(pos_cos):
        out["mean_cos_pos"] = round(float(pos_cos.mean()), 4)
    if len(fr_cos):
        out["mean_cos_firing_resolved"] = round(float(fr_cos.mean()), 4)
    if len(neg_cos):
        out["mean_cos_neg"] = round(float(neg_cos.mean()), 4)
    if len(pos_cos) and len(neg_cos):
        out["pos_neg_gap"] = round(float(pos_cos.mean() - neg_cos.mean()), 4)
    return out


def eval_zero_shot_grouping(
    emb_map: dict[str, np.ndarray],
    timelines: list[dict[str, Any]],
    *,
    window_min: float = 15.0,
    sim_threshold: float = 0.65,
    threshold_grid: list[float] | None = None,
    decay_per_min: float = 0.005,
) -> dict[str, Any]:
    if not timelines:
        return {}
    out: dict[str, Any] = {}
    window_secs = window_min * 60.0
    for method in ("emb_time", "hybrid_meta_emb"):
        all_parts: list[dict[str, Any]] = []
        by_src: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for tl in timelines:
            evs = tl["events"]
            vecs = np.stack([emb_map[str(e.get("text") or "")] for e in evs], axis=0)
            pred = _cluster_events(
                evs,
                method=method,
                window_secs=window_secs,
                depends_on=tl.get("depends_on") or {},
                sim_threshold=sim_threshold,
                decay_per_min=decay_per_min,
                vectors=vecs,
            )
            sc = score_timeline_predictions([e.get("issue") for e in evs], pred)
            all_parts.append(sc)
            by_src[str(tl.get("source") or "unknown")].append(sc)
        out[method] = {
            "overall": _aggregate_scores(all_parts),
            "by_source": {s: _aggregate_scores(ps) for s, ps in sorted(by_src.items())},
        }
    # Optional threshold sweep avoids penalizing tight-cone backbones (e.g. Granite/Ettin).
    if threshold_grid:
        best_f1, best_th = -1.0, sim_threshold
        for th in threshold_grid:
            parts = []
            for tl in timelines:
                evs = tl["events"]
                vecs = np.stack([emb_map[str(e.get("text") or "")] for e in evs], axis=0)
                pred = _cluster_events(
                    evs,
                    method="emb_time",
                    window_secs=window_secs,
                    depends_on=tl.get("depends_on") or {},
                    sim_threshold=th,
                    decay_per_min=decay_per_min,
                    vectors=vecs,
                )
                parts.append(score_timeline_predictions([e.get("issue") for e in evs], pred))
            f1 = _aggregate_scores(parts)["pair_f1"]
            if f1 > best_f1:
                best_f1, best_th = f1, th
        out["emb_time_sweep"] = {"best_pair_f1": round(best_f1, 4), "best_threshold": best_th}
    return out


def _score_probe(probs: np.ndarray, rows: list[dict[str, Any]]) -> dict[str, Any]:
    nat_idx = {n: i for i, n in enumerate(NATURE_LABELS)}
    kind_idx = {k: i for i, k in enumerate(KIND_LABELS)}
    m_22_to_7 = np.zeros((len(KIND_LABELS), len(NATURE_LABELS)), dtype=np.float32)
    for ki, k in enumerate(KIND_LABELS):
        m_22_to_7[ki, nat_idx[KIND_TO_NATURE[k]]] = 1.0

    p7 = probs @ m_22_to_7
    p6 = p7[:, :6]
    p6 = p6 / np.clip(p6.sum(axis=-1, keepdims=True), 1e-8, None)

    n7_strict = n7_lenient = n6_ok = n6_tot = 0
    k_strict = k_lenient = k_tot = 0
    y7_single, pred7_single = [], []
    yk_single, predk_single = [], []

    for i, r in enumerate(rows):
        acc_n, acc_k, _src = _row_truth(r)
        if acc_n:
            pn = NATURE_LABELS[int(p7[i].argmax())]
            if pn == acc_n[0]:
                n7_strict += 1
            if pn in acc_n:
                n7_lenient += 1
            if len(acc_n) == 1:
                y7_single.append(nat_idx[acc_n[0]])
                pred7_single.append(nat_idx[pn])
            six_acc = [n for n in acc_n if n in SIX_NATURES]
            if six_acc:
                n6_tot += 1
                p6n = SIX_NATURES[int(p6[i].argmax())]
                if p6n in six_acc:
                    n6_ok += 1
        if acc_k:
            k_tot += 1
            pk = KIND_LABELS[int(probs[i].argmax())]
            if pk == acc_k[0]:
                k_strict += 1
            if pk in acc_k:
                k_lenient += 1
            if len(acc_k) == 1:
                yk_single.append(kind_idx[acc_k[0]])
                predk_single.append(kind_idx[pk])

    n_rows = max(len(rows), 1)
    return {
        "n": len(rows),
        "nat6_acc": round(n6_ok / max(n6_tot, 1), 4),
        "nat7_strict": round(n7_strict / n_rows, 4),
        "nat7_lenient": round(n7_lenient / n_rows, 4),
        "nat7_macro_f1": round(float(f1_score(y7_single, pred7_single, average="macro", zero_division=0)), 4) if y7_single else 0.0,
        "kind_strict": round(k_strict / max(k_tot, 1), 4),
        "kind_lenient": round(k_lenient / max(k_tot, 1), 4),
        "kind_macro_f1": round(float(f1_score(yk_single, predk_single, average="macro", zero_division=0)), 4) if yk_single else 0.0,
    }


def eval_frozen_classify_probe(
    X_train: np.ndarray,
    train_rows: list[dict[str, Any]],
    eval_sets: dict[str, tuple[np.ndarray, list[dict[str, Any]]]],
    *,
    c_val: float = 10.0,
) -> dict[str, Any]:
    kind_idx = {k: i for i, k in enumerate(KIND_LABELS)}
    y_train = np.array([kind_idx[r["kind"]] for r in train_rows], dtype=np.int64)
    if len(set(y_train.tolist())) < 2:
        raise ValueError("Frozen classify probe requires at least 2 distinct kinds in train_rows.")
    # sklearn >= 1.10 deprecates `C` in favor of `alpha = 1/C`; stay clean on both versions.
    lr_params = inspect.signature(LogisticRegression.__init__).parameters
    reg_kw = {"alpha": 1.0 / max(c_val, 1e-9)} if "alpha" in lr_params else {"C": c_val}
    clf = LogisticRegression(max_iter=500, class_weight="balanced", **reg_kw)
    clf.fit(X_train, y_train)
    classes = clf.classes_

    out: dict[str, Any] = {}
    for name, (Xe, rows_e) in eval_sets.items():
        if not rows_e:
            continue
        raw_p = clf.predict_proba(Xe).astype(np.float32)
        full_p = np.zeros((len(rows_e), len(KIND_LABELS)), dtype=np.float32)
        for ci, cls_id in enumerate(classes):
            full_p[:, int(cls_id)] = raw_p[:, ci]
        out[name] = _score_probe(full_p, rows_e)
    return out


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Zero-Training Base Backbone Benchmark",
        "",
        f"- Device: `{report['device']}` | `max_length={report['settings']['max_length']}` | `batch_size={report['settings']['batch_size']}` | Probe: `LogisticRegression(C={report['settings']['probe_c']}, balanced)`",
        f"- Grouping zero-shot: `window={report['settings']['window_min']} min`, `sim_threshold={report['settings']['sim_threshold']}` (compare against `hybrid_meta_tfidf`: overall **0.541**, `itbench-lite` **0.853**, `ait-ads` **0.280**).",
        "",
        "## Summary Table",
        "",
        "| Model | Pool | Hidden | ms/txt | Dedup AUC | Dedup ρ | Dedup Gap | Group `emb` F1 | Group `hybrid` F1 | Heldout K-Lenient | Heldout N6 | Heldout N7-Len |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in report["models"]:
        dd = r.get("dedup") or {}
        gr = r.get("grouping") or {}
        ho = (r.get("classify_probe") or {}).get("heldout") or {}
        g_emb = ((gr.get("emb_time") or {}).get("overall") or {}).get("pair_f1")
        g_hyb = ((gr.get("hybrid_meta_emb") or {}).get("overall") or {}).get("pair_f1")
        def _f(v: Any) -> str:
            return f"{v:.3f}" if isinstance(v, (int, float)) else "n/a"
        lines.append(
            f"| `{r['model']}` | `{r['pooling']}` | {r['hidden_size']} | {r['ms_per_text']:.2f} | "
            f"{_f(dd.get('roc_auc'))} | {_f(dd.get('spearman'))} | {_f(dd.get('pos_neg_gap'))} | "
            f"{_f(g_emb)} | {_f(g_hyb)} | "
            f"{_f(ho.get('kind_lenient'))} | {_f(ho.get('nat6_acc'))} | {_f(ho.get('nat7_lenient'))} |"
        )
    if any((r.get("classify_probe") or {}).get("val") for r in report["models"]):
        lines += [
            "",
            "## Frozen Classify Probe — Val Split",
            "",
            "| Model | n | N6 Acc | N7 Strict | N7 Lenient | N7 F1 | K Strict | K Lenient | K F1 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in report["models"]:
            v = (r.get("classify_probe") or {}).get("val")
            if not v:
                continue
            lines.append(
                f"| `{r['model']}` | {v['n']} | {v['nat6_acc']:.3f} | {v['nat7_strict']:.3f} | "
                f"{v['nat7_lenient']:.3f} | {v['nat7_macro_f1']:.3f} | {v['kind_strict']:.3f} | "
                f"{v['kind_lenient']:.3f} | {v['kind_macro_f1']:.3f} |"
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description="Benchmark frozen HF encoder backbones before fine-tuning.")
    p.add_argument("--models", required=True, help="Comma-separated HF model IDs.")
    p.add_argument("--train-templates", default=None, help="Train templates JSONL for frozen classify probe.")
    p.add_argument("--val-templates", default=None, help="Val templates JSONL for frozen classify probe.")
    p.add_argument("--heldout", default="data/heldout.jsonl")
    p.add_argument("--dedup-pairs", default="data/labels/incidents/real_dedup_pairs.jsonl")
    p.add_argument("--timelines", default="data/labels/incidents/timelines.jsonl")
    p.add_argument("--event-types", default="alert")
    p.add_argument("--window-min", type=float, default=15.0)
    p.add_argument("--sim-threshold", type=float, default=0.65)
    p.add_argument("--group-thresholds", default="0.65,0.80,0.90,0.95,0.98,0.99", help="Optional comma-separated grid for emb_time best-threshold sweep.")
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--head-tokens", type=int, default=180)
    p.add_argument("--tail-tokens", type=int, default=74)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--probe-c", type=float, default=10.0)
    p.add_argument("--device", default=None)
    p.add_argument("--out-json", default=None)
    p.add_argument("--out-md", default=None)
    args = p.parse_args()

    th_grid = [float(x) for x in args.group_thresholds.split(",") if x.strip()] if args.group_thresholds else None
    entry_grid_note = th_grid
    device = _pick_device(args.device)
    pp = LogPreprocessor(max_length=args.max_length, head_tokens=args.head_tokens, tail_tokens=args.tail_tokens)
    model_names = [m.strip() for m in args.models.split(",") if m.strip()]

    # Load all datasets once
    train_rows = [r for r in load_eval_rows(safe_path(args.train_templates)) if r.get("kind") in KIND_LABELS] if args.train_templates else []
    val_rows = load_eval_rows(safe_path(args.val_templates)) if args.val_templates else []
    heldout_rows = load_eval_rows(safe_path(args.heldout)) if args.heldout and Path(safe_path(args.heldout)).exists() else []
    dedup_pairs = load_eval_rows(safe_path(args.dedup_pairs)) if args.dedup_pairs and Path(safe_path(args.dedup_pairs)).exists() else []

    etypes = {t.strip() for t in args.event_types.split(",") if t.strip()} if args.event_types else None
    timelines: list[dict[str, Any]] = []
    if args.timelines and Path(safe_path(args.timelines)).exists():
        with safe_path(args.timelines).open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                tl = json.loads(line)
                evs = [e for e in (tl.get("events") or []) if etypes is None or e.get("type") in etypes]
                if any(e.get("issue") is not None for e in evs):
                    timelines.append({**tl, "events": evs})

    # Collect unique texts across every enabled benchmark so each text is encoded exactly ONCE per model.
    unique_texts_set: set[str] = set()
    for r in (*train_rows, *val_rows, *heldout_rows):
        unique_texts_set.add(_row_text(r))
    for pr in dedup_pairs:
        unique_texts_set.add(str(pr["a"]))
        unique_texts_set.add(str(pr["b"]))
    for tl in timelines:
        for e in tl["events"]:
            unique_texts_set.add(str(e.get("text") or ""))
    unique_texts = sorted(unique_texts_set)
    print(f"Device={device} | unique_texts={len(unique_texts):,} | train={len(train_rows):,} val={len(val_rows):,} heldout={len(heldout_rows):,} dedup={len(dedup_pairs):,} timelines={len(timelines)}", flush=True)

    results: list[dict[str, Any]] = []
    for mname in model_names:
        pooling = resolve_pooling(mname, None)
        t_load = time.perf_counter()
        print(f"\n=== {mname} (pooling={pooling}) ===", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(mname)
        model = AutoModel.from_pretrained(mname, attn_implementation="sdpa").to(device)
        if hasattr(model, "use_kernels"):
            model.use_kernels = False
        model.eval()
        load_s = time.perf_counter() - t_load

        vecs, ms_per_text = encode_texts(
            model,
            tokenizer,
            pp,
            unique_texts,
            pooling=pooling,
            device=device,
            batch_size=args.batch_size,
        )
        emb_map = {t: vecs[i] for i, t in enumerate(unique_texts)}
        hidden_size = int(model.config.hidden_size)
        n_params = int(sum(p.numel() for p in model.parameters()))
        del model
        if device.type == "mps":
            torch.mps.empty_cache()
        elif device.type == "cuda":
            torch.cuda.empty_cache()

        entry: dict[str, Any] = {
            "model": mname,
            "pooling": pooling,
            "hidden_size": hidden_size,
            "params": n_params,
            "load_s": round(load_s, 2),
            "ms_per_text": round(ms_per_text, 4),
            "dedup": eval_zero_shot_dedup(emb_map, dedup_pairs),
            "grouping": eval_zero_shot_grouping(
                emb_map,
                timelines,
                window_min=args.window_min,
                sim_threshold=args.sim_threshold,
                threshold_grid=entry_grid_note,
            ),
            "classify_probe": {},
        }
        if train_rows:
            X_tr = np.stack([emb_map[_row_text(r)] for r in train_rows], axis=0)
            ev_sets: dict[str, tuple[np.ndarray, list[dict[str, Any]]]] = {}
            if val_rows:
                ev_sets["val"] = (np.stack([emb_map[_row_text(r)] for r in val_rows], axis=0), val_rows)
            if heldout_rows:
                ev_sets["heldout"] = (np.stack([emb_map[_row_text(r)] for r in heldout_rows], axis=0), heldout_rows)
            entry["classify_probe"] = eval_frozen_classify_probe(X_tr, train_rows, ev_sets, c_val=args.probe_c)

        print(json.dumps({
            "ms_per_text": entry["ms_per_text"],
            "dedup": entry["dedup"],
            "group_emb_f1": ((entry["grouping"].get("emb_time") or {}).get("overall") or {}).get("pair_f1"),
            "group_hybrid_f1": ((entry["grouping"].get("hybrid_meta_emb") or {}).get("overall") or {}).get("pair_f1"),
            "probe_heldout": entry["classify_probe"].get("heldout"),
        }), flush=True)
        results.append(entry)

    report = {
        "device": str(device),
        "settings": {
            "max_length": args.max_length,
            "batch_size": args.batch_size,
            "probe_c": args.probe_c,
            "window_min": args.window_min,
            "sim_threshold": args.sim_threshold,
            "event_types": sorted(etypes) if etypes else None,
        },
        "models": results,
    }
    md = render_markdown(report)
    print("\n" + md, flush=True)
    if args.out_json:
        oj = safe_path(args.out_json)
        oj.parent.mkdir(parents=True, exist_ok=True)
        oj.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.out_md:
        om = safe_path(args.out_md)
        om.parent.mkdir(parents=True, exist_ok=True)
        om.write_text(md, encoding="utf-8")


if __name__ == "__main__":
    main()
