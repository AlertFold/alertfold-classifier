"""Data-independent incident grouping evaluator on real timelines (PLAN-DATASET.md schema).

Evaluates any grouping strategy across timelines that contain ground-truth assigned `issue` IDs
(e.g. ITBench-Lite and AIT-ADS), cleanly separating `issue != null` events from `issue = null`
background noise. Timelines with zero assigned events (e.g. RCAEval case-only logs) are skipped.

Built-in baselines (zero GPU / zero API cost):
  - time_window          : group all events within T minutes
  - host_time            : group events sharing host within T minutes
  - service_time         : group events sharing service within T minutes
  - service_or_dep_time  : group events sharing service OR linked via depends_on within T minutes
  - tfidf_time           : online centroid TF-IDF cosine - time_penalty >= threshold
  - hybrid_meta_tfidf    : metadata affinity (host/service/depends_on) + TF-IDF cosine + time decay

Optional neural plug-in:
  - --embedder /path/to/onnx_bundle  (uses Classifier ONNX `issue_emb` in online centroid mode)
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import adjusted_rand_score

from paths import safe_path

_ISO_Z_RE = re.compile(r"Z$")


def _parse_ts(ts: Any) -> float | None:
    if ts is None or ts == "":
        return None
    if isinstance(ts, (int, float)):
        return float(ts)
    s = str(ts).strip()
    if re.fullmatch(r"\d+(\.\d+)?", s):
        return float(s)
    try:
        s_norm = _ISO_Z_RE.sub("+00:00", s.replace(" ", "T"))
        m = re.match(r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})(?:\.(\d+))?(.*)$", s_norm)
        if m:
            frac = (m.group(2) or "")[:6]
            s_norm = f"{m.group(1)}.{frac}{m.group(3)}" if frac else f"{m.group(1)}{m.group(3)}"
        return datetime.fromisoformat(s_norm).timestamp()
    except ValueError:
        return None


def _norm_edges(depends_on: dict[str, Any]) -> set[tuple[str, str]]:
    """Build undirected normalized adjacency pairs from depends_on."""
    edges: set[tuple[str, str]] = set()
    for src, targets in (depends_on or {}).items():
        s = str(src).strip().lower()
        tlist = targets if isinstance(targets, list) else [targets]
        for t in tlist:
            tt = str(t).strip().lower()
            if s and tt and s != tt:
                edges.add((s, tt))
                edges.add((tt, s))
    return edges


def _service_match(a: str, b: str, edges: set[tuple[str, str]]) -> bool:
    sa, sb = a.strip().lower(), b.strip().lower()
    if not sa or not sb:
        return False
    if sa == sb or sa in sb or sb in sa:
        return True
    if (sa, sb) in edges:
        return True
    # Match ITBench-style group IDs like "frontend-proxy-service-1" against "frontend-proxy"
    for ea, eb in edges:
        if (sa in ea and sb in eb) or (sb in ea and sa in eb):
            return True
    return False


def _cluster_events(
    events: list[dict[str, Any]],
    *,
    method: str,
    window_secs: float,
    depends_on: dict[str, Any],
    sim_threshold: float,
    decay_per_min: float,
    vectors: np.ndarray | None = None,
) -> list[int]:
    """Online single-pass clustering returning one integer cluster ID per event."""
    n = len(events)
    if n == 0:
        return []
    edges = _norm_edges(depends_on)
    times = [_parse_ts(e.get("time")) for e in events]

    # Pre-normalize vectors for fast cosine dot products
    norm_vecs: np.ndarray | None = None
    if vectors is not None and len(vectors) == n:
        norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
        norm_vecs = vectors / np.clip(norms, 1e-8, None)

    clusters: list[dict[str, Any]] = []
    pred: list[int] = []

    for i, ev in enumerate(events):
        t_i = times[i]
        h_i = str(ev.get("host") or "").strip().lower()
        s_i = str(ev.get("service") or "").strip().lower()
        v_i = norm_vecs[i] if norm_vecs is not None else None

        best_cid = -1
        best_score = -1e9

        for cid, cl in enumerate(clusters):
            t_last = cl["last_t"]
            if t_i is not None and t_last is not None:
                dt = abs(t_i - t_last)
                if dt > window_secs:
                    continue
                dt_min = dt / 60.0
            else:
                dt_min = 0.0

            if method == "time_window":
                score = -dt_min
                ok = True
            elif method == "host_time":
                ok = bool(h_i) and h_i in cl["hosts"]
                score = 1.0 - dt_min * 1e-4 if ok else -1.0
            elif method == "service_time":
                ok = bool(s_i) and s_i in cl["services"]
                score = 1.0 - dt_min * 1e-4 if ok else -1.0
            elif method == "service_or_dep_time":
                ok = bool(s_i) and any(_service_match(s_i, cs, edges) for cs in cl["services"])
                score = 1.0 - dt_min * 1e-4 if ok else -1.0
            elif method in ("tfidf_time", "emb_time"):
                if v_i is None or cl["centroid"] is None:
                    ok, score = False, -1.0
                else:
                    sim = float(np.dot(v_i, cl["centroid"]))
                    score = sim - decay_per_min * dt_min
                    ok = score >= sim_threshold
            elif method == "hybrid_meta_tfidf":
                sim = float(np.dot(v_i, cl["centroid"])) if (v_i is not None and cl["centroid"] is not None) else 0.0
                svc_hit = 1.0 if (s_i and any(_service_match(s_i, cs, edges) for cs in cl["services"])) else 0.0
                host_hit = 1.0 if (h_i and h_i in cl["hosts"]) else 0.0
                score = 0.55 * sim + 0.30 * svc_hit + 0.15 * host_hit - decay_per_min * dt_min
                ok = score >= sim_threshold
            else:
                raise ValueError(f"Unknown method: {method!r}")

            if ok and score > best_score:
                best_score = score
                best_cid = cid

        if best_cid == -1:
            best_cid = len(clusters)
            clusters.append({
                "last_t": t_i,
                "hosts": {h_i} if h_i else set(),
                "services": {s_i} if s_i else set(),
                "count": 1,
                "centroid": v_i.copy() if v_i is not None else None,
            })
        else:
            cl = clusters[best_cid]
            if t_i is not None and (cl["last_t"] is None or t_i > cl["last_t"]):
                cl["last_t"] = t_i
            if h_i:
                cl["hosts"].add(h_i)
            if s_i:
                cl["services"].add(s_i)
            if v_i is not None and cl["centroid"] is not None:
                c = cl["count"]
                if c < 20:
                    updated = (cl["centroid"] * c + v_i) / (c + 1)
                else:
                    updated = 0.95 * cl["centroid"] + 0.05 * v_i
                cl["centroid"] = updated / max(float(np.linalg.norm(updated)), 1e-8)
            cl["count"] += 1
        pred.append(best_cid)

    return pred


def score_timeline_predictions(truth_issues: list[Any], pred_cids: list[int]) -> dict[str, Any]:
    """Compute pairwise same-issue P/R/F1, noise false-attach rate, and ARI on assigned events."""
    n = len(truth_issues)
    tp = fp = fn = 0
    for i in range(n):
        ti = truth_issues[i]
        pi = pred_cids[i]
        for j in range(i + 1, n):
            tj = truth_issues[j]
            same_true = (ti is not None) and (tj is not None) and (ti == tj)
            same_pred = (pi == pred_cids[j])
            if same_true and same_pred:
                tp += 1
            elif (not same_true) and same_pred:
                # Only count false merge if at least one event is a real issue event
                if ti is not None or tj is not None:
                    fp += 1
            elif same_true and (not same_pred):
                fn += 1

    # Noise events attached to a cluster that also holds at least one real issue event
    issue_clusters = {pred_cids[i] for i in range(n) if truth_issues[i] is not None}
    noise_idxs = [i for i in range(n) if truth_issues[i] is None]
    noise_attached = sum(1 for i in noise_idxs if pred_cids[i] in issue_clusters)

    # ARI strictly on ground-truth assigned events (when >= 1 assigned)
    assigned_t = [str(truth_issues[i]) for i in range(n) if truth_issues[i] is not None]
    assigned_p = [pred_cids[i] for i in range(n) if truth_issues[i] is not None]
    ari = float(adjusted_rand_score(assigned_t, assigned_p)) if len(assigned_t) >= 2 else None

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "noise_total": len(noise_idxs),
        "noise_attached": noise_attached,
        "assigned_total": len(assigned_t),
        "ari": ari,
    }


def _aggregate_scores(parts: list[dict[str, Any]]) -> dict[str, Any]:
    tp = sum(p["tp"] for p in parts)
    fp = sum(p["fp"] for p in parts)
    fn = sum(p["fn"] for p in parts)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    noise_tot = sum(p["noise_total"] for p in parts)
    noise_att = sum(p["noise_attached"] for p in parts)
    aris = [p["ari"] for p in parts if p["ari"] is not None]
    return {
        "timelines": len(parts),
        "assigned_events": sum(p["assigned_total"] for p in parts),
        "noise_events": noise_tot,
        "pair_precision": round(prec, 4),
        "pair_recall": round(rec, 4),
        "pair_f1": round(f1, 4),
        "noise_attach_rate": round(noise_att / max(noise_tot, 1), 4),
        "mean_ari_assigned": round(float(np.mean(aris)), 4) if aris else 0.0,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def _embed_onnx(bundle_dir: Path, texts: list[str], batch_size: int = 64) -> np.ndarray:
    import onnxruntime as ort
    from tokenizers import Tokenizer
    from log_preprocessor import LogPreprocessor

    onnx_path = bundle_dir if bundle_dir.is_file() else bundle_dir / "model-gather-i8.onnx"
    tdir = bundle_dir.parent if bundle_dir.is_file() else bundle_dir
    tok = Tokenizer.from_file(str(tdir / "tokenizer.json"))
    tok.no_padding()
    tok.no_truncation()
    pp = LogPreprocessor()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])
    in_names = {i.name for i in sess.get_inputs()}

    out: list[np.ndarray] = []
    for i in range(0, len(texts), batch_size):
        seqs = [pp.encode_and_truncate(t, tok) for t in texts[i : i + batch_size]]
        ml = max(len(s) for s in seqs)
        ids = np.zeros((len(seqs), ml), dtype=np.int64)
        mask = np.zeros((len(seqs), ml), dtype=np.int64)
        for r, s in enumerate(seqs):
            ids[r, : len(s)] = s
            mask[r, : len(s)] = 1
        feed = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in in_names:
            feed["token_type_ids"] = np.zeros_like(ids)
        emb = sess.run(["issue_emb"], feed)[0].astype(np.float32)
        out.append(emb)
    return np.concatenate(out, axis=0) if out else np.zeros((0, 128), dtype=np.float32)


def evaluate_timelines(
    timelines_path: Path,
    *,
    methods: list[str],
    window_min: float = 15.0,
    sim_threshold: float = 0.45,
    decay_per_min: float = 0.005,
    event_types: set[str] | None = None,
    embedder_dir: Path | None = None,
    sources: set[str] | None = None,
) -> dict[str, Any]:
    raw_tls = [json.loads(l) for l in timelines_path.open(encoding="utf-8") if l.strip()]
    kept_tls: list[dict[str, Any]] = []
    skipped_unassigned = 0
    for tl in raw_tls:
        if sources and tl.get("source") not in sources:
            continue
        evs = [e for e in (tl.get("events") or []) if event_types is None or e.get("type") in event_types]
        if not any(e.get("issue") is not None for e in evs):
            skipped_unassigned += 1
            continue
        kept_tls.append({**tl, "events": evs})

    # Fit shared TF-IDF across all kept event texts once (fast & deterministic)
    all_texts = [str(e.get("text") or "") for tl in kept_tls for e in tl["events"]]
    tfidf_vecs: list[np.ndarray] = []
    emb_vecs: list[np.ndarray] = []
    if any("tfidf" in m for m in methods) and all_texts:
        vec = TfidfVectorizer(max_features=8000, ngram_range=(1, 2), sublinear_tf=True)
        mat = vec.fit_transform(all_texts).toarray().astype(np.float32)
        off = 0
        for tl in kept_tls:
            k = len(tl["events"])
            tfidf_vecs.append(mat[off : off + k])
            off += k
    if embedder_dir is not None and "emb_time" in methods and all_texts:
        mat_e = _embed_onnx(embedder_dir, all_texts)
        off = 0
        for tl in kept_tls:
            k = len(tl["events"])
            emb_vecs.append(mat_e[off : off + k])
            off += k

    window_secs = window_min * 60.0
    results: dict[str, Any] = {}
    for method in methods:
        all_parts: list[dict[str, Any]] = []
        by_src: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for ti, tl in enumerate(kept_tls):
            evs = tl["events"]
            vecs = tfidf_vecs[ti] if "tfidf" in method and tfidf_vecs else (emb_vecs[ti] if method == "emb_time" and emb_vecs else None)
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
        results[method] = {
            "overall": _aggregate_scores(all_parts),
            "by_source": {s: _aggregate_scores(ps) for s, ps in sorted(by_src.items())},
        }

    return {
        "timelines_path": str(timelines_path),
        "timelines_evaluated": len(kept_tls),
        "timelines_skipped_no_issue_labels": skipped_unassigned,
        "settings": {
            "window_min": window_min,
            "sim_threshold": sim_threshold,
            "decay_per_min": decay_per_min,
            "event_types": sorted(event_types) if event_types else None,
        },
        "results": results,
    }


def render_markdown(report: dict[str, Any]) -> str:
    st = report["settings"]
    lines = [
        "# Grouping Evaluation Report",
        "",
        f"- Timelines evaluated: **{report['timelines_evaluated']}** (skipped {report['timelines_skipped_no_issue_labels']} without `issue` labels)",
        f"- Window: `{st['window_min']} min` | `sim_threshold={st['sim_threshold']}` | `decay_per_min={st['decay_per_min']}` | `event_types={st['event_types'] or 'all'}`",
        "",
        "## Overall (micro pairwise over same-issue events vs. noise)",
        "",
        "| Method | Pair P | Pair R | **Pair F1** | Noise Attach ↓ | ARI (assigned) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for method, data in report["results"].items():
        ov = data["overall"]
        lines.append(
            f"| `{method}` | {ov['pair_precision']:.3f} | {ov['pair_recall']:.3f} | **{ov['pair_f1']:.3f}** | "
            f"{ov['noise_attach_rate']*100:.1f}% | {ov['mean_ari_assigned']:.3f} |"
        )
    sources = sorted({s for d in report["results"].values() for s in d["by_source"]})
    for src in sources:
        lines += ["", f"## Source: `{src}`", "", "| Method | n | Assigned | Noise | Pair P | Pair R | **Pair F1** | Noise Attach ↓ | ARI |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for method, data in report["results"].items():
            ov = data["by_source"].get(src)
            if not ov:
                continue
            lines.append(
                f"| `{method}` | {ov['timelines']} | {ov['assigned_events']} | {ov['noise_events']} | "
                f"{ov['pair_precision']:.3f} | {ov['pair_recall']:.3f} | **{ov['pair_f1']:.3f}** | "
                f"{ov['noise_attach_rate']*100:.1f}% | {ov['mean_ari_assigned']:.3f} |"
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate incident grouping strategies on PLAN-DATASET.md timelines.")
    p.add_argument("--timelines", required=True, help="Path to timelines.jsonl.")
    p.add_argument(
        "--methods",
        default="time_window,host_time,service_time,service_or_dep_time,tfidf_time,hybrid_meta_tfidf",
    )
    p.add_argument("--window-min", type=float, default=15.0)
    p.add_argument("--sim-threshold", type=float, default=0.45)
    p.add_argument("--decay-per-min", type=float, default=0.005)
    p.add_argument("--event-types", default=None, help="Optional comma-separated event types filter (e.g. alert).")
    p.add_argument("--sources", default=None, help="Optional comma-separated source filter.")
    p.add_argument("--embedder", default=None, help="Optional ONNX bundle dir for emb_time.")
    p.add_argument("--out-json", default=None)
    p.add_argument("--out-md", default=None)
    args = p.parse_args()

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    etypes = {t.strip() for t in args.event_types.split(",") if t.strip()} if args.event_types else None
    srcs = {s.strip() for s in args.sources.split(",") if s.strip()} if args.sources else None
    emb_dir = safe_path(args.embedder) if args.embedder else None

    report = evaluate_timelines(
        safe_path(args.timelines),
        methods=methods,
        window_min=args.window_min,
        sim_threshold=args.sim_threshold,
        decay_per_min=args.decay_per_min,
        event_types=etypes,
        embedder_dir=emb_dir,
        sources=srcs,
    )
    md = render_markdown(report)
    print(md)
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
