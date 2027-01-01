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
_SEG_SPLIT_RE = re.compile(r"[^a-z0-9]+")
_K8S_NODE_SUFFIX_RE = re.compile(
    r"-(?:pod|service|deployment|replicaset|statefulset|daemonset|namespace|endpoint|endpoints|config|configmap|secret|ingress|job|cronjob)(?:-\d+)?$"
)
_GENERIC_K8S_WORDS = frozenset({
    "pod", "service", "deployment", "replicaset", "statefulset", "daemonset",
    "namespace", "endpoint", "endpoints", "config", "configmap", "secret",
    "ingress", "job", "cronjob", "default", "kube", "system",
})


def _strip_k8s_suffix(name: str) -> str:
    s = name.strip().lower()
    prev = None
    while s != prev:
        prev = s
        s = _K8S_NODE_SUFFIX_RE.sub("", s)
    return s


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


def _tokens_of(name: str) -> tuple[str, ...]:
    return tuple(t for t in _SEG_SPLIT_RE.split(name.strip().lower()) if t)


def _segment_match(short: str, long: str) -> bool:
    """True when `short` equals `long` or appears as a whole delimiter-separated span in `long`.

    Prevents false positives like 'ad' matching 'load-generator', 'su' matching 'sudo',
    or generic K8s words like 'service' matching 'ad-service-1'.
    """
    if short == long:
        return True
    ts = _tokens_of(short)
    tl = _tokens_of(long)
    if not ts or not tl or len(ts) > len(tl):
        return False
    if len(ts) == 1 and ts[0] in _GENERIC_K8S_WORDS:
        return False
    k = len(ts)
    return any(tl[i : i + k] == ts for i in range(len(tl) - k + 1))


def _service_match(a: str, b: str, edges: set[tuple[str, str]]) -> bool:
    sa, sb = a.strip().lower(), b.strip().lower()
    if not sa or not sb:
        return False
    if sa == sb:
        return True
    if _segment_match(sa, sb) or _segment_match(sb, sa):
        return True
    if (sa, sb) in edges:
        return True
    # Match ITBench-style group IDs like "frontend-proxy-service-1" against "frontend-proxy"
    # after stripping K8s kind+index suffixes (avoiding namespace-wide false matches).
    for ea, eb in edges:
        # Namespace containment edges link every resource in a namespace and aren't service dependencies.
        if "-namespace" in ea or "-namespace" in eb:
            continue
        ea_s, eb_s = _strip_k8s_suffix(ea), _strip_k8s_suffix(eb)
        if not ea_s or not eb_s or ea_s == eb_s:
            continue
        if (sa == ea_s and sb == eb_s) or (sb == ea_s and sa == eb_s):
            return True
    return False


def _dense_to_sparse_rows(mat: np.ndarray) -> list[dict[int, float]]:
    norms = np.linalg.norm(mat, axis=-1, keepdims=True)
    normed = mat / np.clip(norms, 1e-8, None)
    rows: list[dict[int, float]] = []
    for i in range(normed.shape[0]):
        row = normed[i]
        nz = np.flatnonzero(row)
        rows.append({int(j): float(row[j]) for j in nz})
    return rows


def _csr_to_sparse_rows(mat: Any) -> list[dict[int, float]]:
    """Convert an L2-normalized scipy CSR matrix into compact sparse dicts."""
    mat = mat.tocsr()
    rows: list[dict[int, float]] = []
    indptr, indices, data = mat.indptr, mat.indices, mat.data
    for i in range(mat.shape[0]):
        start, end = int(indptr[i]), int(indptr[i + 1])
        if start == end:
            rows.append({})
            continue
        vals = data[start:end]
        norm = float(np.linalg.norm(vals))
        scale = 1.0 / max(norm, 1e-8)
        rows.append({int(indices[k]): float(data[k] * scale) for k in range(start, end)})
    return rows


def _sparse_dot(a: dict[int, float], b: dict[int, float]) -> float:
    if len(a) > len(b):
        a, b = b, a
    return sum(v * b[k] for k, v in a.items() if k in b)


def _update_sparse_centroid(centroid: dict[int, float], vec: dict[int, float], count: int) -> dict[int, float]:
    if count < 20:
        w_old = count / (count + 1.0)
        w_new = 1.0 / (count + 1.0)
    else:
        w_old, w_new = 0.95, 0.05
    merged: dict[int, float] = {}
    for k, v in centroid.items():
        merged[k] = v * w_old
    for k, v in vec.items():
        merged[k] = merged.get(k, 0.0) + v * w_new
    norm = math.sqrt(sum(v * v for v in merged.values()))
    if norm <= 1e-8:
        return {}
    inv = 1.0 / norm
    return {k: v * inv for k, v in merged.items() if abs(v * inv) >= 1e-6}


def _cluster_events(
    events: list[dict[str, Any]],
    *,
    method: str,
    window_secs: float,
    depends_on: dict[str, Any],
    sim_threshold: float,
    decay_per_min: float,
    max_duration_secs: float = 0.0,
    vectors: np.ndarray | list[dict[int, float]] | None = None,
) -> list[int]:
    """Online single-pass clustering returning one integer cluster ID per event (aligned to input order)."""
    n = len(events)
    if n == 0:
        return []
    edges = _norm_edges(depends_on)
    raw_times = [_parse_ts(e.get("time")) for e in events]

    # Sort stably by timestamp so out-of-order timelines still cluster chronologically.
    order = sorted(range(n), key=lambda idx: (raw_times[idx] is None, raw_times[idx] or 0.0, idx))

    sparse_vecs: list[dict[int, float]] | None = None
    if vectors is not None and len(vectors) == n:
        if isinstance(vectors, list):
            sparse_vecs = vectors
        else:
            sparse_vecs = _dense_to_sparse_rows(vectors)

    clusters: list[dict[str, Any]] = []
    pred: list[int] = [-1] * n

    for i in order:
        ev = events[i]
        t_i = raw_times[i]
        h_i = str(ev.get("host") or "").strip().lower()
        s_i = str(ev.get("service") or "").strip().lower()
        v_i = sparse_vecs[i] if sparse_vecs is not None else None

        best_cid = -1
        best_score = -1e9

        for cid, cl in enumerate(clusters):
            t_last = cl["last_t"]
            if t_i is not None and t_last is not None:
                dt = abs(t_i - t_last)
                if dt > window_secs:
                    continue
                if max_duration_secs > 0.0 and cl["first_t"] is not None and (t_i - cl["first_t"]) > max_duration_secs:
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
                    sim = _sparse_dot(v_i, cl["centroid"])
                    score = sim - decay_per_min * dt_min
                    ok = score >= sim_threshold
            elif method in ("hybrid_meta_tfidf", "hybrid_meta_emb"):
                sim = _sparse_dot(v_i, cl["centroid"]) if (v_i is not None and cl["centroid"] is not None) else 0.0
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
                "first_t": t_i,
                "last_t": t_i,
                "hosts": {h_i} if h_i else set(),
                "services": {s_i} if s_i else set(),
                "count": 1,
                "vec_count": 1 if (v_i is not None and len(v_i) > 0) else 0,
                "centroid": dict(v_i) if (v_i is not None and len(v_i) > 0) else ({} if v_i is not None else None),
            })
        else:
            cl = clusters[best_cid]
            if t_i is not None:
                if cl["first_t"] is None or t_i < cl["first_t"]:
                    cl["first_t"] = t_i
                if cl["last_t"] is None or t_i > cl["last_t"]:
                    cl["last_t"] = t_i
            if h_i:
                cl["hosts"].add(h_i)
            if s_i:
                cl["services"].add(s_i)
            if v_i is not None and len(v_i) > 0 and cl["centroid"] is not None:
                if cl["vec_count"] == 0:
                    cl["centroid"] = dict(v_i)
                else:
                    cl["centroid"] = _update_sparse_centroid(cl["centroid"], v_i, cl["vec_count"])
                cl["vec_count"] += 1
            cl["count"] += 1
        pred[i] = best_cid

    return pred


def _comb2(k: int) -> int:
    return k * (k - 1) // 2 if k >= 2 else 0


def score_timeline_predictions(truth_issues: list[Any], pred_cids: list[int]) -> dict[str, Any]:
    """Compute exact O(n) pairwise same-issue P/R/F1, noise false-attach rate, and multi-issue ARI."""
    n = len(truth_issues)
    issue_counts: Counter[Any] = Counter()
    pair_counts: Counter[tuple[Any, int]] = Counter()
    cluster_assigned: Counter[int] = Counter()
    cluster_noise: Counter[int] = Counter()
    assigned_t: list[str] = []
    assigned_p: list[int] = []

    for i in range(n):
        ti = truth_issues[i]
        pi = pred_cids[i]
        if ti is None:
            cluster_noise[pi] += 1
        else:
            issue_counts[ti] += 1
            pair_counts[(ti, pi)] += 1
            cluster_assigned[pi] += 1
            assigned_t.append(str(ti))
            assigned_p.append(pi)

    total_same_true = sum(_comb2(k) for k in issue_counts.values())
    tp_by_cluster: Counter[int] = Counter()
    for (_ti, cid), k in pair_counts.items():
        tp_by_cluster[cid] += _comb2(k)
    tp = sum(tp_by_cluster.values())
    fn = total_same_true - tp

    # False merges: (assigned, assigned) with different truth issue OR (assigned, noise) in the same cluster.
    fp = 0
    for cid, ca in cluster_assigned.items():
        cn = cluster_noise.get(cid, 0)
        fp += (_comb2(ca) - tp_by_cluster.get(cid, 0)) + (ca * cn)

    noise_total = sum(cluster_noise.values())
    noise_attached = sum(cn for cid, cn in cluster_noise.items() if cid in cluster_assigned)

    # ARI is only meaningful when >= 2 distinct ground-truth issues exist; a single-issue timeline
    # gives ARI=1.0 for putting everything (including noise) in one giant cluster.
    unique_issues = len(issue_counts)
    ari = float(adjusted_rand_score(assigned_t, assigned_p)) if unique_issues >= 2 else None

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "noise_total": noise_total,
        "noise_attached": noise_attached,
        "assigned_total": len(assigned_t),
        "unique_issues": unique_issues,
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
        "multi_issue_timelines": len(aris),
        "unique_issues": sum(p.get("unique_issues", 0) for p in parts),
        "assigned_events": sum(p["assigned_total"] for p in parts),
        "noise_events": noise_tot,
        "pair_precision": round(prec, 4),
        "pair_recall": round(rec, 4),
        "pair_f1": round(f1, 4),
        "noise_attach_rate": round(noise_att / max(noise_tot, 1), 4),
        "mean_ari_multi_issue": round(float(np.mean(aris)), 4) if aris else None,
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
        seqs = [pp.smart_tokenize(t, tok)["input_ids"] for t in texts[i : i + batch_size]]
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
    max_duration_min: float = 0.0,
    sim_threshold: float = 0.45,
    decay_per_min: float = 0.005,
    event_types: set[str] | None = None,
    embedder_dir: Path | None = None,
    sources: set[str] | None = None,
) -> dict[str, Any]:
    with timelines_path.open(encoding="utf-8") as f:
        raw_tls = [json.loads(l) for l in f if l.strip()]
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

    needs_emb = any(m in ("emb_time", "hybrid_meta_emb") for m in methods)
    if needs_emb and embedder_dir is None:
        raise ValueError("--embedder is required when evaluating emb_time or hybrid_meta_emb")

    # Track per-source metadata coverage so 0.000 host_time or unused depends_on is immediately visible.
    meta_coverage: dict[str, dict[str, Any]] = {}
    by_src_tls: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for tl in kept_tls:
        by_src_tls[str(tl.get("source") or "unknown")].append(tl)
    for src, tls in sorted(by_src_tls.items()):
        assigned = [e for tl in tls for e in tl["events"] if e.get("issue") is not None]
        n_a = max(len(assigned), 1)
        meta_coverage[src] = {
            "timelines": len(tls),
            "multi_issue_timelines": sum(
                1 for tl in tls if len({e.get("issue") for e in tl["events"] if e.get("issue") is not None}) >= 2
            ),
            "depends_on_timelines": sum(1 for tl in tls if tl.get("depends_on")),
            "assigned_host_pct": round(sum(1 for e in assigned if e.get("host")) / n_a, 4),
            "assigned_service_pct": round(sum(1 for e in assigned if e.get("service")) / n_a, 4),
        }

    # Fit shared sparse TF-IDF across kept event texts once (zero dense OOM risk).
    all_texts = [str(e.get("text") or "") for tl in kept_tls for e in tl["events"]]
    tfidf_vecs: list[list[dict[int, float]]] = []
    emb_vecs: list[np.ndarray] = []
    if any("tfidf" in m for m in methods) and all_texts:
        try:
            vec = TfidfVectorizer(max_features=8000, ngram_range=(1, 2), sublinear_tf=True)
            sparse_rows = _csr_to_sparse_rows(vec.fit_transform(all_texts))
        except ValueError:
            # Empty vocabulary (e.g. punctuation-only texts) degrades gracefully to zero vectors.
            sparse_rows = [{} for _ in all_texts]
        off = 0
        for tl in kept_tls:
            k = len(tl["events"])
            tfidf_vecs.append(sparse_rows[off : off + k])
            off += k
    if embedder_dir is not None and needs_emb and all_texts:
        mat_e = _embed_onnx(embedder_dir, all_texts)
        off = 0
        for tl in kept_tls:
            k = len(tl["events"])
            emb_vecs.append(mat_e[off : off + k])
            off += k

    window_secs = window_min * 60.0
    max_duration_secs = max_duration_min * 60.0
    results: dict[str, Any] = {}
    for method in methods:
        all_parts: list[dict[str, Any]] = []
        by_src: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for ti, tl in enumerate(kept_tls):
            evs = tl["events"]
            if "tfidf" in method and tfidf_vecs:
                vecs: np.ndarray | list[dict[int, float]] | None = tfidf_vecs[ti]
            elif method in ("emb_time", "hybrid_meta_emb") and emb_vecs:
                vecs = emb_vecs[ti]
            else:
                vecs = None
            pred = _cluster_events(
                evs,
                method=method,
                window_secs=window_secs,
                depends_on=tl.get("depends_on") or {},
                sim_threshold=sim_threshold,
                decay_per_min=decay_per_min,
                max_duration_secs=max_duration_secs,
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
        "meta_coverage": meta_coverage,
        "settings": {
            "window_min": window_min,
            "max_duration_min": max_duration_min,
            "sim_threshold": sim_threshold,
            "decay_per_min": decay_per_min,
            "event_types": sorted(event_types) if event_types else None,
        },
        "results": results,
    }


def _fmt_ari(val: float | None) -> str:
    return f"{val:.3f}" if val is not None else "n/a"


def render_markdown(report: dict[str, Any]) -> str:
    st = report["settings"]
    lines = [
        "# Grouping Evaluation Report",
        "",
        f"- Timelines evaluated: **{report['timelines_evaluated']}** (skipped {report['timelines_skipped_no_issue_labels']} without `issue` labels)",
        f"- Window: `{st['window_min']} min` sliding gap (`max_duration_min={st.get('max_duration_min', 0.0)}`) | `sim_threshold={st['sim_threshold']}` | `decay_per_min={st['decay_per_min']}` | `event_types={st['event_types'] or 'all'}`",
        "- `ARI (multi-issue)` is computed only on timelines with `>= 2` distinct ground-truth issues (`n/a` when all scenarios have 1 issue + noise).",
        "",
        "## Overall (micro pairwise over same-issue events vs. noise)",
        "",
        "| Method | Pair P | Pair R | **Pair F1** | Noise Attach ↓ | ARI (multi-issue) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for method, data in report["results"].items():
        ov = data["overall"]
        lines.append(
            f"| `{method}` | {ov['pair_precision']:.3f} | {ov['pair_recall']:.3f} | **{ov['pair_f1']:.3f}** | "
            f"{ov['noise_attach_rate']*100:.1f}% | {_fmt_ari(ov['mean_ari_multi_issue'])} |"
        )
    sources = sorted({s for d in report["results"].values() for s in d["by_source"]})
    for src in sources:
        mc = (report.get("meta_coverage") or {}).get(src)
        cov_line = ""
        if mc:
            cov_line = (
                f"- Metadata coverage: `host={mc['assigned_host_pct']*100:.1f}%`, "
                f"`service={mc['assigned_service_pct']*100:.1f}%`, "
                f"`multi_issue={mc['multi_issue_timelines']}/{mc['timelines']}`, "
                f"`depends_on={mc['depends_on_timelines']}/{mc['timelines']}`"
            )
        lines += ["", f"## Source: `{src}`", ""]
        if cov_line:
            lines += [cov_line, ""]
        lines += ["| Method | n | Assigned | Noise | Pair P | Pair R | **Pair F1** | Noise Attach ↓ | ARI (multi) |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for method, data in report["results"].items():
            ov = data["by_source"].get(src)
            if not ov:
                continue
            lines.append(
                f"| `{method}` | {ov['timelines']} | {ov['assigned_events']} | {ov['noise_events']} | "
                f"{ov['pair_precision']:.3f} | {ov['pair_recall']:.3f} | **{ov['pair_f1']:.3f}** | "
                f"{ov['noise_attach_rate']*100:.1f}% | {_fmt_ari(ov['mean_ari_multi_issue'])} |"
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate incident grouping strategies on PLAN-DATASET.md timelines.")
    p.add_argument("--timelines", required=True, help="Path to timelines.jsonl.")
    p.add_argument(
        "--methods",
        default="time_window,host_time,service_time,service_or_dep_time,tfidf_time,hybrid_meta_tfidf",
    )
    p.add_argument("--window-min", type=float, default=15.0, help="Sliding max gap between consecutive events in a cluster.")
    p.add_argument("--max-duration-min", type=float, default=0.0, help="Optional hard cap on cluster duration from first event (0 = disabled).")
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
        max_duration_min=args.max_duration_min,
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
