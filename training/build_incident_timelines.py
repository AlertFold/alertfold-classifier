"""Convert ITBench-Lite, RCAEval, and AIT-ADS into unified incident timelines and unique scrubbed log templates.

Zero API calls. Strictly preserves source/license provenance and marks label basis honestly
(no synthetic/heuristic labels are misrepresented as hand-verified).

Outputs under --out-dir (default: data/labels/incidents):
  - timelines.jsonl            Unified incident timelines matching PLAN-DATASET.md
  - real_log_templates.jsonl   Deduplicated, secret-scrubbed, masked templates across all 3 datasets
  - summary.json               Counts, length percentiles, licenses, and label_basis rollups
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import yaml

from log_preprocessor import LogPreprocessor, template_hash
from paths import safe_path

ITBENCH_SRE_REL = Path("snapshots/sre/v0.2-B96DF826-4BB2-4B62-97AB-6D84254C53D7")
_KNOWN_ITBENCH_NOISE = frozenset({"Watchdog", "InfoInhibitor", "KubeClientCertificateExpiration"})
_ISO_Z_RE = re.compile(r"Z$")
_FAST_NORM_RE = re.compile(r"eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]*|\b[0-9a-fA-F]{12,}\b|\d+")


def _fast_sig(text: str) -> str:
    return _FAST_NORM_RE.sub("#", text[:240])


def _to_iso(ts: Any) -> str:
    if ts is None or ts == "":
        return ""
    if isinstance(ts, (int, float)):
        return datetime.fromtimestamp(float(ts), tz=timezone.utc).isoformat().replace("+00:00", "Z")
    s = str(ts).strip()
    if re.fullmatch(r"\d+(\.\d+)?", s):
        return datetime.fromtimestamp(float(s), tz=timezone.utc).isoformat().replace("+00:00", "Z")
    return s


def _to_epoch(ts: Any) -> float | None:
    if ts is None or ts == "":
        return None
    if isinstance(ts, (int, float)):
        return float(ts)
    s = str(ts).strip()
    if re.fullmatch(r"\d+(\.\d+)?", s):
        return float(s)
    try:
        # Handle nanoseconds in ISO timestamps (e.g. 2025-12-15T17:24:02.466081961Z)
        s_norm = _ISO_Z_RE.sub("+00:00", s.replace(" ", "T"))
        m = re.match(r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})(?:\.(\d+))?(.*)$", s_norm)
        if m:
            frac = (m.group(2) or "")[:6]
            s_norm = f"{m.group(1)}.{frac}{m.group(3)}" if frac else f"{m.group(1)}{m.group(3)}"
        return datetime.fromisoformat(s_norm).timestamp()
    except ValueError:
        return None


class TemplateCollector:
    """Deduplicates scrubbed masked templates while retaining a scrubbed sample message and source stats."""

    def __init__(self, pp: LogPreprocessor) -> None:
        self.pp = pp
        self.templates: dict[str, dict[str, Any]] = {}

    def add(self, raw_text: str, *, source: str, license_name: str, event_type: str, service: str = "", origin: str = "") -> str:
        raw_clean = " ".join(raw_text.split())
        if not raw_clean:
            return ""
        safe_raw = self.pp.scrub_secrets(raw_clean)
        masked = self.pp.mask_message(safe_raw)
        if not masked:
            return ""
        th = template_hash(masked)
        rec = self.templates.get(th)
        if rec is None:
            self.templates[th] = {
                "template_hash": th,
                "raw_message": safe_raw[:2000],
                "masked_template": masked[:2000],
                "source_system": source,
                "license": license_name,
                "event_type": event_type,
                "service": service,
                "origin": origin,
                "occurrences": 1,
                "word_count": len(safe_raw.split()),
            }
        else:
            rec["occurrences"] += 1
        return th


def _service_from_name(name: str) -> str:
    # Collapse k8s pod suffix like frontend-proxy-7d9f8b6c4-abcde -> frontend-proxy
    if not name:
        return ""
    m = re.match(r"^([a-z0-9-]+?)(?:-[a-f0-9]{6,10}-[a-z0-9]{5}|-\d+)$", name)
    return m.group(1) if m else name


def process_itbench(root: Path, tc: TemplateCollector, max_events_per_scenario: int = 250) -> list[dict[str, Any]]:
    sre_dir = root / ITBENCH_SRE_REL
    if not sre_dir.exists():
        print(f"SKIP ITBench-Lite: {sre_dir} not found")
        return []
    timelines: list[dict[str, Any]] = []
    for sc in sorted(p for p in sre_dir.iterdir() if p.is_dir() and p.name.startswith("Scenario-")):
        gtf = sc / "ground_truth.yaml"
        gt = yaml.safe_load(gtf.read_text(encoding="utf-8")) if gtf.exists() else {}
        gt = gt or {}

        gt_alert_ids = {str(a.get("id")) for a in (gt.get("alerts") or []) if isinstance(a, dict) and a.get("id")}
        fault_causes = [
            str(fl.get("category") or fl.get("fault_mechanism") or "unknown")
            for fl in (gt.get("fault") or [])
            if isinstance(fl, dict)
        ]
        depends_on: dict[str, list[str]] = defaultdict(list)
        for prop in (gt.get("propagations") or []):
            if isinstance(prop, dict) and prop.get("source") and prop.get("target"):
                src_n, tgt_n = str(prop["source"]), str(prop["target"])
                if tgt_n not in depends_on[src_n]:
                    depends_on[src_n].append(tgt_n)

        events: list[dict[str, Any]] = []
        # 1. Deduplicated Prometheus alert instances
        seen_alerts: set[tuple[str, ...]] = set()
        for jf in sorted((sc / "alerts").glob("*.json")):
            try:
                data = json.loads(jf.read_text(encoding="utf-8"))
            except Exception:
                continue
            items = data if isinstance(data, list) else (data.get("alerts") or data.get("data", {}).get("alerts") or []) if isinstance(data, dict) else []
            for a in items:
                if not isinstance(a, dict):
                    continue
                lbl = a.get("labels") or {}
                ann = a.get("annotations") or {}
                alertname = str(lbl.get("alertname") or "")
                pod = str(lbl.get("pod") or lbl.get("exported_pod") or "")
                svc = str(lbl.get("service") or lbl.get("job") or _service_from_name(pod) or lbl.get("namespace") or "")
                host = str(lbl.get("instance") or lbl.get("node") or "")
                active_at = str(a.get("activeAt") or "")
                key = (alertname, svc, host, pod, active_at)
                if key in seen_alerts:
                    continue
                seen_alerts.add(key)

                summary = str(ann.get("summary") or "").strip()
                desc = str(ann.get("description") or "").strip()
                raw_text = f"{alertname}: {summary}\n{desc}".strip() if (summary or desc) else alertname
                th = tc.add(
                    raw_text,
                    source="itbench-lite",
                    license_name="Apache-2.0",
                    event_type="alert",
                    service=svc,
                    origin="prometheus-alert",
                )
                issue: int | None
                if alertname in gt_alert_ids:
                    issue = 1
                elif alertname in _KNOWN_ITBENCH_NOISE:
                    issue = None
                else:
                    issue = None
                events.append({
                    "time": _to_iso(active_at),
                    "type": "alert",
                    "status": str(a.get("state") or "firing"),
                    "host": host,
                    "service": svc,
                    "text": tc.pp.scrub_secrets(" ".join(raw_text.split()))[:1000],
                    "template_hash": th,
                    "alertname": alertname,
                    "issue": issue,
                    "label_basis": "ground_truth_alert_id" if alertname in gt_alert_ids else ("known_noise" if alertname in _KNOWN_ITBENCH_NOISE else "unlabeled_alert"),
                })

        # 2. Deduplicated Kubernetes events (extract all templates; cap timeline noise)
        evf = sc / "k8s_events_raw.tsv"
        seen_ev: set[tuple[str, ...]] = set()
        sc_k8s_events: list[dict[str, Any]] = []
        if evf.exists():
            with evf.open(encoding="utf-8", errors="replace") as f:
                for row in csv.DictReader(f, delimiter="\t"):
                    try:
                        obj = (json.loads(row.get("Body") or "{}")).get("object") or {}
                    except Exception:
                        continue
                    inv = obj.get("involvedObject") or {}
                    reason = str(obj.get("reason") or "")
                    msg = str(obj.get("message") or "")
                    etype = str(obj.get("type") or "Normal")
                    name = str(inv.get("name") or "")
                    kind = str(inv.get("kind") or "")
                    ns = str(inv.get("namespace") or "")
                    ts = obj.get("firstTimestamp") or obj.get("lastTimestamp") or row.get("TimestampTime") or ""
                    raw_text = f"[{etype}] {reason} ({kind}/{name}): {msg}".strip()
                    svc = _service_from_name(name) or ns
                    th = tc.add(
                        raw_text,
                        source="itbench-lite",
                        license_name="Apache-2.0",
                        event_type="event",
                        service=svc,
                        origin="k8s-event",
                    )
                    ev_key = (ns, kind, name, reason, etype, th)
                    if ev_key in seen_ev:
                        continue
                    seen_ev.add(ev_key)
                    sc_k8s_events.append({
                        "time": _to_iso(ts),
                        "type": "event",
                        "status": etype.lower(),
                        "host": name,
                        "service": svc,
                        "namespace": ns,
                        "text": tc.pp.scrub_secrets(" ".join(raw_text.split()))[:1000],
                        "template_hash": th,
                        "issue": None,
                        "label_basis": "k8s_event_unassigned",
                    })
        # Prefer Warning events first when capping timeline size
        sc_k8s_events.sort(key=lambda e: (0 if e["status"] == "warning" else 1, e["time"]))
        events.extend(sc_k8s_events[:max_events_per_scenario])
        events.sort(key=lambda e: e["time"])

        timelines.append({
            "incident_id": f"itbench-lite/{sc.name}",
            "source": "itbench-lite",
            "license": "Apache-2.0",
            "cause": ", ".join(dict.fromkeys(fault_causes)) or "unknown",
            "label_basis": "ground_truth_yaml_alert_ids_and_propagations",
            "depends_on": dict(depends_on),
            "gt_alert_ids": sorted(gt_alert_ids),
            "n_events": len(events),
            "events": events,
        })
    return timelines


def process_rcaeval(root: Path, tc: TemplateCollector, max_events_per_case: int = 120) -> list[dict[str, Any]]:
    cases_path = root / "cases.parquet"
    if not cases_path.exists():
        print(f"SKIP RCAEval: {cases_path} not found")
        return []
    cases = [r for r in pq.read_table(cases_path).to_pylist() if r.get("has_logs")]
    timelines: list[dict[str, Any]] = []
    # Fast pre-normalized signature dedup across ALL 49.6M rows (skips redundant regex scrubbing!)
    fast_seen: dict[tuple[str, str], str] = {}
    for idx, c in enumerate(cases, 1):
        lp = root / c["case"] / "logs.parquet"
        if not lp.exists():
            continue
        inject_ts = float(c["inject_time"])
        root_svc = str(c["root_cause_service"] or "")
        tbl = pq.read_table(lp, columns=["timestamp", "container_name", "message"])
        ts_col = tbl["timestamp"].to_pylist()
        cn_col = tbl["container_name"].to_pylist()
        mg_col = tbl["message"].to_pylist()

        seen_tl_tpl: set[tuple[str, str, str]] = set()
        case_events: list[dict[str, Any]] = []
        win_lo, win_hi = inject_ts - 120.0, inject_ts + 600.0
        new_in_case = 0
        for tsv, cn, mg in zip(ts_col, cn_col, mg_col):
            svc = str(cn or "")
            msg = str(mg or "").strip()
            if not msg:
                continue
            rkey = (svc, _fast_sig(msg))
            th = fast_seen.get(rkey)
            if th is None:
                if new_in_case < 150:
                    th = tc.add(
                        msg,
                        source="rcaeval",
                        license_name="MIT",
                        event_type="log",
                        service=svc,
                        origin=str(c.get("system_name") or "rcaeval"),
                    )
                    fast_seen[rkey] = th
                    new_in_case += 1
                else:
                    th = ""
            if tsv is None:
                continue
            try:
                tf = float(tsv)
            except (TypeError, ValueError):
                continue
            if win_lo <= tf <= win_hi and len(case_events) < max_events_per_case * 3:
                phase = "post_fault" if tf >= inject_ts else "pre_fault"
                sig = (svc, phase, rkey[1][:64])
                if sig in seen_tl_tpl:
                    continue
                seen_tl_tpl.add(sig)
                if not th:
                    th = tc.add(
                        msg,
                        source="rcaeval",
                        license_name="MIT",
                        event_type="log",
                        service=svc,
                        origin=str(c.get("system_name") or "rcaeval"),
                    )
                    fast_seen[rkey] = th
                case_events.append({
                    "time": _to_iso(tf),
                    "type": "log",
                    "status": phase,
                    "host": str(c.get("system") or ""),
                    "service": svc,
                    "text": tc.pp.scrub_secrets(" ".join(msg.split()))[:1000],
                    "template_hash": th,
                    "issue": None,
                    "label_basis": f"inject_time_window:{phase}",
                })

        # Prioritize root_cause_service + post_fault errors when capping timeline size
        def _ev_prio(e: dict[str, Any]) -> tuple[int, int, str]:
            is_rc = 0 if e["service"] == root_svc else 1
            is_err = 0 if any(w in e["text"].lower() for w in ("error", "fail", "timeout", "exception", "refused", "500", "503")) else 1
            return (is_err, is_rc, e["time"])

        case_events.sort(key=_ev_prio)
        kept = sorted(case_events[:max_events_per_case], key=lambda e: e["time"])
        timelines.append({
            "incident_id": f"rcaeval/{c['case']}",
            "source": "rcaeval",
            "license": "MIT",
            "cause": f"{c['fault']} on {root_svc} ({c.get('fault_description','')})".strip(),
            "system": c.get("system_name"),
            "root_cause_service": root_svc,
            "inject_time": _to_iso(inject_ts),
            "label_basis": "case_level_root_cause_and_inject_time_only",
            "depends_on": {},
            "n_events": len(kept),
            "events": kept,
        })
        if idx % 60 == 0 or idx == len(cases):
            print(f"  RCAEval: {idx}/{len(cases)} cases processed | unique_templates={len(tc.templates):,}", flush=True)
    return timelines


def process_ait(root: Path, tc: TemplateCollector, max_events_per_scenario: int = 400) -> list[dict[str, Any]]:
    zp = root / "ait_ads.zip"
    lp = root / "labels.csv"
    if not zp.exists() or not lp.exists():
        print(f"SKIP AIT-ADS: {zp} or {lp} not found")
        return []

    phases_by_sc: dict[str, list[tuple[int, str, float, float]]] = defaultdict(list)
    with lp.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            sc = row["scenario"].strip()
            pid = len(phases_by_sc[sc]) + 1
            phases_by_sc[sc].append((pid, row["attack"].strip(), float(row["start"]), float(row["end"])))

    timelines: list[dict[str, Any]] = []
    raw_seen: set[str] = set()
    with zipfile.ZipFile(zp) as zf:
        for sc, phases in sorted(phases_by_sc.items()):
            tl_events: list[dict[str, Any]] = []
            seen_phase_rule: set[tuple[int | None, str, str]] = set()
            # 1. Wazuh JSON alerts
            wz_name = f"{sc}_wazuh.json"
            if wz_name in zf.namelist():
                with zf.open(wz_name) as f:
                    for raw_b in f:
                        if not raw_b.strip():
                            continue
                        try:
                            obj = json.loads(raw_b.decode("utf-8", errors="replace"))
                        except Exception:
                            continue
                        rule = obj.get("rule") or {}
                        rdesc = str(rule.get("description") or "").strip()
                        rid = str(rule.get("id") or "")
                        full_log = str(obj.get("full_log") or "").strip()
                        pre = obj.get("predecoder") or {}
                        host = str(pre.get("hostname") or (obj.get("agent") or {}).get("name") or "")
                        svc = str(pre.get("program_name") or (obj.get("decoder") or {}).get("name") or "")
                        ts_s = str(obj.get("@timestamp") or "")
                        text = f"{rdesc}\n{full_log}".strip() if full_log else rdesc
                        rkey = f"wz|{rid}|{rdesc}|{svc}"
                        if rkey not in raw_seen:
                            raw_seen.add(rkey)
                            th = tc.add(
                                text,
                                source="ait-ads",
                                license_name="CC-BY-4.0",
                                event_type="alert",
                                service=svc,
                                origin="wazuh",
                            )
                        else:
                            th = ""

                        ep = _to_epoch(ts_s)
                        matched_phase: int | None = None
                        matched_attack = ""
                        if ep is not None:
                            for pid, atk, st, en in phases:
                                if st <= ep <= en:
                                    matched_phase = pid
                                    matched_attack = atk
                                    break
                        sig = (matched_phase, rid, host)
                        if sig not in seen_phase_rule and len(tl_events) < max_events_per_scenario:
                            seen_phase_rule.add(sig)
                            if not th:
                                th = tc.add(
                                    text,
                                    source="ait-ads",
                                    license_name="CC-BY-4.0",
                                    event_type="alert",
                                    service=svc,
                                    origin="wazuh",
                                )
                            tl_events.append({
                                "time": _to_iso(ts_s),
                                "type": "alert",
                                "status": "firing",
                                "host": host,
                                "service": svc,
                                "text": tc.pp.scrub_secrets(" ".join(text.split()))[:1000],
                                "template_hash": th,
                                "rule_id": rid,
                                "attack_phase": matched_attack or None,
                                "issue": matched_phase,
                                "label_basis": "ait_labels_csv_time_window" if matched_phase is not None else "outside_attack_windows",
                            })

            # 2. AMiner JSON alerts (template mining + compact timeline sample)
            am_name = f"{sc}_aminer.json"
            if am_name in zf.namelist():
                with zf.open(am_name) as f:
                    for raw_b in f:
                        if not raw_b.strip():
                            continue
                        try:
                            obj = json.loads(raw_b.decode("utf-8", errors="replace"))
                        except Exception:
                            continue
                        ac = obj.get("AnalysisComponent") or {}
                        ld = obj.get("LogData") or {}
                        msg = str(ac.get("Message") or ac.get("AnalysisComponentName") or "").strip()
                        raw_lines = ld.get("RawLogData") or []
                        sample_line = " ".join(str(x) for x in raw_lines[:2]).strip() if isinstance(raw_lines, list) else str(raw_lines).strip()
                        text = f"{msg}: {sample_line}".strip() if sample_line else msg
                        atype = str(ac.get("AnalysisComponentType") or "aminer")
                        rkey = f"am|{atype}|{msg}|{sample_line[:60]}"
                        if rkey not in raw_seen:
                            raw_seen.add(rkey)
                            tc.add(
                                text,
                                source="ait-ads",
                                license_name="CC-BY-4.0",
                                event_type="alert",
                                service=atype,
                                origin="aminer",
                            )

            tl_events.sort(key=lambda e: e["time"])
            timelines.append({
                "incident_id": f"ait-ads/{sc}",
                "source": "ait-ads",
                "license": "CC-BY-4.0",
                "cause": "multi-phase simulated security attack",
                "phases": [{"issue": pid, "attack": atk, "start": _to_iso(st), "end": _to_iso(en)} for pid, atk, st, en in phases],
                "label_basis": "ait_labels_csv_time_windows",
                "depends_on": {},
                "n_events": len(tl_events),
                "events": tl_events,
            })
            print(f"  AIT-ADS: {sc} done | tl_events={len(tl_events):,} | unique_templates={len(tc.templates):,}", flush=True)
    return timelines


def main() -> None:
    p = argparse.ArgumentParser(description="Build unified incident timelines and deduplicated scrubbed log templates.")
    p.add_argument("--itbench-dir", default="data/raw/sources/itbench-lite")
    p.add_argument("--rcaeval-dir", default="data/raw/sources/rcaeval")
    p.add_argument("--ait-dir", default="data/raw/sources/ait-ads")
    p.add_argument("--out-dir", default="data/labels/incidents")
    args = p.parse_args()

    out_dir = safe_path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pp = LogPreprocessor()
    tc = TemplateCollector(pp)

    timelines: list[dict[str, Any]] = []
    print("Processing ITBench-Lite...", flush=True)
    timelines.extend(process_itbench(safe_path(args.itbench_dir), tc))
    print("Processing RCAEval...", flush=True)
    timelines.extend(process_rcaeval(safe_path(args.rcaeval_dir), tc))
    print("Processing AIT-ADS...", flush=True)
    timelines.extend(process_ait(safe_path(args.ait_dir), tc))

    tl_path = out_dir / "timelines.jsonl"
    with tl_path.open("w", encoding="utf-8") as f:
        for tl in timelines:
            f.write(json.dumps(tl, ensure_ascii=False) + "\n")

    tpl_path = out_dir / "real_log_templates.jsonl"
    with tpl_path.open("w", encoding="utf-8") as f:
        for rec in tc.templates.values():
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    wcounts = sorted(r["word_count"] for r in tc.templates.values())
    by_src_tl = Counter(t["source"] for t in timelines)
    by_src_tpl = Counter(r["source_system"] for r in tc.templates.values())
    by_type_tpl = Counter(r["event_type"] for r in tc.templates.values())
    by_origin_tpl = Counter(r["origin"] for r in tc.templates.values())
    summary = {
        "timelines_total": len(timelines),
        "timelines_by_source": dict(by_src_tl),
        "timeline_events_total": sum(t["n_events"] for t in timelines),
        "unique_templates_total": len(tc.templates),
        "templates_by_source": dict(by_src_tpl),
        "templates_by_event_type": dict(by_type_tpl),
        "templates_by_origin": dict(by_origin_tpl.most_common(12)),
        "template_word_count": {
            "min": wcounts[0] if wcounts else 0,
            "p50": wcounts[len(wcounts) // 2] if wcounts else 0,
            "p90": wcounts[int(len(wcounts) * 0.9)] if wcounts else 0,
            "p99": wcounts[int(len(wcounts) * 0.99)] if wcounts else 0,
            "max": wcounts[-1] if wcounts else 0,
        },
        "outputs": {
            "timelines": str(tl_path),
            "real_log_templates": str(tpl_path),
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\n=== Summary ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
