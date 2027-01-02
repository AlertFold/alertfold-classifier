"""Extract, clean, scrub, and deduplicate rare-kind OSS candidates from data/raw/sources.

Reuses training/raw.py (source metadata/paths), training/gather.py (cleaning, English
filtering, heldout leakage check, template-shape dedup), and training/log_preprocessor.py
(secret scrubbing, masking, exact template hashing).

Writes strictly novel candidates (zero overlap with heldout.jsonl, existing texts.jsonl,
and v4_classify_maj3of5.jsonl) into data/labels/v5_rare_candidates.jsonl.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Iterator

import yaml

from gather import (
    LOADER,
    clean,
    english,
    files,
    prometheus,
    python_text,
    same,
    tested,
    unfilled,
)
from log_preprocessor import LogPreprocessor, template_hash
from raw import SOURCES, place

DEFAULT_CAPS: dict[str, int] = {
    "samber/awesome-prometheus-alerts": 800,
    "ceph/ceph": 400,
    "grafana/loki": 200,
    "travisbgreen/hunting-rules": 300,
    "github/advisory-database": 200,
    "pypa/advisory-database": 200,
    "rustsec/advisory-db": 200,
    "golang/vulndb": 200,
    "patroni/patroni": 250,
}

_SURICATA_MSG_RE = re.compile(r'\bmsg\s*:\s*"([^"]+)"')
_SURICATA_CLASS_RE = re.compile(r"\bclasstype\s*:\s*([^;\s]+)")
_PATRONI_LOG_LEVELS = {"warning", "warn", "error", "critical", "exception"}


def _iter_suricata_rules(folder: Path) -> Iterator[tuple[str, str]]:
    for f in files(folder, ".rules"):
        for line in f.read_text(errors="ignore").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            m = _SURICATA_MSG_RE.search(line)
            if not m:
                continue
            msg = m.group(1).strip()
            cm = _SURICATA_CLASS_RE.search(line)
            cls = cm.group(1).replace("-", " ").strip() if cm else ""
            yield msg, cls if cls and cls not in ("misc activity", "unknown", "bad unknown") else ""


def _iter_osv_json(folder: Path) -> Iterator[tuple[str, str]]:
    for f in files(folder, ".json"):
        try:
            data = json.loads(f.read_text(errors="ignore"))
        except Exception:
            continue
        if not isinstance(data, dict):
            continue
        title = str(data.get("summary") or "").strip()
        details = str(data.get("details") or "").strip()
        if not title and details:
            title, details = details[:140], details[140:]
        if title:
            yield title, details


def _iter_osv_yaml(folder: Path) -> Iterator[tuple[str, str]]:
    for f in files(folder, ".yaml", ".yml"):
        try:
            data = yaml.load(f.read_text(errors="ignore"), LOADER)
        except yaml.YAMLError:
            continue
        if not isinstance(data, dict):
            continue
        title = str(data.get("summary") or "").strip()
        details = str(data.get("details") or "").strip()
        if not title and details:
            title, details = details[:140], details[140:]
        if title:
            yield title, details


def _iter_rustsec_md(folder: Path) -> Iterator[tuple[str, str]]:
    for f in files(folder, ".md"):
        if f.name.upper() in ("README.MD", "CONTRIBUTING.MD", "EXAMPLE_ADVISORY.MD"):
            continue
        text = f.read_text(errors="ignore")
        # Strip leading ```toml ... ``` frontmatter block
        parts = re.split(r"^```toml\s*\n.*?\n```\s*\n?", text, maxsplit=1, flags=re.S | re.M)
        body = parts[-1].strip()
        lines = [ln.strip() for ln in body.splitlines() if ln.strip()]
        if not lines:
            continue
        title = lines[0].lstrip("#").strip()
        details = " ".join(ln for ln in lines[1:] if not ln.startswith("#"))
        if title:
            yield title, details


def _iter_patroni_logs(folder: Path) -> Iterator[tuple[str, str]]:
    """Extract all warning/error/critical log calls from Patroni (HA/failover/replication)."""
    for f in files(folder, ".py"):
        if {"tests", "test"} & set(f.relative_to(folder).parts):
            continue
        try:
            tree = ast.parse(f.read_text(errors="ignore"))
        except (SyntaxError, UnicodeDecodeError):
            continue
        for call in ast.walk(tree):
            if (
                isinstance(call, ast.Call)
                and call.args
                and isinstance(call.func, ast.Attribute)
                and call.func.attr in _PATRONI_LOG_LEVELS
                and re.search(r"log", ast.unparse(call.func.value), re.I)
            ):
                text = " ".join(python_text(call.args[0], call.args[1:]).split())
                if len(re.findall(r"[A-Za-z]{3,}", text)) >= 3:
                    yield text, ""


_AWESOME_TRAIL_RE = re.compile(r"\s*(?:\\n|\s)*VALUE\s*=\s*.*?$", re.S)


def _clean_awesome_text(text: str) -> str:
    return _AWESOME_TRAIL_RE.sub("", text).strip()


def _iter_awesome_prom(folder: Path) -> Iterator[tuple[str, str]]:
    """Emit each rule once using summary/description, interleaving across products."""
    by_product: dict[str, list[tuple[str, str]]] = {}
    for f in files(folder, ".yaml", ".yml"):
        prod = f.parent.name if f.parent != folder else f.stem
        try:
            docs = list(yaml.load_all(f.read_text(errors="ignore"), LOADER))
        except yaml.YAMLError:
            continue
        stack = list(docs)
        while stack:
            node = stack.pop()
            if isinstance(node, dict):
                if isinstance(node.get("alert"), str):
                    notes = node.get("annotations") if isinstance(node.get("annotations"), dict) else {}
                    summary = _clean_awesome_text(str(notes.get("summary") or ""))
                    desc = _clean_awesome_text(str(notes.get("description") or notes.get("message") or ""))
                    title = summary or node["alert"]
                    if title:
                        by_product.setdefault(prod, []).append((title, desc if desc != title else ""))
                else:
                    stack.extend(node.values())
            elif isinstance(node, list):
                stack.extend(node)
    # Round-robin across products so capping keeps maximum product diversity
    prods = sorted(by_product)
    idx = 0
    while True:
        emitted = False
        for p in prods:
            items = by_product[p]
            if idx < len(items):
                yield items[idx]
                emitted = True
        if not emitted:
            break
        idx += 1


READERS = {
    "samber/awesome-prometheus-alerts": (_iter_awesome_prom, True),
    "ceph/ceph": (prometheus, True),
    "grafana/loki": (prometheus, True),
    "travisbgreen/hunting-rules": (_iter_suricata_rules, False),
    "github/advisory-database": (_iter_osv_json, False),
    "pypa/advisory-database": (_iter_osv_yaml, False),
    "rustsec/advisory-db": (_iter_rustsec_md, False),
    "golang/vulndb": (_iter_osv_json, False),
    "patroni/patroni": (_iter_patroni_logs, True),
}


def _load_existing_dedup(paths: list[Path]) -> tuple[set[str], set[str]]:
    seen_shapes: set[str] = set()
    seen_hashes: set[str] = set()
    for p in paths:
        if not p.exists():
            continue
        with p.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                th = row.get("template_hash")
                if th:
                    seen_hashes.add(th)
                t = row.get("title") or ""
                s = row.get("summary") or ""
                raw = row.get("raw_message") or ""
                sh = same(t, s) if (t or s) else same(raw, "")
                if sh:
                    seen_shapes.add(sh)
    return seen_shapes, seen_hashes


def _strip_suricata_prefix(text: str) -> str:
    return re.sub(r"^(?:TGI HUNT|ET\s+\w+|SURICATA)\s+", "", text).strip()


def _shorten_details(text: str, max_len: int = 320) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= max_len:
        return text
    cut = text[:max_len]
    dot = cut.rfind(". ")
    return cut[: dot + 1] if dot > 80 else cut.rsplit(" ", 1)[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default="data/labels/v5_rare_candidates.jsonl")
    ap.add_argument("--heldout", default="data/heldout.jsonl")
    ap.add_argument("--existing", nargs="*", default=["data/texts.jsonl", "data/labels/v4_classify_maj3of5.jsonl"])
    args = ap.parse_args()

    held_rows = [json.loads(ln) for ln in Path(args.heldout).read_text(encoding="utf-8").splitlines() if ln.strip()]
    in_test = tested(held_rows)
    seen_shapes, seen_hashes = _load_existing_dedup([Path(p) for p in args.existing])
    pp = LogPreprocessor()

    src_map = {s["name"]: s for s in SOURCES["repository"]}
    out_rows: list[dict] = []
    stats: dict[str, Counter] = {}

    for name, (reader, is_template) in READERS.items():
        src = src_map.get(name)
        if not src:
            print(f"SKIP {name}: not in sources.toml")
            continue
        folder = place(src)
        if not folder.exists():
            print(f"SKIP {name}: not downloaded")
            continue
        c = Counter()
        local_rows: list[dict] = []
        local_shapes: set[str] = set()
        for raw_title, raw_summary in reader(folder):
            c["found"] += 1
            key = f"{name}/{raw_title}/{raw_summary}"
            title = clean(raw_title, key, is_template)
            summary = clean(_shorten_details(raw_summary), key, is_template)
            if name == "travisbgreen/hunting-rules":
                title = _strip_suricata_prefix(title)
            if summary == title:
                summary = ""
            # Also drop raw Go template syntax that fill() didn't clear
            if "{{" in f"{title} {summary}" or "}}" in f"{title} {summary}":
                c["go_tmpl"] += 1
                continue
            whole = f"{title} {summary}".strip()
            words = re.findall(r"[a-z]{3,}", re.sub(r"([a-z])([A-Z])", r"\1 \2", whole).lower())
            if not re.search(r"[^\W\d_]", title):
                c["no_title"] += 1
                continue
            if len(set(words)) < 2:
                c["no_meaning"] += 1
                continue
            if is_template and unfilled(whole):
                c["placeholders"] += 1
                continue
            if in_test(title, summary):
                c["heldout_leak"] += 1
                continue
            if not english(whole):
                c["not_english"] += 1
                continue
            sh = same(title, summary)
            # Collapse repetitive Suricata wallet/extension rules by stripping parenthetical suffix
            if name == "travisbgreen/hunting-rules":
                sh = re.sub(r"\([^)]+\)$", "", title).strip().lower()
            if sh in seen_shapes or sh in local_shapes:
                c["dup_shape"] += 1
                continue
            joined = f"{title}\n{summary}".strip()
            safe_raw = pp.scrub_secrets(joined)
            masked = pp.mask_message(joined)
            th = template_hash(masked)
            if not masked or th in seen_hashes:
                c["dup_hash"] += 1
                continue
            local_shapes.add(sh)
            seen_hashes.add(th)
            seen_shapes.add(sh)
            digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
            local_rows.append(
                {
                    "id": digest,
                    "source_system": name,
                    "license": src["license"],
                    "raw_message": safe_raw,
                    "masked_template": masked,
                    "template_hash": th,
                    "title": title,
                    "summary": summary,
                    "taken": True,
                }
            )
        # Deterministic hash-ordered cap per repo (except round-robin interleaved sources)
        cap = DEFAULT_CAPS.get(name, 250)
        if name != "samber/awesome-prometheus-alerts":
            local_rows.sort(key=lambda r: r["id"])
        kept = local_rows[:cap]
        c["kept_all"] = len(local_rows)
        c["emitted"] = len(kept)
        stats[name] = c
        out_rows.extend(kept)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"{'Source':<36} {'found':>6} {'kept':>6} {'emit':>5} {'leak':>5} {'dup':>6} {'tmpl':>5} {'skip':>5}")
    print("-" * 82)
    for name, c in stats.items():
        dup = c["dup_shape"] + c["dup_hash"]
        tmpl = c["go_tmpl"] + c["placeholders"]
        skip = c["no_title"] + c["no_meaning"] + c["not_english"]
        print(f"{name:<36} {c['found']:>6} {c['kept_all']:>6} {c['emitted']:>5} {c['heldout_leak']:>5} {dup:>6} {tmpl:>5} {skip:>5}")
    print("-" * 82)
    print(f"Total emitted: {len(out_rows)} unique novel templates -> {out_path}")


if __name__ == "__main__":
    main()
