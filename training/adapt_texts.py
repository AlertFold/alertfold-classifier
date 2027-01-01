"""Adapt training/gather.py output (data/texts.jsonl) into scrubbed, hashed LogRecord JSONL."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from log_preprocessor import LogPreprocessor, LogRecord, template_hash
from paths import safe_path


def adapt_row(row: dict[str, Any], pp: LogPreprocessor) -> dict[str, Any]:
    title = str(row.get("title", "")).strip()
    summary = str(row.get("summary", "")).strip()
    raw = f"{title}\n{summary}".strip()
    safe_raw = pp.scrub_secrets(raw)
    masked = pp.mask_message(raw)
    rec = LogRecord(raw_message=safe_raw)
    out: dict[str, Any] = {
        "id": row.get("id") or template_hash(masked),
        "source_system": row.get("source", ""),
        "license": row.get("license", ""),
        "raw_message": rec.raw_message,
        "masked_template": masked,
        "template_hash": template_hash(masked),
        "taken": bool(row.get("taken", True)),
    }
    if row.get("written"):
        out["written"] = row["written"]
        out["split_pin"] = "train"
    if row.get("format"):
        out["format"] = row["format"]
        out["split_pin"] = "train"
    return out


def adapt_file(input_path: Path, output_path: Path, taken_only: bool = False) -> int:
    pp = LogPreprocessor()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    seen: set[str] = set()
    with input_path.open(encoding="utf-8") as src, output_path.open("w", encoding="utf-8") as dst:
        for line in src:
            if not line.strip():
                continue
            row = json.loads(line)
            if taken_only and not row.get("taken", False):
                continue
            out = adapt_row(row, pp)
            if not out["masked_template"] or out["template_hash"] in seen:
                continue
            seen.add(out["template_hash"])
            dst.write(json.dumps(out, ensure_ascii=False) + "\n")
            count += 1
    return count


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="data/texts.jsonl")
    p.add_argument("--output", default="data/templates_unlabeled.jsonl")
    p.add_argument("--taken-only", action="store_true")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()

    if args.self_test:
        pp = LogPreprocessor()
        sample = {
            "id": "abc123",
            "source": "kube-prometheus",
            "license": "Apache-2.0",
            "title": "Pod down on 10.0.0.5:8080",
            "summary": "0/3 replicas ready password=hunter2",
            "taken": True,
        }
        out = adapt_row(sample, pp)
        assert "hunter2" not in out["raw_message"]
        assert "0/<NUM> replicas ready" in out["masked_template"]
        assert out["source_system"] == "kube-prometheus"
        print("adapt_texts self-test OK")
        return

    n = adapt_file(safe_path(args.input), safe_path(args.output), taken_only=args.taken_only)
    print(f"Wrote {n} unique scrubbed templates to {args.output}")


if __name__ == "__main__":
    main()
