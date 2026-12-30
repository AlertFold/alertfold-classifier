"""What must never train a model: the sources with use = "test" in data/sources.toml, and the alerts of data/heldout.jsonl."""

from __future__ import annotations

import json
import tomllib
from collections import Counter
from functools import cache
from pathlib import Path
from typing import Any

from adapt_texts import adapt_row
from log_preprocessor import LogPreprocessor, template_hash
from paths import ROOT

_PP = LogPreprocessor()
Rows = list[dict[str, Any]]


@cache
def test_sources() -> frozenset[str]:
    listed = tomllib.loads((Path(ROOT) / "data/sources.toml").read_text(encoding="utf-8"))
    return frozenset(s["name"].lower() for part in ("repository", "dataset") for s in listed.get(part, []) if s["use"] == "test")


@cache
def heldout_hashes() -> frozenset[str]:
    lines = (Path(ROOT) / "data/heldout.jsonl").read_text(encoding="utf-8").splitlines()
    return frozenset(adapt_row(json.loads(line), _PP)["template_hash"] for line in lines if line.strip())


def _hash(row: dict[str, Any]) -> str:
    return str(row.get("template_hash") or template_hash(_PP.mask_message(row["raw_message"])))


def is_test_only(row: dict[str, Any]) -> bool:
    source = str(row.get("source_system") or row.get("source") or "").strip().lower()
    return source in test_sources() or _hash(row) in heldout_hashes()


def _sides(pair: dict[str, Any]) -> set[str]:
    return {
        str(pair.get(f"template_hash_{side}") or _hash(pair[side] if isinstance(pair[side], dict) else {"raw_message": pair[side]}))
        for side in ("a", "b")
    }


def leave_out(
    splits: dict[str, Rows], pairs: dict[str, dict[str, Rows]], known: Rows | None = None
) -> tuple[dict[str, Rows], dict[str, dict[str, Rows]], Counter[str]]:
    """The splits and pairs without what is only to test. `known` has more templates, to find the pairs made from them."""
    gone = set(heldout_hashes())
    gone |= {_hash(r) for rows in (*splits.values(), known or []) for r in rows if is_test_only(r)}
    left_out: Counter[str] = Counter()

    def keep(name: str, rows: Rows, inside: Any) -> Rows:
        kept = [r for r in rows if not inside(r)]
        if len(kept) < len(rows):
            left_out[name] += len(rows) - len(kept)
        return kept

    clean = {split: keep("templates", rows, lambda r: _hash(r) in gone) for split, rows in splits.items()}
    clean_pairs = {
        key: {split: keep(key, rows, lambda p: is_test_only_pair(p, gone)) for split, rows in by_split.items()}
        for key, by_split in pairs.items()
    }
    return clean, clean_pairs, left_out


def is_test_only_pair(pair: dict[str, Any], gone: set[str] | frozenset[str]) -> bool:
    return str(pair.get("source_system") or "").strip().lower() in test_sources() or bool(_sides(pair) & gone)
