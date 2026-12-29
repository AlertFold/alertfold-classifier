"""Leakage-free group-aware Train/Val/Test splitter with hard assertions and pair capping."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from log_preprocessor import LogPreprocessor, template_hash


class _UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        if x not in self.parent:
            self.parent[x] = x
            return x
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def _template_id(row: dict[str, Any], pp: LogPreprocessor) -> str:
    if row.get("template_hash"):
        return str(row["template_hash"])
    return template_hash(pp.mask_message(str(row["raw_message"])))


def _stable_rank(key: str, seed: int) -> str:
    return hashlib.sha256(f"{seed}:{key}".encode("utf-8")).hexdigest()


def split_templates(
    rows: list[dict[str, Any]],
    val_ratio: float = 0.10,
    test_ratio: float = 0.10,
    holdout_services: set[str] | None = None,
    seed: int = 42,
) -> dict[str, list[dict[str, Any]]]:
    """Group by connected components over (source_system, incident_id, template_hash)."""
    pp = LogPreprocessor()
    holdout_services = {pp._clean_tag(s) for s in (holdout_services or set())}
    uf = _UnionFind()

    prepared: list[tuple[dict[str, Any], str, str]] = []
    for row in rows:
        t_id = _template_id(row, pp)
        row_copy = dict(row, template_hash=t_id)
        node = f"t:{t_id}"
        uf.find(node)
        if src_sys := row.get("source_system"):
            uf.union(node, f"src:{src_sys}")
        if inc_id := row.get("incident_id"):
            uf.union(node, f"inc:{inc_id}")
        svc = pp._clean_tag(row.get("service"))
        prepared.append((row_copy, node, svc))

    groups: dict[str, list[tuple[dict[str, Any], str]]] = defaultdict(list)
    for row_copy, node, svc in prepared:
        groups[uf.find(node)].append((row_copy, svc))

    splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    remaining: list[tuple[str, list[tuple[dict[str, Any], str]]]] = []

    for root, items in sorted(groups.items(), key=lambda kv: _stable_rank(kv[0], seed)):
        services = {svc for _, svc in items}
        if holdout_services and (services & holdout_services):
            splits["test"].extend(r for r, _ in items)
        else:
            remaining.append((root, items))

    total = max(len(rows), 1)
    target_test = int(round(total * test_ratio))
    target_val = int(round(total * val_ratio))

    for _, items in remaining:
        if len(splits["test"]) < target_test:
            splits["test"].extend(r for r, _ in items)
        elif len(splits["val"]) < target_val:
            splits["val"].extend(r for r, _ in items)
        else:
            splits["train"].extend(r for r, _ in items)

    assert_zero_leakage(splits)
    return splits


def assert_zero_leakage(splits: dict[str, list[dict[str, Any]]]) -> None:
    """Hard assertions guaranteeing zero template or incident overlap across splits."""
    t_sets = {name: {r["template_hash"] for r in rows} for name, rows in splits.items()}
    assert len(t_sets["train"] & t_sets["val"]) == 0, "Template leak between train and val"
    assert len(t_sets["train"] & t_sets["test"]) == 0, "Template leak between train and test"
    assert len(t_sets["val"] & t_sets["test"]) == 0, "Template leak between val and test"

    i_sets = {
        name: {str(r["incident_id"]) for r in rows if r.get("incident_id") is not None}
        for name, rows in splits.items()
    }
    assert len(i_sets["train"] & i_sets["val"]) == 0, "Incident leak between train and val"
    assert len(i_sets["train"] & i_sets["test"]) == 0, "Incident leak between train and test"
    assert len(i_sets["val"] & i_sets["test"]) == 0, "Incident leak between val and test"


def split_and_cap_pairs(
    pairs: list[dict[str, Any]],
    template_to_split: dict[str, str],
    max_pairs_per_template: int = 8,
    seed: int = 42,
) -> dict[str, list[dict[str, Any]]]:
    """Assign each pair only if both endpoints belong to the same split; cap degree per template."""
    pp = LogPreprocessor()
    rng = random.Random(seed)
    shuffled = list(pairs)
    rng.shuffle(shuffled)

    out: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    degree: dict[str, Counter[str]] = {k: Counter() for k in out}
    dropped_cross_split = 0
    dropped_cap = 0

    for pair in shuffled:
        ta = _template_id(pair["a"], pp)
        tb = _template_id(pair["b"], pp)
        sa = template_to_split.get(ta)
        sb = template_to_split.get(tb)
        if not sa or sa != sb:
            dropped_cross_split += 1
            continue
        if (
            degree[sa][ta] >= max_pairs_per_template
            or degree[sa][tb] >= max_pairs_per_template
        ):
            dropped_cap += 1
            continue
        degree[sa][ta] += 1
        degree[sa][tb] += 1
        out[sa].append(pair)

    print(
        f"Pairs kept: train={len(out['train'])}, val={len(out['val'])}, test={len(out['test'])} "
        f"(dropped cross-split={dropped_cross_split}, capped={dropped_cap})"
    )
    return out


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--templates", default="data/templates.jsonl")
    p.add_argument("--pairs", default=None)
    p.add_argument("--out-dir", default="data")
    p.add_argument("--val-ratio", type=float, default=0.10)
    p.add_argument("--test-ratio", type=float, default=0.10)
    p.add_argument("--holdout-services", default="", help="Comma-separated services held out for test.")
    p.add_argument("--max-pairs-per-template", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--check-only", action="store_true")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()

    if args.self_test:
        verbs = ["timeout", "deadlock", "oomkill", "refused", "corruption", "eviction", "stall", "panic"]
        nouns = ["pool", "index", "replica", "socket", "volume", "lease", "shard", "worker"]
        dummy = [
            {
                "raw_message": f"{verbs[i % len(verbs)]} in {nouns[(i // 2) % len(nouns)]} subsystem alpha-{chr(97 + i % 26)}-{chr(97 + (i // 3) % 26)}",
                "service": f"svc-{i % 5}",
                "incident_id": f"inc-{i // 2}",
            }
            for i in range(40)
        ]
        sp = split_templates(dummy, val_ratio=0.2, test_ratio=0.2, holdout_services={"svc-4"}, seed=42)
        assert all(len(v) > 0 for v in sp.values()), f"Expected non-empty splits, got { {k: len(v) for k, v in sp.items()} }"
        t2s = {r["template_hash"]: name for name, rows in sp.items() for r in rows}
        dummy_pairs = [
            {"a": dummy[i], "b": dummy[j], "score": 0.75}
            for i in range(len(dummy))
            for j in range(i + 1, min(i + 12, len(dummy)))
        ]
        ps = split_and_cap_pairs(dummy_pairs, t2s, max_pairs_per_template=8, seed=42)
        counts: Counter[str] = Counter()
        pp = LogPreprocessor()
        for rows in ps.values():
            for pr in rows:
                counts[_template_id(pr["a"], pp)] += 1
                counts[_template_id(pr["b"], pp)] += 1
        assert max(counts.values(), default=0) <= 8
        print(f"split_dataset self-test OK: templates={ {k: len(v) for k, v in sp.items()} }")
        return

    out = Path(args.out_dir)
    if args.check_only:
        splits = {name: _load_jsonl(out / f"{name}_templates.jsonl") for name in ("train", "val", "test")}
        assert_zero_leakage(splits)
        print(f"Zero leakage verified: { {k: len(v) for k, v in splits.items()} }")
        return

    holdout = {s.strip() for s in args.holdout_services.split(",") if s.strip()}
    rows = _load_jsonl(Path(args.templates))
    splits = split_templates(rows, args.val_ratio, args.test_ratio, holdout, args.seed)
    for name, srows in splits.items():
        _write_jsonl(out / f"{name}_templates.jsonl", srows)
    print(f"Wrote splits: { {k: len(v) for k, v in splits.items()} }")

    if args.pairs and Path(args.pairs).exists():
        t2s = {r["template_hash"]: name for name, srows in splits.items() for r in srows}
        pair_splits = split_and_cap_pairs(
            _load_jsonl(Path(args.pairs)), t2s, args.max_pairs_per_template, args.seed
        )
        for name, prows in pair_splits.items():
            _write_jsonl(out / f"{name}_pairs.jsonl", prows)


if __name__ == "__main__":
    main()
