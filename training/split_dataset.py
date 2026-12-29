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


def _text_of(item: str | dict[str, Any]) -> str:
    return item if isinstance(item, str) else str(item["raw_message"])


def _template_id(item: str | dict[str, Any], pp: LogPreprocessor) -> str:
    if isinstance(item, dict) and item.get("template_hash"):
        return str(item["template_hash"])
    return template_hash(pp.mask_message(_text_of(item)))


def _stable_rank(key: str, seed: int) -> str:
    return hashlib.sha256(f"{seed}:{key}".encode("utf-8")).hexdigest()


def split_templates(
    rows: list[dict[str, Any]],
    val_ratio: float = 0.10,
    test_ratio: float = 0.10,
    holdout_services: set[str] | None = None,
    holdout_sources: set[str] | None = None,
    seed: int = 42,
) -> dict[str, list[dict[str, Any]]]:
    """Group by connected components over (incident_id, template_hash) only.

    source_system is never unioned globally (otherwise large sources collapse into one component);
    use holdout_sources/holdout_services explicitly for zero-shot test slices.
    """
    pp = LogPreprocessor()
    holdout_services = {s.strip().lower() for s in (holdout_services or set()) if s.strip()}
    holdout_sources = {s.strip().lower() for s in (holdout_sources or set()) if s.strip()}
    uf = _UnionFind()

    prepared: list[tuple[dict[str, Any], str, str, str]] = []
    for row in rows:
        t_id = _template_id(row, pp)
        row_copy = dict(row, template_hash=t_id)
        node = f"t:{t_id}"
        uf.find(node)
        if inc_id := row.get("incident_id"):
            uf.union(node, f"inc:{inc_id}")
        svc = str(row.get("service", "")).strip().lower()
        src = str(row.get("source_system") or row.get("source") or "").strip().lower()
        prepared.append((row_copy, node, svc, src))

    groups: dict[str, list[tuple[dict[str, Any], str, str]]] = defaultdict(list)
    for row_copy, node, svc, src in prepared:
        groups[uf.find(node)].append((row_copy, svc, src))

    splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    remaining: list[tuple[str, list[tuple[dict[str, Any], str, str]]]] = []

    for root, items in sorted(groups.items(), key=lambda kv: _stable_rank(kv[0], seed)):
        services = {svc for _, svc, _ in items if svc}
        sources = {src for _, _, src in items if src}
        if (holdout_services and (services & holdout_services)) or (
            holdout_sources and (sources & holdout_sources)
        ):
            splits["test"].extend(r for r, _, _ in items)
        else:
            remaining.append((root, items))

    total = max(len(rows), 1)
    target_test = int(round(total * test_ratio))
    target_val = int(round(total * val_ratio))

    for _, items in remaining:
        if len(splits["test"]) < target_test:
            splits["test"].extend(r for r, _, _ in items)
        elif len(splits["val"]) < target_val:
            splits["val"].extend(r for r, _, _ in items)
        else:
            splits["train"].extend(r for r, _, _ in items)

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
    label: str = "pairs",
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
        f"{label} kept: train={len(out['train'])}, val={len(out['val'])}, test={len(out['test'])} "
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


def _encoder_defaults() -> dict[str, Any]:
    try:
        from config import SHARED

        return dict(SHARED.get("encoder", {}))
    except Exception:
        return {}


def main() -> None:
    cfg = _encoder_defaults()
    p = argparse.ArgumentParser()
    p.add_argument("--templates", default="data/templates.jsonl")
    p.add_argument("--dedup-pairs", default=None)
    p.add_argument("--issue-pairs", default=None)
    p.add_argument("--out-dir", default="data")
    p.add_argument("--val-ratio", type=float, default=0.10)
    p.add_argument("--test-ratio", type=float, default=0.10)
    p.add_argument("--holdout-services", default="")
    p.add_argument("--holdout-sources", default="")
    p.add_argument("--max-pairs-per-template", type=int, default=int(cfg.get("max_pairs_per_template", 8)))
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
                "source_system": "prod",
                "service": f"svc-{i % 5}",
                "incident_id": f"inc-{i // 2}",
            }
            for i in range(40)
        ]
        sp = split_templates(dummy, val_ratio=0.2, test_ratio=0.2, holdout_services={"svc-4"}, seed=42)
        assert all(len(v) > 0 for v in sp.values()), f"Expected non-empty splits, got { {k: len(v) for k, v in sp.items()} }"
        t2s = {r["template_hash"]: name for name, rows in sp.items() for r in rows}
        dummy_pairs = [
            {"a": dummy[i]["raw_message"], "b": dummy[j]["raw_message"], "score": 0.75}
            for i in range(len(dummy))
            for j in range(i + 1, min(i + 12, len(dummy)))
        ]
        ps = split_and_cap_pairs(dummy_pairs, t2s, max_pairs_per_template=8, seed=42, label="issue_pairs")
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

    holdout_svc = {s.strip() for s in args.holdout_services.split(",") if s.strip()}
    holdout_src = {s.strip() for s in args.holdout_sources.split(",") if s.strip()}
    rows = _load_jsonl(Path(args.templates))
    splits = split_templates(rows, args.val_ratio, args.test_ratio, holdout_svc, holdout_src, args.seed)
    for name, srows in splits.items():
        _write_jsonl(out / f"{name}_templates.jsonl", srows)
    print(f"Wrote splits: { {k: len(v) for k, v in splits.items()} }")

    t2s = {r["template_hash"]: name for name, srows in splits.items() for r in srows}
    pp = LogPreprocessor()
    pair_data: dict[str, list[dict[str, Any]]] = {}
    for key, fname in (("dedup_pairs", "dedup_pairs.jsonl"), ("issue_pairs", "issue_pairs.jsonl")):
        pair_path = getattr(args, key)
        if pair_path and Path(pair_path).exists():
            pair_data[key] = _load_jsonl(Path(pair_path))

    # Assign pair-only synthetic endpoints (absent from templates) cleanly by (incident_id, template_hash)
    # connected components so synthetic pairs aren't silently dropped as cross-split.
    unindexed: dict[str, dict[str, Any]] = {}
    for prows in pair_data.values():
        for pr in prows:
            inc = pr.get("incident_id")
            if inc and str(inc).startswith("xneg_"):
                inc = None
            for side, hkey in (("a", "template_hash_a"), ("b", "template_hash_b")):
                th = str(pr.get(hkey) or _template_id(pr[side], pp))
                if th not in t2s and th not in unindexed:
                    unindexed[th] = {
                        "raw_message": _text_of(pr[side]),
                        "template_hash": th,
                        "incident_id": inc,
                        "source_system": str(pr.get("source_system", "synth")),
                    }
    if unindexed:
        pair_only_splits = split_templates(
            list(unindexed.values()), args.val_ratio, args.test_ratio, holdout_svc, holdout_src, args.seed
        )
        for sname, prows in pair_only_splits.items():
            for r in prows:
                t2s[r["template_hash"]] = sname
        print(f"Assigned {len(unindexed)} pair-only synthetic templates: { {k: len(v) for k, v in pair_only_splits.items()} }")

    for key, fname in (("dedup_pairs", "dedup_pairs.jsonl"), ("issue_pairs", "issue_pairs.jsonl")):
        if key in pair_data:
            pair_splits = split_and_cap_pairs(
                pair_data[key], t2s, args.max_pairs_per_template, args.seed, label=key
            )
            for name, prows in pair_splits.items():
                _write_jsonl(out / f"{name}_{fname}", prows)


if __name__ == "__main__":
    main()
