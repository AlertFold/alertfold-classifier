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
from only_to_test import leave_out
from paths import safe_path
from taxonomy import sync_row_nature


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


def _endpoint_id(pair: dict[str, Any], side: str, pp: LogPreprocessor) -> str:
    return str(pair.get(f"template_hash_{side}") or _template_id(pair[side], pp))


def _stable_rank(key: str, seed: int) -> str:
    return hashlib.sha256(f"{seed}:{key}".encode("utf-8")).hexdigest()


_SYNTH_TOKENS = ("backfill", "synth", "generated", "gen_")


def is_train_pinned_row(row: dict[str, Any]) -> bool:
    return str(row.get("split_pin") or "").strip().lower() == "train"


def is_synthetic_row(row: dict[str, Any]) -> bool:
    """Detect synthetic backfill rows across canonical schema markers."""
    if row.get("is_synthetic") is True or row.get("synthetic") is True:
        return True
    for key in ("label_source", "synthetic_source"):
        val = str(row.get(key) or "").lower()
        if val and any(tok in val for tok in _SYNTH_TOKENS):
            return True
    return False


def split_templates(
    rows: list[dict[str, Any]],
    val_ratio: float = 0.10,
    test_ratio: float = 0.10,
    holdout_services: set[str] | None = None,
    holdout_sources: set[str] | None = None,
    seed: int = 42,
    pin_synthetic_to_train: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    """Group by connected components over (incident_id, template_hash) only.

    source_system is never unioned globally (otherwise large sources collapse into one component);
    use holdout_sources/holdout_services explicitly for zero-shot test slices.
    A component with a row pinned by split_pin='train' goes to train as a whole.
    When `pin_synthetic_to_train=True`, real rows are split first and all synthetic rows are
    pinned exclusively into `train` (failing fast on any val/test hash or incident collision).
    """
    pp = LogPreprocessor()
    if pin_synthetic_to_train:
        real_rows: list[dict[str, Any]] = []
        synth_rows: list[dict[str, Any]] = []
        for row in rows:
            t_id = _template_id(row, pp)
            rc = dict(row, template_hash=t_id)
            if is_synthetic_row(rc):
                synth_rows.append(rc)
            else:
                real_rows.append(rc)
        splits = split_templates(
            real_rows,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            holdout_services=holdout_services,
            holdout_sources=holdout_sources,
            seed=seed,
            pin_synthetic_to_train=False,
        )
        eval_hashes = {r["template_hash"] for s in ("val", "test") for r in splits[s]}
        eval_incs = {
            str(r["incident_id"])
            for s in ("val", "test")
            for r in splits[s]
            if r.get("incident_id") is not None
        }
        for sr in synth_rows:
            if sr["template_hash"] in eval_hashes:
                raise ValueError(
                    f"Pinned synthetic template collides with val/test template_hash={sr['template_hash']!r}"
                )
            inc = sr.get("incident_id")
            if inc is not None and str(inc) in eval_incs:
                raise ValueError(
                    f"Pinned synthetic template collides with val/test incident_id={inc!r}"
                )
            splits["train"].append(sr)
        assert_zero_leakage(splits)
        return splits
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
            if any(is_train_pinned_row(r) for r, _, _ in items):
                raise ValueError(f"Train-pinned template (split_pin='train') is in a holdout service or source: {root}")
            splits["test"].extend(r for r, _, _ in items)
        elif any(is_train_pinned_row(r) for r, _, _ in items):
            splits["train"].extend(r for r, _, _ in items)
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


def assert_zero_pair_leakage(
    splits: dict[str, list[dict[str, Any]]], pairs: dict[str, dict[str, list[dict[str, Any]]]]
) -> None:
    """The same over the templates and the pairs together."""
    pp = LogPreprocessor()
    seen: dict[str, str] = {}
    for name in ("train", "val", "test"):
        nodes = {f"t:{r['template_hash']}" for r in splits[name]}
        nodes |= {f"inc:{r['incident_id']}" for r in splits[name] if r.get("incident_id")}
        for by_split in pairs.values():
            for pair in by_split[name]:
                nodes |= {f"t:{_endpoint_id(pair, side, pp)}" for side in ("a", "b")}
                if inc := _pair_incident(pair):
                    nodes.add(f"inc:{inc}")
        for node in nodes:
            assert seen.setdefault(node, name) == name, f"{node} leaks between {seen[node]} and {name}"


def split_and_cap_pairs(
    pairs: list[dict[str, Any]],
    template_to_split: dict[str, str],
    max_pairs_per_template: int = 8,
    seed: int = 42,
    label: str = "pairs",
    incident_to_split: dict[str, str] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Assign each pair only if both endpoints belong to the same split; cap degree per template."""
    pp = LogPreprocessor()
    rng = random.Random(seed)
    shuffled = list(pairs)
    rng.shuffle(shuffled)

    out: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    degree: dict[str, Counter[str]] = {k: Counter() for k in out}
    dropped_cross_split = 0
    dropped_incident_conflict = 0
    dropped_cap = 0

    for pair in shuffled:
        ta = _endpoint_id(pair, "a", pp)
        tb = _endpoint_id(pair, "b", pp)
        sa = template_to_split.get(ta)
        sb = template_to_split.get(tb)
        if not sa or sa != sb:
            dropped_cross_split += 1
            continue
        if incident_to_split is not None:
            inc = pair.get("incident_id")
            if inc and not str(inc).startswith("xneg_"):
                locked_inc = incident_to_split.get(str(inc))
                if locked_inc is not None and locked_inc != sa:
                    dropped_incident_conflict += 1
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

    extra = f", inc-conflict={dropped_incident_conflict}" if dropped_incident_conflict else ""
    print(
        f"{label} kept: train={len(out['train'])}, val={len(out['val'])}, test={len(out['test'])} "
        f"(dropped cross-split={dropped_cross_split}{extra}, capped={dropped_cap})"
    )
    return out


def _pair_incident(pair: dict[str, Any]) -> str | None:
    inc = pair.get("incident_id")
    return str(inc) if inc and not str(inc).startswith("xneg_") else None


def _incident_splits(splits: dict[str, list[dict[str, Any]]]) -> dict[str, str]:
    return {str(r["incident_id"]): name for name, rows in splits.items() for r in rows if r.get("incident_id")}


def route_pair_endpoints(
    pair_data: dict[str, list[dict[str, Any]]],
    template_to_split: dict[str, str],
    incident_to_split: dict[str, str],
    *,
    val_ratio: float,
    test_ratio: float,
    holdout_services: set[str] | None = None,
    holdout_sources: set[str] | None = None,
    seed: int = 42,
    pin_synthetic_to_train: bool = False,
    new_to_train: bool = False,
) -> Counter[str]:
    """Give a split to the templates and incidents that only pairs have. Updates both mappings.

    What an incident connects goes where its known templates or incidents already are. If those are
    in different splits, what is new goes to train and split_and_cap_pairs drops the pairs across.
    Without any known one, it is split like the templates. With pin_synthetic_to_train, what is new
    also goes to train if a pair has the synthetic markers of the templates (see is_synthetic_row).
    With new_to_train, everything new goes to train unless its incident is already elsewhere.
    """
    pp = LogPreprocessor()
    uf = _UnionFind()
    endpoints: dict[str, dict[str, Any]] = {}
    pinned_nodes: list[str] = []
    for pairs in pair_data.values():
        for pair in pairs:
            inc = _pair_incident(pair)
            for side in ("a", "b"):
                th = _endpoint_id(pair, side, pp)
                node = f"t:{th}"
                uf.find(node)
                if inc:
                    uf.union(node, f"inc:{inc}")
                if pin_synthetic_to_train and is_synthetic_row(pair):
                    pinned_nodes.append(node)
                endpoints.setdefault(
                    th,
                    {
                        "raw_message": _text_of(pair[side]),
                        "template_hash": th,
                        "source_system": str(pair.get("source_system", "synth")),
                    },
                )

    components: dict[str, list[str]] = defaultdict(list)
    for node in sorted(uf.parent):
        components[uf.find(node)].append(node)
    pinned = {uf.find(node) for node in pinned_nodes}

    def _known(node: str) -> str | None:
        kind, _, key = node.partition(":")
        return (template_to_split if kind == "t" else incident_to_split).get(key)

    routed: Counter[str] = Counter()

    def _assign(nodes: list[str], split: str) -> None:
        for node in nodes:
            if _known(node) is None:
                kind, _, key = node.partition(":")
                (template_to_split if kind == "t" else incident_to_split)[key] = split
                routed[split] += kind == "t"

    free: list[dict[str, Any]] = []
    free_nodes: dict[str, list[str]] = {}
    for root, nodes in components.items():
        locks = [n for n in nodes if n.startswith("inc:")] if new_to_train else nodes
        known = {split for node in locks if (split := _known(node))}
        if known:
            _assign(nodes, "train" if root in pinned or len(known) > 1 else known.pop())
        elif new_to_train or root in pinned:
            _assign(nodes, "train")
        else:
            group = nodes[0]
            free_nodes[group] = nodes
            free += [dict(endpoints[n[2:]], incident_id=group) for n in nodes if n.startswith("t:")]
    if free:
        splits = split_templates(free, val_ratio, test_ratio, holdout_services, holdout_sources, seed)
        for name, rows in splits.items():
            for group in sorted({r["incident_id"] for r in rows}):
                _assign(free_nodes[group], name)
    return routed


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


def load_frozen_splits(
    freeze_dir: Path,
) -> tuple[dict[str, str], dict[str, str], dict[str, dict[str, dict[str, Any]]]]:
    """Load frozen train/val/test membership across templates, dedup_pairs, and issue_pairs.

    Returns (frozen_template_to_split, frozen_incident_to_split, frozen_templates_by_split).
    Raises ValueError on any cross-split conflict inside `freeze_dir`.
    """
    pp = LogPreprocessor()
    t2s: dict[str, str] = {}
    i2s: dict[str, str] = {}
    tpl_by_split: dict[str, dict[str, dict[str, Any]]] = {s: {} for s in ("train", "val", "test")}

    def _lock(mapping: dict[str, str], key: str, split: str, label: str) -> None:
        prev = mapping.get(key)
        if prev is not None and prev != split:
            raise ValueError(f"Frozen split conflict in {freeze_dir}: {label}={key!r} in both {prev!r} and {split!r}")
        mapping[key] = split

    for split in ("train", "val", "test"):
        tpl_path = freeze_dir / f"{split}_templates.jsonl"
        if tpl_path.exists():
            for row in _load_jsonl(tpl_path):
                th = _template_id(row, pp)
                row_copy = dict(row, template_hash=th)
                _lock(t2s, th, split, "template_hash")
                tpl_by_split[split][th] = row_copy
                if inc := row.get("incident_id"):
                    _lock(i2s, str(inc), split, "incident_id")
        for fname in (f"{split}_dedup_pairs.jsonl", f"{split}_issue_pairs.jsonl"):
            ppath = freeze_dir / fname
            if ppath.exists():
                for pr in _load_jsonl(ppath):
                    inc = pr.get("incident_id")
                    if inc and not str(inc).startswith("xneg_"):
                        _lock(i2s, str(inc), split, "incident_id")
                    for side in ("a", "b"):
                        th = _endpoint_id(pr, side, pp)
                        _lock(t2s, th, split, "template_hash")
    return t2s, i2s, tpl_by_split


def apply_frozen_splits(
    rows: list[dict[str, Any]],
    pair_data: dict[str, list[dict[str, Any]]],
    freeze_dir: Path,
    *,
    new_items_split: str = "train",
    allow_eval_updates: bool = False,
    pin_synthetic_to_train: bool = False,
    val_ratio: float = 0.10,
    test_ratio: float = 0.10,
    holdout_services: set[str] | None = None,
    holdout_sources: set[str] | None = None,
    max_pairs_per_template: int = 8,
    seed: int = 42,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, dict[str, list[dict[str, Any]]]], dict[str, Any]]:
    """Apply frozen train/val/test membership, protecting val/test verbatim unless allow_eval_updates=True."""
    pp = LogPreprocessor()
    frozen_t2s, frozen_i2s, frozen_tpl_by_split = load_frozen_splits(freeze_dir)
    t2s = dict(frozen_t2s)

    nature_resynced = 0
    eval_updates_skipped = 0
    eval_additions_skipped = 0
    train_updated = 0
    new_templates_routed: Counter[str] = Counter()

    out_tpl: dict[str, dict[str, dict[str, Any]]] = {
        s: {th: dict(r) for th, r in frozen_tpl_by_split[s].items()}
        for s in ("train", "val", "test")
    }
    new_tpl_rows: list[dict[str, Any]] = []

    for row in rows:
        th = _template_id(row, pp)
        rc = dict(row, template_hash=th)
        if rc.get("kind") is not None and sync_row_nature(rc):
            nature_resynced += 1

        locked = frozen_t2s.get(th)
        if locked is None and (inc := rc.get("incident_id")):
            locked = frozen_i2s.get(str(inc))
            if locked is not None:
                t2s[th] = locked

        if locked in ("val", "test"):
            if is_train_pinned_row(rc):
                raise ValueError(
                    f"Train-pinned template (split_pin='train') collides with frozen {locked} template_hash={th!r}"
                )
            if pin_synthetic_to_train and is_synthetic_row(rc):
                raise ValueError(
                    f"Pinned synthetic template collides with frozen {locked} template_hash={th!r}"
                )
            if allow_eval_updates:
                out_tpl[locked][th] = rc
            else:
                prev = out_tpl[locked].get(th)
                if prev is not None and (
                    prev.get("kind") != rc.get("kind")
                    or prev.get("nature") != rc.get("nature")
                    or prev.get("soft_probs") != rc.get("soft_probs")
                ):
                    eval_updates_skipped += 1
                elif prev is None:
                    # New, but its incident is already in val/test: neither eval nor train may get it.
                    eval_additions_skipped += 1
        elif locked == "train":
            prev = out_tpl["train"].get(th)
            if prev is not None and (
                prev.get("kind") != rc.get("kind")
                or prev.get("nature") != rc.get("nature")
                or prev.get("soft_probs") != rc.get("soft_probs")
                or prev.get("label_source") != rc.get("label_source")
            ):
                train_updated += 1
            out_tpl["train"][th] = rc
        else:
            new_tpl_rows.append(rc)

    # Route brand-new templates according to --new-items-split (default: train);
    # always pin rows carrying split_pin='train' exclusively to train.
    if new_tpl_rows:
        pinned_new = [rc for rc in new_tpl_rows if is_train_pinned_row(rc)]
        unpinned_new = [rc for rc in new_tpl_rows if not is_train_pinned_row(rc)]
        for rc in pinned_new:
            th = rc["template_hash"]
            t2s[th] = "train"
            out_tpl["train"][th] = rc
            new_templates_routed["train"] += 1
        if unpinned_new:
            if new_items_split == "train":
                for rc in unpinned_new:
                    th = rc["template_hash"]
                    t2s[th] = "train"
                    out_tpl["train"][th] = rc
                    new_templates_routed["train"] += 1
            else:
                auto_sp = split_templates(
                    unpinned_new,
                    val_ratio,
                    test_ratio,
                    holdout_services,
                    holdout_sources,
                    seed,
                    pin_synthetic_to_train=pin_synthetic_to_train,
                )
                for sname, srows in auto_sp.items():
                    for rc in srows:
                        th = rc["template_hash"]
                        t2s[th] = sname
                        out_tpl[sname][th] = rc
                        new_templates_routed[sname] += 1

    # Sync canonical nature on every emitted template row (including frozen retained rows)
    final_splits: dict[str, list[dict[str, Any]]] = {}
    for s in ("train", "val", "test"):
        srows = []
        for th in sorted(out_tpl[s]):
            r = out_tpl[s][th]
            if r.get("kind") is not None and sync_row_nature(r):
                nature_resynced += 1
            srows.append(r)
        final_splits[s] = srows

    assert_zero_leakage(final_splits)

    # Route pair-only templates with the incidents and templates that already have a split
    i2s = {**frozen_i2s, **_incident_splits(final_splits)}
    new_pair_tpl_routed = route_pair_endpoints(
        pair_data,
        t2s,
        i2s,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        holdout_services=holdout_services,
        holdout_sources=holdout_sources,
        new_to_train=new_items_split == "train",
        seed=seed,
        pin_synthetic_to_train=pin_synthetic_to_train,
    )

    # Split and cap pairs (always protecting frozen eval pairs verbatim when allow_eval_updates=False)
    final_pairs: dict[str, dict[str, list[dict[str, Any]]]] = {}
    cross_dropped: dict[str, int] = {}
    for key, fname in (("dedup_pairs", "dedup_pairs.jsonl"), ("issue_pairs", "issue_pairs.jsonl")):
        if key not in pair_data:
            continue
        ps = split_and_cap_pairs(
            pair_data[key],
            t2s,
            max_pairs_per_template,
            seed,
            label=key,
            incident_to_split=i2s,
        )
        # Preserve frozen val/test pairs verbatim if incoming eval updates are disallowed
        if not allow_eval_updates:
            for eval_split in ("val", "test"):
                fp = freeze_dir / f"{eval_split}_{fname}"
                if fp.exists():
                    ps[eval_split] = _load_jsonl(fp)
        final_pairs[key] = ps
        kept_tot = sum(len(v) for v in ps.values())
        cross_dropped[key] = max(0, len(pair_data[key]) - kept_tot)

    assert_zero_pair_leakage(final_splits, final_pairs)

    summary = {
        "frozen_retained": {s: len(frozen_tpl_by_split[s]) for s in ("train", "val", "test")},
        "final_counts": {s: len(final_splits[s]) for s in ("train", "val", "test")},
        "train_updated": train_updated,
        "nature_resynced": nature_resynced,
        "eval_updates_skipped": eval_updates_skipped,
        "eval_additions_skipped": eval_additions_skipped,
        "new_templates_routed": dict(new_templates_routed),
        "new_pair_templates_routed": dict(new_pair_tpl_routed),
        "pairs_dropped_or_capped": cross_dropped,
    }
    return final_splits, final_pairs, summary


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
    p.add_argument("--freeze-splits-from", default=None, help="Freeze train/val/test membership from an existing split dir (e.g. data/splits/v1).")
    p.add_argument("--new-items-split", choices=["train", "auto"], default="train", help="Where to route brand-new items when --freeze-splits-from is set (default: train).")
    p.add_argument("--allow-eval-updates", action="store_true", help="Permit incoming label overrides on frozen val/test hashes.")
    p.add_argument("--pin-synthetic-to-train", action="store_true", help="Split real rows first and pin all synthetic backfill rows to train only.")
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

    out = safe_path(args.out_dir)
    if args.check_only:
        splits = {name: _load_jsonl(out / f"{name}_templates.jsonl") for name in ("train", "val", "test")}
        assert_zero_leakage(splits)
        print(f"Zero leakage verified: { {k: len(v) for k, v in splits.items()} }")
        return

    holdout_svc = {s.strip() for s in args.holdout_services.split(",") if s.strip()}
    holdout_src = {s.strip() for s in args.holdout_sources.split(",") if s.strip()}
    rows = _load_jsonl(safe_path(args.templates))
    pair_data: dict[str, list[dict[str, Any]]] = {}
    for key in ("dedup_pairs", "issue_pairs"):
        pair_path = getattr(args, key)
        if pair_path and safe_path(pair_path).exists():
            pair_data[key] = _load_jsonl(safe_path(pair_path))

    if args.freeze_splits_from:
        splits, final_pairs, summary = apply_frozen_splits(
            rows,
            pair_data,
            safe_path(args.freeze_splits_from),
            new_items_split=args.new_items_split,
            allow_eval_updates=args.allow_eval_updates,
            pin_synthetic_to_train=args.pin_synthetic_to_train,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            holdout_services=holdout_svc,
            holdout_sources=holdout_src,
            max_pairs_per_template=args.max_pairs_per_template,
            seed=args.seed,
        )
        splits, final_pairs, left_out = leave_out(splits, final_pairs, rows)
        summary["only_to_test_left_out"] = dict(left_out)
        summary["final_counts"] = {s: len(srows) for s, srows in splits.items()}
        for name, srows in splits.items():
            _write_jsonl(out / f"{name}_templates.jsonl", srows)
        for key, fname in (("dedup_pairs", "dedup_pairs.jsonl"), ("issue_pairs", "issue_pairs.jsonl")):
            if key in final_pairs:
                for name, prows in final_pairs[key].items():
                    _write_jsonl(out / f"{name}_{fname}", prows)
        print(f"Frozen split summary: {json.dumps(summary, indent=2)}")
        return

    nature_resynced = 0
    for r in rows:
        if r.get("kind") is not None and sync_row_nature(r):
            nature_resynced += 1
    splits = split_templates(
        rows,
        args.val_ratio,
        args.test_ratio,
        holdout_svc,
        holdout_src,
        args.seed,
        pin_synthetic_to_train=args.pin_synthetic_to_train,
    )
    splits, _, left_out = leave_out(splits, {})
    if left_out:
        print(f"Left out {left_out['templates']} templates that are only to test")
    for name, srows in splits.items():
        _write_jsonl(out / f"{name}_templates.jsonl", srows)
    pinned_n = sum(1 for r in splits["train"] if is_synthetic_row(r)) if args.pin_synthetic_to_train else 0
    print(f"Wrote splits: { {k: len(v) for k, v in splits.items()} } (nature_resynced={nature_resynced}, pinned_synth_train={pinned_n})")

    t2s = {r["template_hash"]: name for name, srows in splits.items() for r in srows}
    i2s = _incident_splits(splits)
    routed = route_pair_endpoints(
        pair_data,
        t2s,
        i2s,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        holdout_services=holdout_svc,
        holdout_sources=holdout_src,
        seed=args.seed,
        pin_synthetic_to_train=args.pin_synthetic_to_train,
    )
    if routed:
        print(f"Assigned {sum(routed.values())} pair-only templates: {dict(routed)}")

    final_pairs = {
        key: split_and_cap_pairs(
            pairs, t2s, args.max_pairs_per_template, args.seed, label=key, incident_to_split=i2s
        )
        for key, pairs in pair_data.items()
    }
    _, final_pairs, left_out = leave_out({}, final_pairs, rows)
    if left_out:
        print(f"Left out pairs that are only to test: {dict(left_out)}")
    assert_zero_pair_leakage(splits, final_pairs)
    for key, fname in (("dedup_pairs", "dedup_pairs.jsonl"), ("issue_pairs", "issue_pairs.jsonl")):
        if key in final_pairs:
            for name, prows in final_pairs[key].items():
                _write_jsonl(out / f"{name}_{fname}", prows)


if __name__ == "__main__":
    main()
