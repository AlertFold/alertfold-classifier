"""Offline unit tests for build_source_disjoint_split.py, benchmark_frozen_backbones.py, and bench_backbone_speed.py."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "training"))
sys.path.insert(0, str(ROOT / "bench"))

from bench_backbone_speed import render_markdown as render_speed_md
from benchmark_frozen_backbones import (
    eval_frozen_classify_probe,
    eval_zero_shot_dedup,
    eval_zero_shot_grouping,
)
from build_source_disjoint_split import build_source_disjoint_split


class TestSourceDisjointSplit(unittest.TestCase):
    def test_case_insensitive_sources_and_org_cap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp) / "tpl.jsonl"
            out = Path(tmp) / "splits"
            rows = []
            # Mixed case same source must stay in one split!
            for i in range(6):
                rows.append({
                    "raw_message": f"Error event mixed case {i} unique_alpha_{i}",
                    "source_system": "OrgA/RepoOne" if i % 2 == 0 else "orga/repoone",
                    "kind": "errors",
                    "nature": "degradation",
                })
            # Multiple repos in same org
            for ridx in range(4):
                for i in range(5):
                    rows.append({
                        "raw_message": f"Disk full orgb repo {ridx} msg {i} token_{ridx}_{i}",
                        "source_system": f"orgb/repo{ridx}",
                        "kind": "capacity",
                        "nature": "degradation",
                    })
            # Distinct orgs
            for oidx in range(6):
                for i in range(5):
                    rows.append({
                        "raw_message": f"Service down orgc{oidx} msg {i} unique_{oidx}_{i}",
                        "source_system": f"orgc{oidx}/svc",
                        "kind": "down" if oidx % 2 == 0 else "job-failed",
                        "nature": "outage" if oidx % 2 == 0 else "task",
                    })
            # Pinned written row must stay in train
            rows.append({
                "raw_message": "Handwritten pinned alert about broken certificate",
                "source_system": "written",
                "kind": "misconfiguration",
                "nature": "degradation",
                "split_pin": "train",
                "written": True,
            })
            tp.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            card = build_source_disjoint_split(
                tp,
                out,
                val_ratio=0.25,
                test_ratio=0.15,
                max_eval_source_rows=20,
                max_per_org=1,
                seed=7,
                exclude_test_only=False,
            )
            self.assertEqual(card["overlap_checks"]["train_val_sources"], 0)
            self.assertEqual(card["overlap_checks"]["train_test_sources"], 0)
            self.assertEqual(card["overlap_checks"]["val_test_sources"], 0)
            self.assertEqual(card["splits"]["val"]["sources_count"], card["splits"]["val"]["orgs_count"])
            tr = [json.loads(l) for l in (out / "train_templates.jsonl").open(encoding="utf-8") if l.strip()]
            self.assertTrue(any(r.get("written") for r in tr))


class TestFrozenBenchmarkAndSpeed(unittest.TestCase):
    def test_zero_shot_dedup_and_grouping_sweep(self) -> None:
        emb = {
            "a1": np.array([1.0, 0.0], dtype=np.float32),
            "a2": np.array([0.99, 0.14], dtype=np.float32),
            "b1": np.array([0.0, 1.0], dtype=np.float32),
        }
        # Re-normalize a2
        emb["a2"] /= np.linalg.norm(emb["a2"])
        pairs = [
            {"a": "a1", "b": "a2", "score": 1.0},
            {"a": "a1", "b": "b1", "score": 0.0},
        ]
        dd = eval_zero_shot_dedup(emb, pairs)
        self.assertEqual(dd["roc_auc"], 1.0)
        tls = [
            {
                "source": "demo",
                "depends_on": {},
                "events": [
                    {"time": "2025-01-01T00:00:00Z", "service": "s1", "host": "h1", "text": "a1", "issue": "i1"},
                    {"time": "2025-01-01T00:01:00Z", "service": "s1", "host": "h1", "text": "a2", "issue": "i1"},
                    {"time": "2025-01-01T00:02:00Z", "service": "s2", "host": "h2", "text": "b1", "issue": "i2"},
                ],
            }
        ]
        gr = eval_zero_shot_grouping(emb, tls, sim_threshold=0.995, threshold_grid=[0.80, 0.995])
        self.assertEqual(gr["emb_time_sweep"]["best_pair_f1"], 1.0)
        self.assertEqual(gr["emb_time_sweep"]["best_threshold"], 0.80)

    def test_frozen_probe_and_single_class_guard(self) -> None:
        X = np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9]], dtype=np.float32)
        rows = [
            {"kind": "down", "nature": "outage"},
            {"kind": "down", "nature": "outage"},
            {"kind": "errors", "nature": "degradation"},
            {"kind": "errors", "nature": "degradation"},
        ]
        res = eval_frozen_classify_probe(X, rows, {"val": (X, rows)}, c_val=10.0)
        self.assertEqual(res["val"]["kind_strict"], 1.0)
        with self.assertRaises(ValueError):
            eval_frozen_classify_probe(X[:2], rows[:2], {"val": (X[:2], rows[:2])})

    def test_speed_markdown_uses_na_when_fp32_missing_and_err_on_error(self) -> None:
        md = render_speed_md({
            "host": {"board": "Pi 5", "machine": "aarch64", "cores": 4, "system": "Linux"},
            "settings": {"threads": 1, "alerts": 10, "warmup": 2, "runs": 1, "max_length": 256},
            "models": [
                {
                    "model": "m/a",
                    "params": 10_000_000,
                    "int8": {"file_mb": 10.0, "p50_ms": 5.0, "p95_ms": 9.0, "alerts_per_s": 150.0},
                },
                {
                    "model": "m/b",
                    "params": 20_000_000,
                    "fp32": {"error": "oom"},
                    "int8": {"file_mb": 20.0, "p50_ms": 8.0, "p95_ms": 14.0, "alerts_per_s": 90.0},
                },
            ],
        })
        self.assertIn("| `m/a` | 10.0M | n/a | **n/a** | n/a | n/a |", md)
        self.assertIn("| `m/b` | 20.0M | err | **err** | err | err |", md)


if __name__ == "__main__":
    unittest.main()
