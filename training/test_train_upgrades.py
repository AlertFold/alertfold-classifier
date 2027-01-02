"""Offline unit tests for Step 2 training upgrades in train_multitask.py."""

from __future__ import annotations

import argparse
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))

from taxonomy import KIND_LABELS, KIND_TO_NATURE
from train_multitask import (
    AlertFoldMultiTaskEncoder,
    ModelEMA,
    _TinyDummyBackbone,
    _augment_alert_text,
    build_optimizer_param_groups,
    train,
)


class _LayeredFakeBackbone(nn.Module):
    def __init__(self, prefix: str, num_layers: int = 3, hidden_size: int = 16) -> None:
        super().__init__()
        self.config = type("Cfg", (), {"hidden_size": hidden_size})()
        self.embeddings = nn.Embedding(64, hidden_size)
        if prefix == "encoder.layer":
            self.encoder = nn.Module()
            self.encoder.layer = nn.ModuleList([nn.Linear(hidden_size, hidden_size) for _ in range(num_layers)])
        else:
            self.layers = nn.ModuleList([nn.Linear(hidden_size, hidden_size) for _ in range(num_layers)])
        self.final_norm = nn.LayerNorm(hidden_size)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        h = self.embeddings(input_ids)
        return type("Out", (), {"last_hidden_state": self.final_norm(h)})()


class TestTrainUpgrades(unittest.TestCase):
    def test_param_groups_llrd_and_no_decay_bert_and_modernbert(self) -> None:
        for prefix in ("encoder.layer", "layers"):
            bb = _LayeredFakeBackbone(prefix, num_layers=3)
            model = AlertFoldMultiTaskEncoder("fake", pooling="cls", backbone=bb)
            groups = build_optimizer_param_groups(model, backbone_lr=1e-4, head_lr=5e-4, weight_decay=0.01, llrd=0.8)
            total_grouped = sum(len(g["params"]) for g in groups)
            self.assertEqual(total_grouped, sum(1 for p in model.parameters() if p.requires_grad))
            # Both decay and no-decay groups must exist
            wds = {g["weight_decay"] for g in groups}
            self.assertEqual(wds, {0.0, 0.01})
            # At least 4 distinct LRs: embeddings < layer0 < layer1 < layer2 <= head
            lrs = sorted({g["lr"] for g in groups})
            self.assertGreaterEqual(len(lrs), 5)
            self.assertAlmostEqual(lrs[-1], 5e-4, places=10)
            self.assertLess(lrs[0], 1e-4)

    def test_ema_update_apply_and_restore(self) -> None:
        model = AlertFoldMultiTaskEncoder("tiny", pooling="mean", backbone=_TinyDummyBackbone())
        ema = ModelEMA(model, decay=0.5)
        orig = model.kind_head.weight.detach().clone()
        with torch.no_grad():
            model.kind_head.weight.add_(2.0)
        ema.update(model)
        # Shadow should be halfway between orig and orig+2
        backup = ema.apply_to(model)
        self.assertTrue(torch.allclose(model.kind_head.weight, orig + 1.0, atol=1e-5))
        ema.restore(model, backup)
        self.assertTrue(torch.allclose(model.kind_head.weight, orig + 2.0, atol=1e-5))

    def test_msd_head_train_and_eval(self) -> None:
        torch.manual_seed(0)
        model = AlertFoldMultiTaskEncoder("tiny", pooling="mean", dropout=0.3, msd_samples=5, backbone=_TinyDummyBackbone())
        ids = torch.randint(1, 50, (4, 8))
        mask = torch.ones_like(ids)
        model.train()
        _, _, lt = model(ids, mask)
        self.assertEqual(lt.shape, (4, len(KIND_LABELS)))
        model.eval()
        _, _, le1 = model(ids, mask)
        _, _, le2 = model(ids, mask)
        self.assertTrue(torch.equal(le1, le2))

    def test_augment_alert_text(self) -> None:
        rng = random.Random(42)
        seen = {_augment_alert_text("[WARN] Service API failed\nDetailed stack trace line here", 1.0, rng) for _ in range(30)}
        self.assertGreaterEqual(len(seen), 2)

    def test_full_upgraded_classify_only_smoke_with_teacher_logits(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            rows = []
            teacher_rows = []
            for i in range(16):
                k = KIND_LABELS[i % 4]
                th = f"h_{i}"
                rows.append({
                    "id": th,
                    "template_hash": th,
                    "raw_message": f"[WARN] Alert {k} on host-{i}\nDetail line for {k} number {i}",
                    "source_system": "src_a" if i < 12 else "src_b",
                    "kind": k if i < 14 else None,
                    "nature": KIND_TO_NATURE[k],
                    "soft_kind_probs": {k: 0.7, KIND_LABELS[(i + 1) % 4]: 0.3},
                })
                logits = [0.1] * len(KIND_LABELS)
                logits[i % 4] = 3.0
                teacher_rows.append({"template_hash": th, "kind_logits": logits})
            tr_p = tdir / "train.jsonl"
            va_p = tdir / "val.jsonl"
            tp_p = tdir / "teacher.jsonl"
            tr_p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            va_p.write_text("\n".join(json.dumps(r) for r in rows[:8]) + "\n", encoding="utf-8")
            tp_p.write_text("\n".join(json.dumps(r) for r in teacher_rows) + "\n", encoding="utf-8")
            out = tdir / "out"

            args = argparse.Namespace(
                model_name="MongoDB/mdbr-leaf-mt",
                revision=None,
                pooling="mean",
                attn_impl="sdpa",
                proj_dim=128,
                max_length=64,
                head_tokens=48,
                tail_tokens=14,
                train_templates=tr_p,
                train_dedup_pairs=None,
                train_issue_pairs=None,
                val_templates=va_p,
                val_dedup_pairs=None,
                val_issue_pairs=None,
                teacher_probs=tp_p,
                output_dir=out,
                epochs=2,
                batch_size=4,
                num_workers=0,
                backbone_lr=1e-3,
                head_lr=2e-3,
                weight_decay=0.01,
                llrd=0.9,
                dropout=0.2,
                msd_samples=3,
                label_smoothing=0.05,
                freeze_backbone_epochs=0.5,
                ema_decay=0.9,
                eval_every=0.5,
                patience=5,
                source_balance_alpha=0.5,
                soft_nature_alpha=0.5,
                soft_kind_alpha=0.6,
                kd_temp=2.0,
                aug_drop_prob=0.3,
                issue_weight=0.0,
                dedup_weight=0.0,
                issue_anchor_weight=0.0,
                dedup_anchor_weight=0.0,
                nature_weight=0.6,
                kind_weight=0.4,
                max_class_weight=3.0,
                scale_cosent_by_batch=True,
                resume=False,
                max_steps=0,
                dummy_backbone=True,
                classify_only=True,
                seed=7,
            )
            train(args)
            self.assertTrue((out / "best_model.pt").exists())
            ckpt = torch.load(out / "best_model.pt", map_location="cpu", weights_only=True)
            self.assertTrue(ckpt["ema_used"])
            self.assertIn("ep", ckpt["best_tag"])


if __name__ == "__main__":
    unittest.main()
