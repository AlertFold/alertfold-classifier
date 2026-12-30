"""Unit tests for CoSENT cosine-target anchor regularization in train_multitask.py."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

from train_multitask import CoSENTLoss, train


def _pair_with_cosine(cos_target: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Return unit 2D vectors with exact dot product cos_target."""
    sin_val = math.sqrt(max(0.0, 1.0 - cos_target * cos_target))
    a = torch.tensor([1.0, 0.0], dtype=torch.float32)
    b = torch.tensor([cos_target, sin_val], dtype=torch.float32)
    return a, b


def _batch_with_cosines(cos_values: list[float]) -> tuple[torch.Tensor, torch.Tensor]:
    pairs = [_pair_with_cosine(c) for c in cos_values]
    emb_a = torch.stack([p[0] for p in pairs], dim=0)
    emb_b = torch.stack([p[1] for p in pairs], dim=0)
    return emb_a, emb_b


class TestCoSENTAnchorLoss(unittest.TestCase):
    def test_anchor_penalizes_collapsed_cone_and_zero_matches_baseline(self) -> None:
        scores = torch.tensor([0.0, 0.15, 0.75], dtype=torch.float32)
        # Collapsed positive cone preserving strict ordering (0.680 < 0.794 < 0.849).
        a_col, b_col = _batch_with_cosines([0.680, 0.794, 0.849])
        # Well-spread cosines sitting directly on target scores.
        a_tgt, b_tgt = _batch_with_cosines([0.0, 0.15, 0.75])

        loss_base = CoSENTLoss(scale=20.0, scale_by_log_pairs=True, anchor_weight=0.0)
        loss_anc = CoSENTLoss(scale=20.0, scale_by_log_pairs=True, anchor_weight=0.2)

        # Manual baseline formula check (anchor_weight=0.0 matches exactly).
        raw_col = (F.normalize(a_col, p=2, dim=-1) * F.normalize(b_col, p=2, dim=-1)).sum(dim=-1)
        scaled = raw_col * 20.0
        diff = scaled[:, None] - scaled[None, :]
        mask = scores[:, None] < scores[None, :]
        expected_base = torch.logsumexp(
            torch.cat([torch.zeros(1), diff[mask]]), dim=0
        ) / math.log(int(mask.sum().item()))
        self.assertAlmostEqual(loss_base(a_col, b_col, scores).item(), expected_base.item(), places=6)

        # With anchor_weight=0.2, collapsed cone gets exact MSE penalty vs baseline.
        expected_mse = F.mse_loss(raw_col, scores).item()
        col_base = loss_base(a_col, b_col, scores).item()
        col_anc = loss_anc(a_col, b_col, scores).item()
        self.assertAlmostEqual(col_anc - col_base, 0.2 * expected_mse, places=6)
        self.assertGreater(col_anc, col_base)

        # On-target cosines receive zero anchor penalty and strictly beat the collapsed cone.
        tgt_base = loss_base(a_tgt, b_tgt, scores).item()
        tgt_anc = loss_anc(a_tgt, b_tgt, scores).item()
        self.assertAlmostEqual(tgt_anc, tgt_base, places=6)
        self.assertLess(tgt_anc, col_anc)

    def test_anchor_pulls_identical_score_batch_toward_target(self) -> None:
        scores = torch.tensor([0.15, 0.15], dtype=torch.float32)
        a, b = _batch_with_cosines([0.794, 0.794])
        a.requires_grad_(True)
        b.requires_grad_(True)

        loss_zero = CoSENTLoss(scale=20.0, scale_by_log_pairs=True, anchor_weight=0.0)(a, b, scores)
        self.assertEqual(loss_zero.item(), 0.0)

        loss_anc = CoSENTLoss(scale=20.0, scale_by_log_pairs=True, anchor_weight=0.2)(a, b, scores)
        expected = 0.2 * (0.794 - 0.15) ** 2
        self.assertAlmostEqual(loss_anc.item(), expected, places=6)
        loss_anc.backward()
        self.assertIsNotNone(a.grad)
        self.assertIsNotNone(b.grad)
        # Moving opposite gradient should reduce cosine similarity away from 0.794 toward 0.15.
        raw_before = (F.normalize(a.detach(), p=2, dim=-1) * F.normalize(b.detach(), p=2, dim=-1)).sum(dim=-1)
        a_step = a.detach() - 0.5 * a.grad
        b_step = b.detach() - 0.5 * b.grad
        raw_after = (F.normalize(a_step, p=2, dim=-1) * F.normalize(b_step, p=2, dim=-1)).sum(dim=-1)
        self.assertTrue(torch.all(raw_after < raw_before))


class TestTrain(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name)

    def _write(self, name: str, rows: list[dict]) -> Path:
        path = self.dir / name
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        return path

    def _args(self, **changes: object) -> argparse.Namespace:
        templates = [{"raw_message": f"service {i} is down", "kind": "down", "nature": "outage"} for i in range(4)]
        pairs = [{"a": f"disk {i} full", "b": f"disk {i} is full", "score": s} for i, s in enumerate((1.0, 0.0, 0.75))]
        files = {
            f"{split}_{kind}": self._write(f"{split}_{kind}.jsonl", rows)
            for split in ("train", "val")
            for kind, rows in (("templates", templates), ("dedup_pairs", pairs), ("issue_pairs", pairs))
        }
        options = dict(
            seed=1, model_name="tiny-dummy", revision=None, pooling="mean", attn_impl="sdpa", proj_dim=128,
            max_length=32, head_tokens=20, tail_tokens=10, epochs=1, batch_size=4, num_workers=0,
            backbone_lr=1e-3, head_lr=1e-3, issue_weight=1.0, dedup_weight=1.0, issue_anchor_weight=0.1,
            dedup_anchor_weight=0.0, nature_weight=1.0, kind_weight=1.0, max_class_weight=3.0,
            scale_cosent_by_batch=True, resume=False, max_steps=0, dummy_backbone=True, smoke_overfit=False,
            output_dir=self.dir / "out",
        )
        return argparse.Namespace(**(options | files | changes))

    def _train(self, args: argparse.Namespace) -> str:
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            train(args)
        return printed.getvalue()

    def test_trains_on_fewer_pairs_than_a_batch(self) -> None:
        self.assertIn("Epoch 1/1", self._train(self._args()))
        self.assertTrue((self.dir / "out/last_checkpoint.pt").exists())

    def test_says_which_file_is_empty(self) -> None:
        args = self._args(train_dedup_pairs=self._write("none.jsonl", []))
        with self.assertRaisesRegex(ValueError, "none.jsonl has no rows"):
            train(args)

    def test_resumes_only_the_same_training(self) -> None:
        self._train(self._args())
        self.assertIn("Resumed from", self._train(self._args(resume=True)))
        with self.assertRaisesRegex(ValueError, "another epochs"):
            self._train(self._args(resume=True, epochs=2))
        changed = self._args(resume=True)
        with changed.train_templates.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"raw_message": "new", "kind": "down", "nature": "outage"}) + "\n")
        with self.assertRaisesRegex(ValueError, "another train_templates"):
            self._train(changed)


if __name__ == "__main__":
    unittest.main()
