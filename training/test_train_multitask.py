"""Unit tests for CoSENT cosine-target anchor regularization in train_multitask.py."""

from __future__ import annotations

import math
import unittest

import torch
import torch.nn.functional as F

from train_multitask import CoSENTLoss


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


if __name__ == "__main__":
    unittest.main()
