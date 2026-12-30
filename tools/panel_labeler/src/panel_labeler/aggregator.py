"""N-way weighted voting, soft-probability blending, and arbitration routing."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from panel_labeler.adapters.base import AnnotatorResult
from panel_labeler.config import PanelConfig


@dataclass
class AggregationOutcome:
    status: str  # "consensus" | "split" | "no_votes"
    winning_label: str | None
    secondary: str | None
    consensus_ratio: float
    vote_counts: dict[str, int]
    weighted_votes: dict[str, float]
    soft_probs: dict[str, float]
    needs_arbiter: bool
    reason: str = ""
    proposals: dict[str, AnnotatorResult] = field(default_factory=dict)


def blend_soft_probs(
    results: dict[str, AnnotatorResult],
    weights: dict[str, float],
    choices: list[str],
    *,
    blend_mode: str = "weighted",
) -> dict[str, float]:
    """Blend calibrated probs, logprobs, and empirical one-hot votes into a normalized distribution."""
    if not results:
        return {}

    choice_set = set(choices)
    accum: dict[str, float] = {c: 0.0 for c in choices}
    total_w = 0.0

    for name, res in results.items():
        w = 1.0 if blend_mode == "equal" else float(weights.get(name, 1.0))
        if w <= 0.0:
            continue
        if res.probs:
            p_filtered = {c: max(0.0, float(res.probs.get(c, 0.0))) for c in choices}
            p_sum = sum(p_filtered.values())
            if p_sum > 0.0:
                for c in choices:
                    accum[c] += w * (p_filtered[c] / p_sum)
                total_w += w
                continue
        if res.label in choice_set:
            accum[res.label] += w
            total_w += w

    if total_w <= 0.0:
        return {}
    return {k: round(v / total_w, 6) for k, v in accum.items() if v > 0.0}


def aggregate_votes(
    results: dict[str, AnnotatorResult],
    weights: dict[str, float],
    choices: list[str],
    panel: PanelConfig,
    *,
    human_override: AnnotatorResult | None = None,
) -> AggregationOutcome:
    """Aggregate N annotator results with weighted voting, human overrides, and split routing."""
    if not panel.human_overrides:
        human_override = None
    if not results and human_override is None:
        return AggregationOutcome(
            status="no_votes",
            winning_label=None,
            secondary=None,
            consensus_ratio=0.0,
            vote_counts={},
            weighted_votes={},
            soft_probs={},
            needs_arbiter=False,
            reason="no_votes",
            proposals={},
        )

    vote_counts: Counter[str] = Counter()
    weighted_votes: dict[str, float] = {}
    total_weight = 0.0

    for name, res in results.items():
        w = 1.0 if panel.blend_mode == "equal" else float(weights.get(name, 1.0))
        vote_counts[res.label] += 1
        weighted_votes[res.label] = round(weighted_votes.get(res.label, 0.0) + w, 6)
        total_weight += w

    soft_probs = blend_soft_probs(results, weights, choices, blend_mode=panel.blend_mode)

    if human_override is not None:
        # The blended distribution is a training target: it must not keep teaching a rejected label.
        # The model distributions stay available in `proposals`.
        return AggregationOutcome(
            status="consensus",
            winning_label=human_override.label,
            secondary=human_override.secondary,
            consensus_ratio=1.0,
            vote_counts=dict(vote_counts),
            weighted_votes=weighted_votes,
            soft_probs={human_override.label: 1.0},
            needs_arbiter=False,
            reason="human",
            proposals=dict(results),
        )

    ranked = sorted(
        weighted_votes.items(),
        key=lambda kv: (kv[1], vote_counts[kv[0]], kv[0]),
        reverse=True,
    )
    top_label, top_weight = ranked[0]
    is_tie = len(ranked) > 1 and abs(ranked[0][1] - ranked[1][1]) < 1e-9
    consensus_ratio = top_weight / max(total_weight, 1e-9)
    unanimous = len(vote_counts) == 1
    touches_priority = any(lbl in panel.priority_choices for lbl in vote_counts) and not unanimous
    # What most of the voters for the winning label also saw.
    secondary_votes = Counter(r.secondary for r in results.values() if r.label == top_label and r.secondary)
    top_secondary, seen_by = secondary_votes.most_common(1)[0] if secondary_votes else (None, 0)
    if 2 * seen_by <= vote_counts[top_label]:
        top_secondary = None
    is_3_2_split = len(results) == 5 and len(ranked) == 2 and ranked[0][1] > ranked[1][1] and vote_counts[top_label] == 3

    if is_tie:
        reason = "tie"
        needs_arbiter = panel.arbitrate_splits and bool(panel.arbiter)
        status = "split"
    elif touches_priority:
        reason = "priority_choice_split"
        needs_arbiter = panel.arbitrate_splits and bool(panel.arbiter)
        status = "split"
    elif is_3_2_split and not panel.arbitrate_3_2:
        reason = "majority_3_2"
        needs_arbiter = False
        status = "consensus"
        if top_secondary is None:
            top_secondary = ranked[1][0]
    elif consensus_ratio + 1e-9 < panel.min_consensus_ratio:
        reason = "below_consensus_ratio"
        needs_arbiter = panel.arbitrate_splits and bool(panel.arbiter)
        status = "split"
    else:
        reason = "unanimous" if unanimous else "consensus"
        needs_arbiter = False
        status = "consensus"

    return AggregationOutcome(
        status=status,
        winning_label=top_label,
        secondary=top_secondary,
        consensus_ratio=round(consensus_ratio, 4),
        vote_counts=dict(vote_counts),
        weighted_votes=weighted_votes,
        soft_probs=soft_probs,
        needs_arbiter=needs_arbiter,
        reason=reason,
        proposals=dict(results),
    )


def format_arbiter_prompt(user_prompt: str, proposals: dict[str, AnnotatorResult]) -> str:
    """Format all N annotator proposals + rationales for tie-breaking arbitration."""
    blocks = [user_prompt, "", "Annotator Proposals:"]
    for idx, (name, res) in enumerate(proposals.items(), start=1):
        sec = f", secondary={res.secondary}" if res.secondary else ""
        conf = f", confidence={res.confidence}" if res.confidence else ""
        blocks.append(
            f"{idx}. [{name}] label={res.label}{sec}{conf} | rationale={res.rationale}"
        )
    blocks.append(
        "\nInspect the input and all proposals above. Pick the single best label, set `winning_annotator` "
        "to the annotator name you agree with (or 'neither'), and set `drop_item` true only if unlabelable."
    )
    return "\n".join(blocks)
