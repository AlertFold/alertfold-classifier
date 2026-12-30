"""Single source of truth for AlertFold's 22-kind -> 7-nature mapping (matches data/KINDS.md)."""

from __future__ import annotations

from typing import Any

NATURE_LABELS: list[str] = [
    "outage",
    "degradation",
    "security",
    "vulnerability",
    "update",
    "task",
    "none",
]

KIND_TO_NATURE: dict[str, str] = {
    "down": "outage",
    "unreachable": "outage",
    "no-data": "outage",
    "capacity": "degradation",
    "slow": "degradation",
    "errors": "degradation",
    "redundancy": "degradation",
    "hardware": "degradation",
    "attack": "security",
    "intrusion": "security",
    "sensitive-change": "security",
    "software-flaw": "vulnerability",
    "misconfiguration": "vulnerability",
    "available": "update",
    "installed": "update",
    "end-of-support": "update",
    "job-failed": "task",
    "deploy-failed": "task",
    "deadline": "task",
    "action-needed": "task",
    "success": "none",
    "other": "none",
}

KIND_LABELS: list[str] = list(KIND_TO_NATURE.keys())
NATURE_SET: frozenset[str] = frozenset(NATURE_LABELS)


def canonical_nature(kind: str) -> str:
    """Return canonical nature for a kind; raises ValueError on unknown kinds."""
    if kind not in KIND_TO_NATURE:
        raise ValueError(f"Unknown AlertFold kind: {kind!r} (expected one of {KIND_LABELS})")
    return KIND_TO_NATURE[kind]


def sync_row_nature(row: dict[str, Any]) -> bool:
    """Deterministically sync `nature` (and `secondary_nature` if `secondary_kind` is set) from `kind`.

    Returns True when any derived nature field changed from its prior value.
    """
    kind = str(row.get("kind") or row.get("label") or "").strip()
    expected = canonical_nature(kind)
    changed = False
    if row.get("nature") != expected:
        if "nature" in row and row["nature"] is not None:
            changed = True
        row["nature"] = expected

    sec_kind = row.get("secondary_kind")
    if isinstance(sec_kind, str) and sec_kind.strip():
        sk = sec_kind.strip()
        if sk in KIND_TO_NATURE:
            exp_sec_nat = KIND_TO_NATURE[sk]
            if row.get("secondary_nature") != exp_sec_nat:
                if "secondary_nature" in row and row["secondary_nature"] is not None:
                    changed = True
                row["secondary_nature"] = exp_sec_nat
        elif sk in NATURE_SET:
            if row.get("secondary_nature") != sk:
                if "secondary_nature" in row and row["secondary_nature"] is not None:
                    changed = True
                row["secondary_nature"] = sk
    return changed
