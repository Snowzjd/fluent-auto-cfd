"""Propose and verify bounded SIMPLE relaxation changes for V221."""

from __future__ import annotations

import re

from ..config.migrations import differences
from ..config.models import CaseConfig


_ATTEMPTS = (
    {"pressure_relaxation": 0.18, "momentum_relaxation": 0.35},
    {"pressure_relaxation": 0.12, "momentum_relaxation": 0.25},
)
_FIELDS = frozenset(f"numerics.{field}" for field in _ATTEMPTS[0])
_REASONS = frozenset({"stagnation", "oscillation", "divergence", "nonconvergence"})


def _checked_case(case: CaseConfig) -> CaseConfig:
    if not isinstance(case, CaseConfig):
        raise ValueError("Recovery requires an immutable CaseConfig")
    return CaseConfig.model_validate(case)


def validate_change(before: CaseConfig, after: CaseConfig) -> dict:
    """Require a strict relaxation decrease and record the canonical identities."""
    before, after = _checked_case(before), _checked_case(after)
    changes = differences(before, after)
    if not changes:
        raise ValueError("Recovery did not lower either relaxation factor")
    allowed = before.model_dump(mode="json")
    for change in changes:
        field = change["field"]
        if field not in _FIELDS or change["change"] != "modified":
            raise ValueError(f"Recovery cannot change {field}")
        if not change["after"] < change["before"]:
            raise ValueError(f"Recovery can only lower {field}")
        allowed["numerics"][field.removeprefix("numerics.")] = change["after"]
    if CaseConfig.model_validate(allowed).canonical() != after.canonical():
        raise ValueError("Recovery changed the canonical configuration outside the relaxation factors")
    return {"before_sha256": before.sha256, "after_sha256": after.sha256, "changes": changes}


def proposed(case: CaseConfig, *, attempt: int, reason: str, enabled: bool) -> CaseConfig:
    """Return the specified recovery candidate using the current valid case."""
    if enabled is not True:
        raise ValueError("Relaxation recovery must be explicitly enabled")
    if type(attempt) is not int or not 1 <= attempt <= len(_ATTEMPTS):
        raise ValueError("Recovery attempt must be 1 or 2")
    if not isinstance(reason, str) or reason not in _REASONS:
        raise ValueError("Recovery requires a supported numerical failure reason")

    before = _checked_case(case)
    candidate = before.model_dump(mode="json")
    numerics = candidate["numerics"]
    for field, target in _ATTEMPTS[attempt - 1].items():
        numerics[field] = min(numerics[field], target)
    after = CaseConfig.model_validate(candidate)
    validate_change(before, after)
    return after


def rollback(original: CaseConfig, *, expected_sha256: str) -> CaseConfig:
    """Return the original configuration after checking its recorded identity."""
    if not isinstance(expected_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_sha256):
        raise ValueError("Rollback requires the recorded original SHA-256")
    case = _checked_case(original)
    if case.sha256 != expected_sha256:
        raise ValueError("Original configuration SHA-256 does not match the rollback record")
    return case
