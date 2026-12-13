import pytest

from fluent_cfd.config.migrations import upgrade_v1
from fluent_cfd.config.models import CaseConfig
from fluent_cfd.monitoring.recovery import proposed, rollback, validate_change


def _changed(case, section, key, value):
    data = case.model_dump(mode="json")
    data[section][key] = value
    return CaseConfig.model_validate(data)


def test_two_attempts_document_the_only_permitted_config_changes():
    original = upgrade_v1()
    first = proposed(original, attempt=1, reason="stagnation", enabled=True)
    second = proposed(first, attempt=2, reason="oscillation", enabled=True)
    assert (original.numerics.pressure_relaxation, original.numerics.momentum_relaxation) == (0.3, 0.7)
    assert (first.numerics.pressure_relaxation, first.numerics.momentum_relaxation) == (0.18, 0.35)
    assert (second.numerics.pressure_relaxation, second.numerics.momentum_relaxation) == (0.12, 0.25)
    audit = validate_change(first, second)
    assert audit["before_sha256"] == first.sha256
    assert audit["after_sha256"] == second.sha256
    assert audit["changes"] == [
        {"field": "numerics.momentum_relaxation", "before": 0.35, "after": 0.25, "change": "modified"},
        {"field": "numerics.pressure_relaxation", "before": 0.18, "after": 0.12, "change": "modified"},
    ]
    assert original.sha256 not in (first.sha256, second.sha256)


def test_already_lower_factor_is_preserved_and_saturated_case_stops():
    before = _changed(upgrade_v1(), "numerics", "pressure_relaxation", 0.11)
    after = proposed(before, attempt=1, reason="nonconvergence", enabled=True)
    assert after.numerics.pressure_relaxation == before.numerics.pressure_relaxation
    assert after.numerics.momentum_relaxation == 0.35
    assert [change["field"] for change in validate_change(before, after)["changes"]] == ["numerics.momentum_relaxation"]
    with pytest.raises(ValueError, match="did not lower"):
        proposed(after, attempt=1, reason="nonconvergence", enabled=True)


@pytest.mark.parametrize(("attempt", "reason", "enabled", "error"), [
    (1, "stagnation", False, "explicitly enabled"),
    (1, "stagnation", 1, "explicitly enabled"),
    (0, "stagnation", True, "attempt must be 1 or 2"),
    (3, "stagnation", True, "attempt must be 1 or 2"),
    (True, "stagnation", True, "attempt must be 1 or 2"),
    (1, "license", True, "supported numerical"),
    (1, "mesh", True, "supported numerical"),
    (1, "timeout", True, "supported numerical"),
    (1, "backflow", True, "supported numerical"),
    (1, "/solve/set/under-relaxation/pressure .15", True, "supported numerical"),
])
def test_recovery_rejects_unauthorized_requests(attempt, reason, enabled, error):
    with pytest.raises(ValueError, match=error):
        proposed(upgrade_v1(), attempt=attempt, reason=reason, enabled=enabled)


@pytest.mark.parametrize(("section", "key", "value"), [
    ("mesh", "sha256", "a" * 64),
    ("hot", "inlet_temperature_k", 313.5),
    ("control", "report_every", 5),
    ("criteria", "mass_imbalance", 0.2),
    ("physics", "gravity", True),
    ("numerics", "initial_gauge_pressure_pa", 10),
])
def test_validation_rejects_relaxation_combined_with_an_out_of_scope_change(section, key, value):
    original = upgrade_v1()
    candidate = proposed(original, attempt=1, reason="divergence", enabled=True)
    with pytest.raises(ValueError, match=rf"cannot change {section}\.{key}"):
        validate_change(original, _changed(candidate, section, key, value))


def test_rollback_verifies_original_identity_and_rejects_bad_hashes():
    original = upgrade_v1()
    expected_sha = original.sha256
    first = proposed(original, attempt=1, reason="divergence", enabled=True)
    restored = rollback(original, expected_sha256=expected_sha)
    assert restored.canonical() == original.canonical()
    assert restored.sha256 == expected_sha
    with pytest.raises(ValueError, match="does not match"):
        rollback(first, expected_sha256=expected_sha)
    with pytest.raises(ValueError, match="recorded original"):
        rollback(original, expected_sha256="invalid")
    with pytest.raises(ValueError, match="can only lower"):
        validate_change(first, original)


def test_audit_guards_canonical_identity_beyond_numeric_equality():
    original = upgrade_v1()
    first = proposed(original, attempt=1, reason="divergence", enabled=True)
    candidate = _changed(first, "numerics", "initial_velocity_m_s", -0.0)
    assert first.numerics.initial_velocity_m_s == candidate.numerics.initial_velocity_m_s
    with pytest.raises(ValueError, match="outside the relaxation factors"):
        validate_change(original, candidate)
