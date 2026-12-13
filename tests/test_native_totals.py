import pytest

from fluent_cfd.monitoring import collect, reopened
from test_collector import _reports, _steady, _transient, setup


def _with_net(source, quantity, replacement):
    command = {"mass": "mass-flow", "heat": "heat-transfer"}[quantity]
    before, marker, after = source.partition(f"> /report/fluxes/{command} yes no\n")
    assert marker and "Net 0\n" in after
    return before + marker + after.replace("Net 0\n", replacement, 1)


@pytest.mark.parametrize("quantity", ["mass", "heat"])
@pytest.mark.parametrize("replacement", [
    "", "Net 0\nNet 0\n", "Net 0\nNet 0 extra\n", "Net 0\nNet\n",
    "Net NaN\n", "Net -Inf\n", "Net 1e309\n", "Net 1e-999\n", "Net 0.01\n",
])
def test_rejects_invalid_native_net(setup, quantity, replacement):
    steady, _, zones = setup
    source = _with_net(_steady(zones, [1, 2]), quantity, replacement)
    with pytest.raises(ValueError, match=rf"{quantity} flux .*Net"):
        collect(source, steady, zones, stop=2)


@pytest.mark.parametrize("role", ["wall", "shadow", "insulated"])
def test_requires_zero_mass_flux_at_walls(setup, role):
    steady, _, zones = setup
    zone = zones["insulated"][0] if role == "insulated" else zones["hot"][role]
    source = _steady(zones, [1, 2]).replace(f"{zone} -0\n", f"{zone} 1e-20\n", 1)
    with pytest.raises(ValueError, match="mass flux for wall .* must be zero"):
        collect(source, steady, zones, stop=2)


def test_includes_wall_and_shadow_heat_and_ignores_interior_and_periodic_flux(setup):
    steady, _, zones = setup
    source = _with_net(_steady(zones, [1, 2]), "mass", "interior-1 4.5\nNet -0\n")
    source = _with_net(source, "heat", "interior-1 120\nNet 10\n")
    for zone, original, updated in (
        (zones["hot"]["wall"], -2, -3),
        (zones["hot"]["shadow"], 2, 4),
        (zones["cold"]["wall"], 2, 6),
        (zones["cold"]["shadow"], -2, -3),
        (zones["insulated"][0], 0, 6),
    ):
        source = source.replace(f"{zone} {original}\n", f"{zone} {updated}\n", 1)
    _, (sample,) = collect(source, steady, zones, stop=2)
    assert sample["periodic:external-periodic"] == -0.75
    assert sample["periodic_mass:external-periodic"] == -0.055
    assert sample["insulated:" + zones["insulated"][0]] == 6
    assert "Net" not in sample


@pytest.mark.parametrize(("quantity", "accepted", "rejected"), [
    ("mass", "2e-8", "2.0000001e-8"),
    ("heat", "6.7e-6", "6.7000001e-6"),
])
def test_native_net_uses_eight_significant_digits(setup, quantity, accepted, rejected):
    steady, _, zones = setup
    source = _steady(zones, [1, 2])
    collect(_with_net(source, quantity, f"Net {accepted}\n"), steady, zones, stop=2)
    with pytest.raises(ValueError, match=rf"{quantity} flux Net disagrees"):
        collect(_with_net(source, quantity, f"Net {rejected}\n"), steady, zones, stop=2)


def test_native_net_contributes_its_own_rounding_bound(setup):
    steady, _, zones = setup
    source = _steady(zones, [1, 2])
    for zone, original, updated in (
        (zones["hot"]["inlet"], "0.1", "1"),
        (zones["hot"]["outlet"], "-0.1", "-1"),
        (zones["cold"]["inlet"], "0.2", "8e-15"),
        (zones["cold"]["outlet"], "-0.2", "0"),
    ):
        source = source.replace(f"{zone} {original}\n", f"{zone} {updated}\n", 1)
    collect(_with_net(source, "mass", "Net 1.0000001e-7\n"), steady, zones, stop=2)
    with pytest.raises(ValueError, match="mass flux Net disagrees"):
        collect(_with_net(source, "mass", "Net 1.0000002e-7\n"), steady, zones, stop=2)


def test_net_in_resumed_transient_is_validated(setup):
    _, transient, zones = setup
    source = _with_net(_transient(zones, 2, [3, 4, 5]), "mass", "Net -0.001\n")
    with pytest.raises(ValueError, match="mass flux Net disagrees"):
        collect(source, transient, zones, start=1, previous_iteration=3)


def test_net_in_reopen_is_validated(setup):
    _, transient, zones = setup
    source = (
        '> /file/read-case-data "final.cas.h5"\nReading "final.dat.h5"\n'
        "CFD_TIME 0.002\nCFD_DT 0.001\nCFD_TSTEP 2\n"
        + _with_net(_reports(zones), "heat", "")
    )
    with pytest.raises(ValueError, match="heat flux report row for Net"):
        reopened(source, transient, zones)


def test_cannot_treat_net_as_a_boundary_zone(setup):
    steady, _, zones = setup
    zones["hot"]["wall"] = "Net"
    with pytest.raises(ValueError, match="Boundary zone Net is ambiguous"):
        collect(_steady(zones, [1, 2]), steady, zones, stop=2)
