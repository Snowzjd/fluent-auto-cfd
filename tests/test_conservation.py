"""Signed V221 report samples and deliberately perturbed offline balances."""
import json

import pytest

from fluent_cfd.config.migrations import upgrade_v1
from fluent_cfd.config.models import CaseConfig
from fluent_cfd.monitoring.conservation import audit_balance


@pytest.fixture
def base():
    case = upgrade_v1()
    z = case.zones.model_dump(mode="json")
    owners = {"walls_annulus_fluid": ["annulus_fluid"], "exterior:tube_wall": ["tube_wall"]}
    for side in ("hot", "cold"):
        row = z[side]
        cell = row["cell"]
        owners.update({row["inlet"]: [cell], row["outlet"]: [cell],
                       row["wall"]: [cell, z["solid"]], row["shadow"]: [z["solid"], cell]})
    # V221 double-pipe iteration 1000. Bulk and wall temperatures are fixtures.
    sample = {
        "iteration": 1000, "hot_m_in": .0025047222, "hot_m_out": -.0025047222,
        "hot_e_in": 157.14301, "hot_e_out": -148.28067, "hot_p_in": 1.4820805, "hot_p_out": 0,
        "hot_t_in": 313.15, "hot_t_out": 312.30601, "hot_t_bulk": 312.5, "hot_t_wall": 305,
        "hot_q_wall": -8.8623471, "hot_q_shadow": 8.8623471,
        "cold_m_in": .0061052603, "cold_m_out": -.0061052603,
        "cold_e_in": -127.68048, "cold_e_out": 118.81813, "cold_p_in": 2.1711219, "cold_p_out": 0,
        "cold_t_in": 293.15, "cold_t_out": 293.49634, "cold_t_bulk": 293.4, "cold_t_wall": 304,
        "cold_q_wall": 8.8623471, "cold_q_shadow": -8.8623471, "solid_t_bulk": 304.5,
        "insulated:walls_annulus_fluid": 0, "insulated:exterior:tube_wall": 0,
    }
    return sample, case, {"zones": z, "owners": owners, "volumes_m3": {}}


def test_double_pipe_native_port_balance_and_temperature_duty(base):
    row, case, args = base
    report = audit_balance(row, case, **args)
    assert report["passed"] and report["advective_required"]
    assert report["residual_w"] == pytest.approx(
        {"hot": -7.1e-6, "cold": -2.9e-6, "solid": 0, "global": -1e-5})
    assert report["wall_mismatch"] == pytest.approx({"hot": .0024558204, "cold": .0022031913})
    assert report["storage_w"] == {"hot": 0, "cold": 0, "solid": 0}
    assert report["precision_w"]["global"] >= abs(report["residual_w"]["global"])
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize(("edits", "failed"), [
    ({"hot_e_in": 158.14301, "cold_e_in": -128.68048}, "hot_energy"),
    ({"hot_q_shadow": -8.8623471, "cold_q_shadow": 8.8623471}, "hot_wall_shadow"),
    ({"insulated:walls_annulus_fluid": 1, "insulated:exterior:tube_wall": -1}, "insulated"),
    ({"hot_m_out": -.002}, "hot_mass"),
    ({"cold_m_in": -.0061052603, "cold_m_out": .0061052603}, "cold_flow_direction"),
    ({"hot_t_out": 313.15}, "hot_wall_duty"),
    ({"hot_t_out": 312.313, "cold_t_out": 293.4994}, "advective_balance"),
])
def test_errors_cannot_hide_behind_global_cancellation(base, edits, failed):
    row, case, args = base
    report = audit_balance({**row, **edits}, case, **args)
    assert not report["passed"] and not report["checks"][failed]


@pytest.fixture
def short_channel(base):
    # Native MC solve values with generic test zone aliases.
    row, case, args = base
    row.update(hot_e_in=4.5119026, hot_e_out=-4.4617541, hot_t_out=312.9947,
               cold_e_in=-1.5063423, cold_e_out=1.4561937, cold_t_out=293.3051,
               hot_m_in=7.18704e-5, hot_m_out=-7.18704e-5,
               cold_m_in=7.18704e-5, cold_m_out=-7.18704e-5,
               hot_q_wall=-.050148575, hot_q_shadow=.050148575,
               cold_q_wall=.050148575, cold_q_shadow=-.050148575)
    args["zones"]["periodic"] = ["cold_span_minus"]
    args["owners"]["cold_span_minus"] = ["annulus_fluid"] * 2
    row["periodic_mass:cold_span_minus"] = 2.8940173e-22
    row["periodic:cold_span_minus"] = 0
    data = case.model_dump(mode="json")
    data["zones"] = args["zones"]
    data["criteria"]["advective_check"] = "diagnostic"
    return row, CaseConfig.model_validate(data), args


def test_short_channel_uses_wall_and_port_heat_not_only_advection(short_channel):
    row, case, args = short_channel
    report = audit_balance(row, case, **args)
    assert report["passed"] and not report["advective_required"]
    assert report["wall_mismatch"] == pytest.approx({"hot": .06922020, "cold": .07041889})
    assert report["energy_error"]["hot"] < 2e-6
    stricter = case.model_dump(mode="json")
    stricter["criteria"]["advective_check"] = "required"
    assert not audit_balance(row, CaseConfig.model_validate(stricter), **args)["passed"]
    assert not audit_balance(dict(row, hot_e_out=-4.45), case, **args)["passed"]


@pytest.mark.parametrize("key", ["periodic_mass:cold_span_minus", "periodic:cold_span_minus"])
def test_periodic_requires_both_zero_span_flux_reports(short_channel, key):
    row, case, args = short_channel
    row[key] = .01
    assert not audit_balance(row, case, **args)["passed"]
    row[key] = None
    with pytest.raises(ValueError, match="periodic"):
        audit_balance(row, case, **args)


def test_ownership_and_input_contract(base):
    row, case, args = base
    with pytest.raises(ValueError, match="hot_q_shadow"):
        audit_balance(dict(row, hot_q_shadow=float("nan")), case, **args)
    wrong = case.model_dump(mode="json")
    wrong["physics"]["exterior_heat_flux_w_m2"] = 1
    with pytest.raises(ValueError, match="adiabatic"):
        audit_balance(row, CaseConfig.model_validate(wrong), **args)
    wrong = case.model_dump(mode="json")
    wrong["materials"]["fluid"]["specific_heat_j_kg_k"] = {
        "temperature_k": [280, 330], "values": [4200, 4180]}
    with pytest.raises(ValueError, match="temperature-dependent"):
        audit_balance(row, CaseConfig.model_validate(wrong), **args)
    args["owners"]["inner_tube_interface-shadow"].reverse()
    with pytest.raises(ValueError, match="ownership"):
        audit_balance(row, case, **args)


@pytest.fixture
def transient(base):
    # Constructed time history with known heat capacities of 4, 10 and 1 J/K.
    row, case, args = base
    raw = case.model_dump(mode="json")
    raw["control"] = {"mode": "transient", "scheme": "first-order-implicit",
                      "time_step_s": .001, "steps": 3, "inner_iterations": 160}
    case = CaseConfig.model_validate(raw)
    args["volumes_m3"] = {"hot": 4 / (998.2 * 4182), "cold": 10 / (998.2 * 4182),
                          "solid": 1 / (2719 * 871)}
    row.update(step=1, time_s=.001, dt_s=.001, hot_e_in=157, hot_e_out=-157,
               cold_e_in=-127, cold_e_out=127, hot_q_wall=-60, hot_q_shadow=60,
               cold_q_wall=75, cold_q_shadow=-75, hot_t_bulk=313.135,
               cold_t_bulk=293.1575, solid_t_bulk=303.135)
    return row, case, args


def test_storage_is_signed_and_step_local(transient):
    first, case, args = transient
    second = dict(first, step=2, time_s=.002, hot_t_bulk=313.12,
                  cold_t_bulk=293.165, solid_t_bulk=303.12)
    for row, previous in ((first, None), (second, first)):
        report = audit_balance(row, case, **args, previous=previous)
        assert report["passed"] and not report["advective_required"]
        assert report["storage_w"] == pytest.approx({"hot": -60, "cold": 75, "solid": -15})
        assert report["energy_error"]["global"] < 1e-10
    bad = audit_balance(dict(second, solid_t_bulk=303.135), case, **args, previous=first)
    assert not bad["checks"]["solid_energy"] and not bad["checks"]["global_energy"]
    with pytest.raises(ValueError, match="previous"):
        audit_balance(second, case, **args)
    with pytest.raises(ValueError, match="clock"):
        audit_balance(second, case, **args, previous=dict(first, time_s=.0009))
    args["volumes_m3"]["cold"] = 0
    with pytest.raises(ValueError, match="volume"):
        audit_balance(first, case, **args)


def test_temperature_rounding_can_make_an_apparent_closure_unresolved(transient):
    row, case, args = transient
    for key in ("hot_q_wall", "hot_q_shadow", "cold_q_wall", "cold_q_shadow"):
        row[key] /= 100
    row.update(hot_t_bulk=313.14985, cold_t_bulk=293.150075, solid_t_bulk=303.14985)
    report = audit_balance(row, case, **args)
    assert report["energy_error"]["cold"] < 1e-8
    assert report["precision_status"]["cold"] == "unresolved"
    assert not report["passed"]


def test_no_exchange_has_no_relative_reference(base):
    row, case, args = base
    for side in ("hot", "cold"):
        row[side + "_e_out"] = -row[side + "_e_in"]
        row[side + "_q_wall"] = row[side + "_q_shadow"] = 0
    report = audit_balance(row, case, **args)
    assert report["energy_error"]["global"] is None
    assert not report["passed"]


@pytest.mark.parametrize("relative",[.001,.005])
@pytest.mark.parametrize("field,delta",[
    ("insulated:walls_annulus_fluid",1.e-4),("insulated:exterior:tube_wall",-1.e-4),
    ("periodic:cold_span_minus",1.e-4),("periodic_mass:cold_span_minus",1.e-9)])
def test_raw_boundary_disagreement_blocks_even_when_both_states_balance(short_channel,relative,field,delta):
    from fluent_cfd.monitoring.reopen import compare
    original,case,args=short_channel
    altered={**original,field:original[field]+delta}
    assert audit_balance(altered,case,**args)["passed"]
    result=compare(original,altered,case,zones=args["zones"],owners=args["owners"],geometry=args,relative=relative)
    assert not result["passed"] and result["checks"][field] is False
    assert result["errors"][field]==pytest.approx(abs(delta))


def test_roundoff_in_periodic_mass_is_not_a_difference(short_channel):
    from fluent_cfd.monitoring.reopen import compare
    original,case,args=short_channel
    field="periodic_mass:cold_span_minus"
    changed={**original,field:-1.e-22}
    assert compare(original,changed,case,zones=args["zones"],owners=args["owners"],geometry=args)["passed"]
    with pytest.raises(ValueError,match="periodic_mass"):
        compare({**original,field:False},changed,case,zones=args["zones"],owners=args["owners"],geometry=args)
