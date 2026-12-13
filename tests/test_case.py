import json
from pathlib import Path

import pytest

from fluent_cfd.physics.case import load_case, reference_values


EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "double_pipe_cht.json"


def test_example_matches_installed_case_and_returns_independent_copies():
    case = load_case(EXAMPLE)
    assert case == load_case()
    assert case["name"] == "DOUBLE-PIPE-CHT"
    assert case["mesh_sha256"] == "46a515d0046b8a97e113948bf489c202114e41fa17273b4438e1cfae5bac9948"
    assert case["hot"]["initial_temperature_k"] == 313.15
    assert case["cold"]["initial_temperature_k"] == 293.15
    assert case["solid"]["initial_temperature_k"] == 303.15
    assert case["solver"]["first_order_iterations"] == 100
    assert case["solver"]["second_order_max_iterations"] == 900

    case["materials"]["water"]["density_kg_m3"] = 0
    assert load_case()["materials"]["water"]["density_kg_m3"] == 998.2


@pytest.mark.parametrize(
    ("before", "after", "error"),
    [
        ('"name": "DOUBLE-PIPE-CHT"', '"name": "alternative"', r"\$\.name"),
        ('"length_m": 0.02', '"diameter_m": 0.02', r"unknown=.*diameter_m"),
        ('"length_m": 0.02', '"length_m": 0.02, "length_m": 0.02', r"duplicate JSON key 'length_m'"),
        ('"outlet_gauge_pressure_pa": 0.0', '"outlet_gauge_pressure_pa": false', r"outlet_gauge_pressure_pa"),
        ('"energy": true', '"energy": 1', r"solver\.energy"),
        ('"inlet_velocity_m_s": 0.05', '"inlet_velocity_m_s": 0.050000000000000000001', r"inlet_velocity_m_s"),
        ('"inlet_velocity_m_s": 0.05', '"inlet_velocity_m_s": 1e999', r"inlet_velocity_m_s"),
        ('"inlet_velocity_m_s": 0.05', '"inlet_velocity_m_s": NaN', r"non-finite JSON number NaN"),
        ('"inlet_velocity_m_s": 0.05', '"inlet_velocity_m_s": Infinity', r"non-finite JSON number Infinity"),
    ],
)
def test_invalid_case_json_is_rejected(tmp_path, before, after, error):
    proposed = tmp_path / "case.json"
    good = EXAMPLE.read_text(encoding="utf-8")
    assert before in good
    proposed.write_text(good.replace(before, after, 1), encoding="utf-8")
    with pytest.raises(ValueError, match=error):
        load_case(proposed)


def test_case_keys_may_be_reordered(tmp_path):
    proposed = tmp_path / "equivalent-case.json"
    proposed.write_text(json.dumps(load_case(), sort_keys=True), encoding="utf-8")
    assert load_case(proposed) == load_case()


def test_reference_values_use_mesh_areas_and_nominal_hydraulic_diameters():
    reference = reference_values()
    assert reference["hot"] == pytest.approx({
        "inlet_area_m2": 5.01847758487e-5,
        "mass_flow_kg_s": 0.002504722162608617,
        "hydraulic_diameter_m": 0.008,
        "reynolds": 398.085742771685,
    })
    assert reference["cold"] == pytest.approx({
        "inlet_area_m2": 1.22325391131e-4,
        "mass_flow_kg_s": 0.00610526027134821,
        "hydraulic_diameter_m": 0.006,
        "reynolds": 298.5643070787637,
    })
