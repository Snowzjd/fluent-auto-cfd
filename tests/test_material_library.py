import json

import pytest
from pydantic import ValidationError

from fluent_cfd.physics.case import load_case
from fluent_cfd.physics.material_library import Material, builtin_materials


def _material_data(**overrides):
    return {
        "kind": "fluid",
        "fluent_name": "test-fluid_1",
        "density_kg_m3": 1000,
        "specific_heat_j_kg_k": 700,
        "thermal_conductivity_w_m_k": 0.6,
        "dynamic_viscosity_pa_s": 0.001,
        **overrides,
    }


def _cp_table():
    return {"temperature_k": [280, 300, 330], "values": [500, 700, 400]}


def test_builtins_use_the_double_pipe_baseline():
    materials = builtin_materials()
    baseline = load_case()["materials"]
    assert set(materials) == set(baseline) == {"water", "aluminum"}
    assert materials["water"].kind == "fluid"
    assert materials["aluminum"].kind == "solid"
    assert materials["aluminum"].dynamic_viscosity_pa_s is None
    for key, material in materials.items():
        assert material.valid_temperature_k is None
        assert material.source
        assert {"fluent_name": material.fluent_name, **material.constants()} == baseline[key]
        assert material.at(303.15) == material.constants()
    assert materials["water"].enthalpy_delta(293.15, 313.15) == pytest.approx(83640)
    assert materials["aluminum"].enthalpy_delta(310, 300) == -8710
    materials.pop("water")
    assert "water" in builtin_materials()


def test_tables_interpolate_and_integrate_through_knots():
    model = Material.model_validate(
        _material_data(
            specific_heat_j_kg_k=_cp_table(),
            density_kg_m3={"temperature_k": [280, 330], "values": [1000, 950]},
        ),
        strict=True,
    )
    assert model.at(290) == pytest.approx({
        "density_kg_m3": 990,
        "specific_heat_j_kg_k": 600,
        "thermal_conductivity_w_m_k": 0.6,
        "dynamic_viscosity_pa_s": 0.001,
    })
    for temperature_k, cp in [(280, 500), (300, 700), (330, 400)]:
        assert model.at(temperature_k)["specific_heat_j_kg_k"] == cp
    assert model.enthalpy_delta(290, 320) == pytest.approx(18_500)
    assert model.enthalpy_delta(320, 290) == pytest.approx(-18_500)
    assert model.enthalpy_delta(300, 300) == 0
    assert model.enthalpy_delta(280, 330) == pytest.approx(28_500)
    with pytest.raises(ValueError, match="temperature-dependent"):
        model.constants()


def test_strict_json_round_trip_and_nested_immutability():
    data = _material_data(
        specific_heat_j_kg_k=_cp_table(),
        source="Example measurements",
        valid_temperature_k=[285, 325],
    )
    model = Material.model_validate(data, strict=True)
    assert model == Material.model_validate_json(model.model_dump_json(), strict=True)
    assert model == Material.model_validate(json.loads(model.model_dump_json()), strict=True)
    data["specific_heat_j_kg_k"]["values"][0] = 900
    data["valid_temperature_k"][0] = 290
    assert model.specific_heat_j_kg_k.values[0] == 500
    assert model.valid_temperature_k == (285, 325)
    with pytest.raises(ValidationError, match="frozen"):
        model.density_kg_m3 = 1020
    with pytest.raises(ValidationError, match="frozen"):
        model.specific_heat_j_kg_k.values = (1, 2, 3)


def test_material_temperature_limits_apply_even_to_constants():
    model = Material.model_validate(_material_data(valid_temperature_k=[285, 325]), strict=True)
    assert model.at(285) == model.at(325) == model.constants()
    with pytest.raises(ValueError, match="outside material range"):
        model.at(280)
    with pytest.raises(ValueError, match="outside material range"):
        model.enthalpy_delta(330, 330)


def test_tables_do_not_extrapolate():
    model = Material.model_validate(
        _material_data(
            specific_heat_j_kg_k=_cp_table(),
            thermal_conductivity_w_m_k={"temperature_k": [290, 320], "values": [0.5, 0.7]},
        ),
        strict=True,
    )
    with pytest.raises(ValueError, match="outside table range"):
        model.at(280)
    assert model.enthalpy_delta(280, 290) == 5500
    with pytest.raises(ValueError, match="outside table range"):
        model.enthalpy_delta(330, 331)


@pytest.mark.parametrize("value", [True, "300", float("nan"), float("inf"), 0, -1])
def test_invalid_query_temperatures_are_rejected(value):
    model = builtin_materials()["water"]
    with pytest.raises(ValueError):
        model.at(value)
    with pytest.raises(ValueError):
        model.enthalpy_delta(300, value)


@pytest.mark.parametrize(
    "overrides",
    [
        {"density_kg_m3": 0},
        {"density_kg_m3": -1},
        {"density_kg_m3": float("nan")},
        {"density_kg_m3": float("inf")},
        {"density_kg_m3": True},
        {"density_kg_m3": "998.2"},
        {"thermal_conductivity_w_m_k": None},
        {"dynamic_viscosity_pa_s": None},
        {"kind": "solid"},
        {"kind": "gas"},
        {"fluent_name": "water liquid"},
        {"fluent_name": "water/liquid"},
        {"fluent_name": "wäter"},
        {"fluent_name": "water\n"},
        {"fluent_name": "-water"},
        {"source": 12},
        {"unit": "SI"},
        {"valid_temperature_k": [280]},
        {"valid_temperature_k": [330, 280]},
        {"valid_temperature_k": [280, 280]},
        {"valid_temperature_k": [0, 280]},
        {"valid_temperature_k": [True, 330]},
        {"valid_temperature_k": [280, "330"]},
    ],
)
def test_invalid_material_fields_are_rejected(overrides):
    with pytest.raises(ValidationError):
        Material.model_validate(_material_data(**overrides), strict=True)


@pytest.mark.parametrize(
    "table",
    [
        {"temperature_k": [280], "values": [500]},
        {"temperature_k": [280, 300], "values": [500, 600, 700]},
        {"temperature_k": [280, 300, 300], "values": [500, 600, 700]},
        {"temperature_k": [280, 330, 300], "values": [500, 600, 700]},
        {"temperature_k": [280, float("inf")], "values": [500, 700]},
        {"temperature_k": [280, "300"], "values": [500, 700]},
        {"temperature_k": [True, 300], "values": [500, 700]},
        {"temperature_k": [280, 300], "values": [500, True]},
        {"temperature_k": [280, 300], "values": [500, "700"]},
        {"temperature_k": [280, 300], "values": [500, float("nan")]},
        {"temperature_k": [280, 300], "values": [500, 0]},
        {"temperature_k": [280, 300], "values": [500, 700], "unit": "C"},
    ],
)
def test_invalid_temperature_tables_are_rejected(table):
    with pytest.raises(ValidationError):
        Material.model_validate(_material_data(specific_heat_j_kg_k=table), strict=True)


def test_table_ranges_have_a_common_domain_and_cover_an_explicit_material_range():
    with pytest.raises(ValidationError, match="common temperature interval"):
        Material.model_validate(_material_data(
            specific_heat_j_kg_k=_cp_table(),
            density_kg_m3={"temperature_k": [340, 360], "values": [950, 900]},
        ))
    with pytest.raises(ValidationError, match="covered by all"):
        Material.model_validate(_material_data(specific_heat_j_kg_k=_cp_table(), valid_temperature_k=[279, 330]))


@pytest.mark.parametrize("cp", [1e308, {"temperature_k": [280, 330], "values": [1e308, 1e308]}])
def test_enthalpy_overflow_is_rejected(cp):
    model = Material.model_validate(_material_data(specific_heat_j_kg_k=cp))
    with pytest.raises(ValueError, match="finite numeric range"):
        model.enthalpy_delta(280, 330)
