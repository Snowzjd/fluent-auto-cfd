import re

import pytest

from fluent_cfd.config.migrations import upgrade_v1
from fluent_cfd.config.models import CaseConfig
from fluent_cfd.physics.initialization import audit_initialization, initialization_commands


_SEPARATOR = "-------------------------------- --------------------\n"


@pytest.fixture
def tpms():
    raw = upgrade_v1().model_dump(mode="json")
    zones = {side: {"cell": side, "inlet": f"{side}_inlet", "outlet": f"{side}_outlet",
                    "wall": f"if_{side}_solid:1", "shadow": f"if_{side}_solid:1-shadow"}
             for side in ("hot", "cold")}
    zones.update(solid="solid", insulated=["hot_outer_walls", "cold_outer_walls", "solid_outer_walls:1"], periodic=[])
    bounds = {"x": [0.3431, 0.3481], "y": [-0.0031, 0.0019], "z": [0.0, 0.005]}
    raw.update(zones=zones)
    raw["mesh"].update(extents_m=bounds, max_equivolume_skew=0.90, max_aspect_ratio=170)
    raw["hot"].update(axis="-x", inlet_area_m2=4.9499819e-6)
    raw["cold"].update(axis="+x", inlet_area_m2=4.9500593e-6)
    mesh = {"extents_m": bounds, "total_volume_m3": 1.25e-7}
    rows = {
        "minimum hot cold solid () temperature no": "solid 303.15\ncold 293.15\nhot 313.15\nNet 293.15",
        "maximum hot cold solid () temperature no": "solid 303.15\ncold 293.15\nhot 313.15\nNet 313.15",
        "maximum hot cold () velocity-magnitude no": "hot 0\ncold -0.\nNet 0",
        "minimum hot cold () pressure no": "cold 0\nhot 0\nNet 0",
        "maximum hot cold () pressure no": "hot 0\ncold 0\nNet 0",
        "volume hot cold solid () no": "solid 7.3242729e-08\ncold 2.5924643e-08\nhot 2.5832628e-08\nNet 1.25e-07",
        "maximum hot cold solid () cell-equivolume-skew no": "solid 0.89\ncold 0.63\nhot 0.55\nNet 0.89",
    }
    surfaces = {
        "area hot_inlet () no": "hot_inlet 4.9499819e-06",
        "area cold_inlet () no": "cold_inlet 4.9500593e-06",
        "area if_hot_solid:1 () no": "if_hot_solid:1 6.4574482e-05",
        "area if_cold_solid:1 () no": "if_cold_solid:1 6.4729369e-05",
        "area-weighted-avg hot_inlet () x-coordinate no": "hot_inlet 0.3480697",
        "area-weighted-avg hot_outlet () x-coordinate no": "hot_outlet 0.34313239",
        "area-weighted-avg cold_inlet () x-coordinate no": "cold_inlet 0.34313114",
        "area-weighted-avg cold_outlet () x-coordinate no": "cold_outlet 0.34806841",
    }
    volume_headers = (
        "Min\nStatic Temperature [K]\n", "Max\nStatic Temperature [K]\n", "Max\nVelocity Magnitude [m/s]\n",
        "Min\nStatic Pressure [Pa]\n", "Max\nStatic Pressure [Pa]\n", "Total Volume [m^3]\n",
        "Max\nCell Equivolume Skew\n",
    )
    text = """
> /mesh/quality
Minimum Orthogonal Quality =  1.79408e-01 cell 8211 on zone 352
Maximum Aspect Ratio =  1.64326e+02 cell 50581 on zone 352
> /solve/initialize/set-defaults/pressure 0.
> /solve/initialize/set-defaults/x-velocity 0
> /solve/initialize/set-defaults/y-velocity 0
> /solve/initialize/set-defaults/z-velocity 0
> /solve/initialize/set-defaults/temperature 303.15
> /solve/initialize/initialize-flow
> /solve/patch hot () temperature 313.15
> /solve/patch cold () temperature 293.15
"""
    for (command, body), title in zip(rows.items(), volume_headers, strict=True):
        entries, net = body.rsplit("\n", 1)
        text += f"> /report/volume-integrals/{command}\n\n{title}{_SEPARATOR}{entries}\n{_SEPARATOR}{net}\n"
    for command, body in surfaces.items():
        title = "Area [m^2]\n" if command.startswith("area ") else "Area-Weighted Average\nX-Coordinate [m]\n"
        text += f"> /report/surface-integrals/{command}\n\n{title}{_SEPARATOR}{body}\n"
    return text, raw, zones, mesh


def test_commands_match_native_v221_and_define_zero_field_defaults(tpms):
    _, raw, zones, _ = tpms
    commands = initialization_commands(CaseConfig.model_validate(raw), zones)
    assert commands[:8] == [
        "/solve/initialize/set-defaults/pressure 0",
        "/solve/initialize/set-defaults/x-velocity 0",
        "/solve/initialize/set-defaults/y-velocity 0",
        "/solve/initialize/set-defaults/z-velocity 0",
        "/solve/initialize/set-defaults/temperature 303.15",
        "/solve/initialize/initialize-flow",
        "/solve/patch hot () temperature 313.15",
        "/solve/patch cold () temperature 293.15",
    ]
    assert "/report/volume-integrals/volume hot cold solid () no" in commands
    assert "/report/surface-integrals/area if_hot_solid:1 () no" in commands
    assert "/report/surface-integrals/area-weighted-avg hot_outlet () x-coordinate no" in commands
    assert not any(command.startswith(("/file/", "/define/", "/solve/iterate")) for command in commands)
    raw["mesh"]["max_equivolume_skew"] = None
    assert not any("equivolume-skew" in command for command in initialization_commands(CaseConfig.model_validate(raw), zones))


def test_audit_reads_interior_tpms_port_positions_and_mesh_metrics(tpms):
    text, raw, zones, mesh = tpms
    result = audit_initialization(text.replace("\n", "\r\n"), CaseConfig.model_validate(raw), zones, mesh)
    assert result["passed"] and result["iteration"] == 0
    assert result["volumes_m3"] == pytest.approx({"hot": 2.5832628e-8, "cold": 2.5924643e-8, "solid": 7.3242729e-8})
    assert result["inlet_area_m2"] == pytest.approx({"hot": 4.9499819e-6, "cold": 4.9500593e-6})
    assert result["wall_area_m2"] == pytest.approx({"hot": 6.4574482e-5, "cold": 6.4729369e-5})
    assert result["port_coordinates_m"]["hot"] == {"inlet": 0.3480697, "outlet": 0.34313239}
    assert result["temperatures_k"] == {"hot": 313.15, "cold": 293.15, "solid": 303.15}
    assert result["max_equivolume_skew"] == 0.89
    assert result["max_aspect_ratio"] == 164.326


def test_near_zero_coordinates_and_absent_optional_limits(tpms):
    text, raw, zones, mesh = tpms
    text = text.replace("x-coordinate", "z-coordinate").replace("X-Coordinate [m]", "Z-Coordinate [m]")
    text = re.sub(r"(?ms)^> /report/volume-integrals/maximum [^\n]* cell-equivolume-skew no\n.*?(?=^>)", "", text)
    for before, after in {"0.3480697": "0.005", "0.34313239": "-2e-19",
                          "0.34313114": "-3e-18", "0.34806841": "0.005"}.items():
        text = text.replace(before, after)
    raw["hot"]["axis"], raw["cold"]["axis"] = "-z", "+z"
    raw["mesh"].update(max_aspect_ratio=None, max_equivolume_skew=None)
    assert audit_initialization(text, CaseConfig.model_validate(raw), zones, mesh)["passed"]


@pytest.mark.parametrize(("before", "after", "message"), [
    ("> /solve/initialize/initialize-flow", "> /solve/dual-time-iterate 1 20\n> /solve/initialize/initialize-flow", "zero-iteration"),
    ("temperature 303.15", "temperature 303.1", "Unexpected Fluent initialization command"),
    ("/solve/patch cold () temperature 293.15", "/solve/patch hot () temperature 293.15", "Unexpected Fluent initialization command"),
    ("solid 303.15", "solid 303.14", "initial temperature extrema"),
    ("cold -0.", "cold 0.004", "Nonzero initial speed"),
    (f"hot 0\n{_SEPARATOR}Net 0", f"hot 3\n{_SEPARATOR}Net 0", "Nonzero initial pressure"),
    ("hot 2.5832628e-08", "hot 2.5802628e-08", "volumes"),
    ("Net 1.25e-07", "Net 1.26e-07", "volumes"),
    ("hot_inlet 4.9499819e-06", "hot_inlet 4.9500019e-06", "configured area"),
    ("if_hot_solid:1 6.4574482e-05", "if_hot_solid:1 0", "Nonpositive"),
    ("hot_outlet 0.34313239", "hot_outlet 0.34", "outside the mesh extent"),
    ("hot_outlet 0.34313239", "hot_outlet 0.34808", "contradicts flow direction"),
    ("cold_outlet 0.34806841", "cold_outlet 0.34313114", "contradicts flow direction"),
    ("solid 0.89", "solid 0.92", "equivolume skew"),
    ("Net 0.89", "Net 0.85", "equivolume skew"),
    ("1.64326e+02", "1.84326e+02", "maximum aspect ratio"),
    ("Maximum Aspect Ratio =  1.64326e+02 cell 50581 on zone 352", "", "maximum aspect ratio"),
])
def test_audit_rejects_wrong_native_measurements(tpms, before, after, message):
    text, raw, zones, mesh = tpms
    assert before in text
    with pytest.raises(ValueError, match=message):
        audit_initialization(text.replace(before, after, 1), CaseConfig.model_validate(raw), zones, mesh)


@pytest.mark.parametrize(("before", "after", "message"), [
    (f"Area [m^2]\n{_SEPARATOR}if_hot_solid:1", f"Area [mm^2]\n{_SEPARATOR}if_hot_solid:1", "aggregation or unit"),
    ("Static Temperature [K]", "Static Temperature [C]", "aggregation or unit"),
    ("Velocity Magnitude [m/s]", "X-Velocity [m/s]", "aggregation or unit"),
    ("Static Pressure [Pa]", "Static Pressure [kPa]", "aggregation or unit"),
    ("Total Volume [m^3]", "Total Volume [mm^3]", "aggregation or unit"),
    ("Max\nCell Equivolume Skew", "Max\nCell Equivolume Skew [deg]", "aggregation or unit"),
    ("Min\nStatic Temperature", "Max\nStatic Temperature", "aggregation or unit"),
    ("Area-Weighted Average", "Mass-Weighted Average", "aggregation or unit"),
    ("X-Coordinate [m]", "Z-Coordinate [m]", "aggregation or unit"),
    ("Net 293.15", "Net 303.15", "Net disagrees"),
    ("Net 293.15", "", "row count"),
    ("Net 293.15", "Net 293.15\nNet NaN", "row count"),
    ("Net 293.15", "Net 1e309", "non-finite Net"),
    ("cold 293.15\nhot 313.15", "hot 293.15\nhot 313.15", "duplicate Fluent report row"),
    ("hot_inlet 4.9499819e-06", "unknown 4.9499819e-06", "Fluent report row"),
    ("hot_inlet 4.9499819e-06", "hot_inlet 4.9499819e-06\nhot_inlet NaN", "row count"),
    ("hot_inlet 4.9499819e-06", "hot_inlet 4.9499819e-06\nNet 4.9499819e-06", "row count"),
    ("area-weighted-avg hot_inlet", "mass-weighted-avg hot_inlet", "Unexpected Fluent initialization report command"),
    ("Maximum Aspect Ratio =  1.64326e+02", "Maximum\tAspect Ratio = NaN\nMaximum Aspect Ratio =  1.64326e+02",
     "ambiguous maximum aspect ratio"),
])
def test_tables_must_report_native_si_headers_and_exact_rows(tpms, before, after, message):
    text, raw, zones, mesh = tpms
    assert before in text
    with pytest.raises(ValueError, match=message):
        audit_initialization(text.replace(before, after, 1), CaseConfig.model_validate(raw), zones, mesh)


def test_duplicate_report_command_is_rejected_even_with_a_malformed_table(tpms):
    text, raw, zones, mesh = tpms
    with pytest.raises(ValueError, match="repeated .* Fluent report"):
        audit_initialization(text + "> /report/surface-integrals/area hot_inlet () no\ninvalid\n",
                             CaseConfig.model_validate(raw), zones, mesh)
def test_area_tolerance_and_mesh_volume_from_independent_gate(tpms):
    text, raw, zones, mesh = tpms
    within = text.replace("hot_inlet 4.9499819e-06", "hot_inlet 4.9499899e-06")
    case = CaseConfig.model_validate(raw)
    assert audit_initialization(within, case, zones, mesh)["passed"]
    with pytest.raises(ValueError, match="checked total mesh volume"):
        audit_initialization(within, case, zones, dict(mesh, total_volume_m3=1.2e-7))


def test_given_nonzero_initial_conditions_or_unsafe_zone_are_rejected(tpms):
    _, raw, zones, _ = tpms
    raw["numerics"]["initial_velocity_m_s"] = 0.001
    with pytest.raises(ValueError, match="zero initial"):
        initialization_commands(CaseConfig.model_validate(raw), zones)
    raw["numerics"]["initial_velocity_m_s"] = 0
    case = CaseConfig.model_validate(raw)
    zones["hot"]["inlet"] = "invalid name"
    with pytest.raises(ValueError, match="unsafe Fluent zone name"):
        initialization_commands(case, zones)
