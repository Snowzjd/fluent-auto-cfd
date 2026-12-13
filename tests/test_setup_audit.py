"""Constructed V221 text fixtures, independent of local Fluent runs and licenses."""

import pytest

from fluent_cfd.setup_audit import audit_setup


def _fixture(*, second_order=False, reverse=False):
    cells = {"inner_fluid": ("fluid", "water-liquid"), "tube_wall": ("solid", "aluminum"),
             "annulus_fluid": ("fluid", "water-liquid")}
    faces, tables, records = [], [], []
    rows = []

    def record(name, kind, body):
        records.append(f"(bc ({name} {kind} mixture) (\n{body}\n))")

    def face(name, kind, owner, table, body, other=""):
        neighbors = f"{owner} {other}".strip()
        faces.append(f"({name} {kind} {neighbors})")
        tables.append(f"{name}\nCondition   Value\n----\n{table}")
        material = cells[owner][1] if kind == "wall" else ""
        rows.append(f"{name} {kind} {material} face")
        record(name, kind, body)

    for name, (kind, mat) in cells.items():
        rows.append(f"{name} {kind} {mat} cell")
        record(name, kind, f"(material . {mat})\n(sources? . #f)\n(porous? . #f)")
    no_slip = "\nWall Motion    Stationary Wall\nShear Boundary Condition    No Slip"
    coupled = "(d . 0)\n(thermal-bc . 3)"
    for cell, prefix, temp in (("inner_fluid", "inner", "313.15"),
                               ("annulus_fluid", "outer", "293.15")):
        face(f"{cell}_inlet", "velocity-inlet", cell,
             f"Velocity Magnitude [m/s]   0.05\nTemperature [K]   {temp}",
             f'(velocity-spec . 2)\n(vmag (constant . 0.05) (profile "" ""))\n(t (constant . {temp}))')
        face(f"{cell}_outlet", "pressure-outlet", cell,
             f"Backflow Total Temperature [K]   {temp}",
             f"(direction-spec . 1)\n(p (constant . 0.))\n(t0 (constant . {temp}))")
        face(f"{prefix}_tube_interface", "wall", cell, "Thermal BC Type   Coupled" + no_slip,
             coupled, "tube_wall")
        face(f"{prefix}_tube_interface-shadow", "wall", "tube_wall", "Thermal BC Type   Coupled",
             coupled, cell)
    insulated = '(d . 0)\n(thermal-bc . 1)\n(q (constant . 0) (profile "" ""))'
    face("walls_annulus_fluid", "wall", "annulus_fluid", "Thermal BC Type   Heat Flux" + no_slip,
         insulated)
    face("exterior:tube_wall", "wall", "tube_wall", "Thermal BC Type   Heat Flux", insulated)
    if reverse:
        for group in (rows, tables, records, faces):
            group.reverse()
    listing = "\n".join(f"   {number}   {row}" for number, row in enumerate(rows, 30))
    boundaries = "\n\n".join(tables)
    order = "Second" if second_order else "First"
    text = f"""
> /define/boundary-conditions/list-zones
id name type material kind
{listing}
> /report/summary no
Fluent
Version: 3d, dp, pbns, lam (3d, double precision, pressure-based, laminar)
Release: 22.1.0
Models
Space   3D
Time   Steady
Viscous   Laminar
Heat Transfer    Enabled
Radiation    None
Multiphase    Disabled
Species    Disabled
Material Properties
Material: aluminum (solid)
Density   kg/m^3    constant   2719
Cp (Specific Heat)    J/(kg K)    constant   871
Thermal Conductivity   W/(m K)    constant    202.4
Material: water-liquid (fluid)
Density   kg/m^3   constant    998.2
Viscosity   kg/(m s)   constant    0.001003
Cp (Specific Heat)   J/(kg K)    constant   4182
Thermal Conductivity    W/(m K)   constant    0.6
Material: air (fluid)
Density   kg/m^3   constant    1.225
Cell Zone Conditions
Boundary Conditions
Setup Conditions
{boundaries}
Solver Settings
Equations
Flow    yes
Energy    yes
Numerics
Pressure    0.3
Energy     1
Pressure-Velocity Coupling
Type    SIMPLE
Discretization Scheme
Pressure   Second Order
Momentum   {order} Order Upwind
Energy    {order} Order Upwind
Solution Limits
> (format #t "CFD_OP ~a~%" (rpgetvar 'operating-pressure))
CFD_OP 101325
> (format #t "CFD_GRAV ~a~%" (rpgetvar 'gravity?))
CFD_GRAV #f
"""
    settings = ("(fluent-case-version-in-bc-file 221)\n"
                "(cfd-post-mesh-info ((0 0 (tube_wall inner_fluid annulus_fluid) "
                + " ".join(faces) + ")))\n" + "\n".join(records))
    return text, settings


@pytest.mark.parametrize("second", [False, True])
def test_setup_is_order_independent_and_uses_last_reports(second):
    text, settings = _fixture(second_order=second, reverse=True)
    earlier = "> /define/boundary-conditions/list-zones\n3 inner_fluid fluid air cell\n> /report/summary no\n"
    audit = audit_setup(earlier + text.replace("\n", "\r\n"), second_order=second,
                        settings=settings.replace("\n", "\r\n"))
    assert audit["passed"] and audit["operating_pressure_pa"] == 101325
    assert audit["ports"]["hot"]["inlet_temperature_k"] == 313.15
    assert audit["ports"]["cold"]["outlet_gauge_pressure_pa"] == 0
    assert audit["materials"]["water-liquid"]["specific_heat_j_kg_k"] == 4182
    assert audit["boundary_owners"]["outer_tube_interface-shadow"] == ["wall", "tube_wall", "annulus_fluid"]
    assert audit["momentum_energy_scheme"] == ("Second" if second else "First") + " Order Upwind"
    with pytest.raises(ValueError):
        audit_setup(text, settings=settings, second_order=not second)


@pytest.mark.parametrize(("before", "after"), [
    ("3d, dp", "3d, sp"), ("pbns", "dbns"), ("Release: 22.1.0", "Release: 23.1.0"),
    ("Space   3D", "Space   2D"), ("Time   Steady", "Time   Transient"),
    ("Viscous   Laminar", "Viscous  Turbulent"), ("Heat Transfer    Enabled", "Heat Transfer   Disabled"),
    ("Energy    yes", "Energy   no"), ("Flow    yes", "Flow   no"),
    ("998.2", "1.225"), ("constant   871", "polynomial   871"), ("202.4", "nan"),
    ("0.001003", "0.001"), ("0.6\nMaterial:", "0.2\nMaterial:"),
    ("inner_fluid fluid water-liquid cell", "inner_fluid fluid air cell"),
    ("wall aluminum face", "wall water-liquid face"),
    ("Velocity Magnitude [m/s]   0.05", "Velocity Magnitude [m/s]   0.06"),
    ("Temperature [K]   313.15", "Temperature [K]   293.15"),
    ("Backflow Total Temperature [K]   313.15", "Backflow Total Temperature [K]   293.15"),
    ("Coupled", "Heat Flux"), ("No Slip", "Slip"), ("Stationary Wall", "Moving Wall"),
    ("SIMPLE", "SIMPLEC"), ("Pressure   Second Order", "Pressure   Standard"),
    ("Energy    First Order Upwind", "Energy    Second Order Upwind"),
    ("CFD_OP 101325", ""), ("CFD_OP 101325", "CFD_OP 0"),
    ("CFD_GRAV #f", "CFD_GRAV #t"), ("CFD_GRAV #f", "CFD_GRAV #f\nCFD_GRAV #f"),
])
def test_mismatched_or_missing_native_report_fails(before, after):
    text, settings = _fixture()
    assert before in text
    with pytest.raises(ValueError):
        audit_setup(text.replace(before, after, 1), settings=settings)


@pytest.mark.parametrize(("before", "after"), [
    ("(fluent-case-version-in-bc-file 221)", "(fluent-case-version-in-bc-file 222)"),
    ("inner_tube_interface wall inner_fluid tube_wall", "inner_tube_interface wall annulus_fluid tube_wall"),
    ("outer_tube_interface-shadow wall tube_wall annulus_fluid", "outer_tube_interface-shadow wall tube_wall inner_fluid"),
    ("(material . water-liquid)", "(material . air)"),
    ("(sources? . #f)", "(sources? . #t)"), ("(porous? . #f)", "(porous? . #t)"),
    ("(velocity-spec . 2)", "(velocity-spec . 0)"), ("(direction-spec . 1)", "(direction-spec . 0)"),
    ("(p (constant . 0.))", "(p (constant . 1.))"), ("(t0 (constant . 313.15))", ""),
    ("(t (constant . 293.15))", "(t (constant . 313.15))"), ("(vmag (constant . 0.05)", "(vmag (constant . nan)"),
    ("(thermal-bc . 3)", "(thermal-bc . 1)"), ("(d . 0)", "(d . 0.001)"),
    ("(q (constant . 0)", "(q (constant . 12.5)"),
    ('(q (constant . 0) (profile "" ""))', '(q (constant . 0) (profile "wall" "q"))'),
    ("(thermal-bc . 1)", "(thermal-bc . 1)\n(thermal-bc . 1)"),
])
def test_settings_must_confirm_boundary_values_and_owners(before, after):
    text, settings = _fixture()
    assert before in settings
    with pytest.raises(ValueError):
        audit_setup(text, settings=settings.replace(before, after, 1))


@pytest.mark.parametrize("extra", ["> /report/summary no\n", "> /define/boundary-conditions/list-zones\n"])
def test_never_falls_back_to_an_earlier_complete_report(extra):
    text, settings = _fixture()
    with pytest.raises(ValueError):
        audit_setup(text + extra, settings=settings)


def test_explicit_scheme_override_must_agree_with_summary():
    text, settings = _fixture(second_order=True)
    with pytest.raises(ValueError, match="temperature/scheme"):
        audit_setup(text, second_order=True, settings="(temperature/scheme 0)\n" + settings)

@pytest.mark.parametrize(("target","shown"), [
    (0.044444444444444446, "0.044444444"),
    (0.05555555555555555, "0.055555556"),
    (0.04888888888888888, "0.048888889"),
    (313.14159265, "313.14159"),
])
def test_native_eight_significant_digit_summary_requires_precise_settings(target, shown):
    from fluent_cfd.setup_audit import _display_row, _field
    assert _display_row("Value " + shown, "Value", target) == float(shown)
    assert _field(f"(vmag (constant . {target!r}))", "vmag", target, "inlet", constant=True) == target
    with pytest.raises(ValueError, match="Unexpected"):
        _field(f"(vmag (constant . {shown}))", "vmag", target, "inlet", constant=True)
    for wrong in ("NaN","Infinity","0.044444445","0.055555555","0.048888888","313.1416"):
        with pytest.raises(ValueError, match="Unexpected"):
            _display_row("Value " + wrong, "Value", target)
