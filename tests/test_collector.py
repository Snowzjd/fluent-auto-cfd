import pytest

from fluent_cfd.config.migrations import upgrade_v1
from fluent_cfd.config.models import CaseConfig
from fluent_cfd.monitoring import collect, reopened


_SWITCH = (
    "> /solve/set/discretization-scheme/mom 1\n"
    "> /solve/set/discretization-scheme/temperature 1\n"
)


@pytest.fixture
def setup():
    config = upgrade_v1().model_dump(mode="json")
    zones = config["zones"]
    zones["hot"] = {
        "cell": "renamed-hot", "inlet": "renamed-hi", "outlet": "renamed-ho",
        "wall": "renamed-wall", "shadow": "renamed-shadow",
    }
    zones["periodic"] = ["external-periodic", "omitted-periodic"]
    config["control"] = {
        "mode": "steady", "first_order_iterations": 2, "second_order_iterations": 2, "report_every": 2,
    }
    steady = CaseConfig.model_validate(config, strict=True)
    config["control"] = {
        "mode": "transient", "steps": 2, "time_step_s": 0.001,
        "inner_iterations": 3, "scheme": "first-order-implicit",
    }
    transient = CaseConfig.model_validate(config, strict=True)
    return steady, transient, zones


def _reports(zones):
    hot, cold = zones["hot"], zones["cold"]
    ports = [(hot["inlet"], 0.1, 100, 313, 2), (hot["outlet"], -0.1, -98, 312, 0)]
    ports += [(cold["inlet"], 0.2, -50, 293, 3), (cold["outlet"], -0.2, 48, 294, 0)]
    walls = [(hot["wall"], -2), (hot["shadow"], 2), (cold["wall"], 2), (cold["shadow"], -2)]
    walls += [(wall, 0) for wall in zones["insulated"]]
    mass = "> /report/fluxes/mass-flow yes no\nMass Flow Rate [kg/s]\n"
    mass += "".join(f"{name} {flow}\n" for name, flow, _, _, _ in ports)
    mass += "".join(f"{name} -0\n" for name, _ in walls)
    mass += "external-periodic -0.055\nNet 0\n"
    heat = "> /report/fluxes/heat-transfer yes no\nTotal Heat Transfer Rate [W]\n"
    heat += "".join(f"{name} {value}\n" for name, _, value, _, _ in ports)
    heat += "".join(f"{name} {value}\n" for name, value in walls)
    heat += "external-periodic -0.75\nNet 0\n"
    reports = mass + heat
    for name, _, _, temperature, pressure in ports:
        reports += (
            f"> /report/surface-integrals/mass-weighted-avg {name} () temperature no\n"
            f"Mass-Weighted Average\nStatic Temperature [K]\n{name} {temperature}\n"
            f"> /report/surface-integrals/area-weighted-avg {name} () pressure no\n"
            f"Area-Weighted Average\nStatic Pressure [Pa]\n{name} {pressure}\n"
        )
    for wall in (hot["wall"], cold["wall"]):
        reports += (
            f"> /report/surface-integrals/area-weighted-avg {wall} () wall-temperature no\n"
            f"Area-Weighted Average\nWall Temperature [K]\n{wall} 300\n"
        )
    reports += (
        f"> /report/volume-integrals/volume-avg {hot['cell']} {cold['cell']} {zones['solid']} () temperature no\n"
        f"Volume-Weighted Average\nStatic Temperature [K]\n"
        f"{zones['solid']} 301\n{cold['cell']} 295\n{hot['cell']} 310\n"
    )
    return reports


def _residuals(numbers):
    table = " iter continuity x-velocity y-velocity z-velocity energy time/iter\n"
    return table + "".join(f"{index} 1e-5 2e-6 3e-6 4e-6 5e-9 0:00:00 0\n" for index in numbers)


def _steady(zones, numbers):
    return "> /solve/iterate 2\n" + _residuals(numbers) + _reports(zones)


def _transient(zones, step, numbers):
    return (
        "> /solve/dual-time-iterate 1 3\n" + _residuals(numbers)
        + f"Flow time = {step * 0.001}s, time step = {step}\n"
        + f"CFD_TIME {step * 0.001}\nCFD_DT 0.001\nCFD_TSTEP {step}\n"
        + _reports(zones)
    )


def test_collects_steady_segment_and_resolved_report_names(setup):
    steady, _, zones = setup
    text = _steady(zones, [1, 2]) + _SWITCH + _steady(zones, [2, 3, 4])
    residuals, monitors = collect(text.replace("\n", "\r\n"), steady, zones)
    assert [row["iteration"] for row in residuals] == [1, 2, 3, 4]
    assert [row["iteration"] for row in monitors] == [2, 4]
    assert monitors[-1] == {
        "iteration": 4,
        "hot_m_in": 0.1, "hot_m_out": -0.1, "hot_e_in": 100, "hot_e_out": -98,
        "hot_p_in": 2, "hot_p_out": 0, "hot_t_in": 313, "hot_t_out": 312,
        "hot_q_wall": -2, "hot_q_shadow": 2, "hot_t_wall": 300, "hot_t_bulk": 310,
        "cold_m_in": 0.2, "cold_m_out": -0.2, "cold_e_in": -50, "cold_e_out": 48,
        "cold_p_in": 3, "cold_p_out": 0, "cold_t_in": 293, "cold_t_out": 294,
        "cold_q_wall": 2, "cold_q_shadow": -2, "cold_t_wall": 300, "cold_t_bulk": 295,
        "solid_t_bulk": 301, "periodic:external-periodic": -0.75, "periodic:omitted-periodic": None,
        "periodic_mass:external-periodic": -0.055, "periodic_mass:omitted-periodic": None,
        **{f"insulated:{zone}": 0 for zone in zones["insulated"]},
    }


def test_warmup_at_segment_boundary(setup):
    steady, _, zones = setup
    assert len(collect(_steady(zones, [1, 2]), steady, zones, stop=2)[0]) == 2
    continuation = _steady(zones, [3, 4])
    assert collect(_SWITCH + continuation, steady, zones, start=2)[1][0]["iteration"] == 4
    with pytest.raises(ValueError, match="discretization"):
        collect(continuation + _SWITCH, steady, zones, start=2)
    with pytest.raises(ValueError, match="discretization"):
        collect(continuation, steady, zones, start=2)


@pytest.mark.parametrize(("line", "missing_field", "available_field", "available_value"), [
    ("external-periodic -0.75\n", "periodic", "periodic_mass", -0.055),
    ("external-periodic -0.055\n", "periodic_mass", "periodic", -0.75),
])
def test_periodic_mass_and_heat_availability_are_independent(setup, line, missing_field, available_field, available_value):
    steady, _, zones = setup
    _, samples = collect(_steady(zones, [1, 2]).replace(line, ""), steady, zones, stop=2)
    assert samples[0][f"{missing_field}:external-periodic"] is None
    assert samples[0][f"{available_field}:external-periodic"] == available_value


def test_zero_warmup_requires_no_switch(setup):
    steady, _, zones = setup
    data = steady.model_dump(mode="json")
    data["control"]["first_order_iterations"] = 0
    no_warmup = CaseConfig.model_validate(data)
    assert len(collect(_steady(zones, [1, 2]), no_warmup, zones)[0]) == 2


def test_collects_transient_time_levels_and_resumes_with_prior_iteration(setup):
    _, transient, zones = setup
    first = _transient(zones, 1, [1, 2, 3])
    second = _transient(zones, 2, [3, 4, 5])
    residuals, monitors = collect(first + second, transient, zones)
    assert [(row["iteration"], row["step"]) for row in residuals] == [(1, 1), (2, 1), (3, 1), (4, 2), (5, 2)]
    assert [row["time_s"] for row in monitors] == [0.001, 0.002]
    assert {row["dt_s"] for row in monitors} == {0.001}
    assert collect(second, transient, zones, start=1, previous_iteration=3) == (residuals[3:], monitors[1:])
    with pytest.raises(ValueError, match="preceding global residual"):
        collect(second, transient, zones, start=1)


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("> /solve/iterate 2", "> /solve/iterate 3"),
        ("> /solve/iterate 2", "> /solve/dual-time-iterate 1 2"),
        ("1 1e-5", "2 1e-5"),
        ("1 1e-5", "1 -1e-5"),
        ("1 1e-5", "1 nan"),
        ("Mass Flow Rate [kg/s]", "Mass Flow Rate [g/s]"),
        ("Total Heat Transfer Rate [W]", "Total Heat Transfer Rate [kW]"),
        ("Static Pressure [Pa]", "Static Pressure [kPa]"),
        ("Wall Temperature [K]", "Static Temperature [K]"),
        ("Volume-Weighted Average", "Mass-Weighted Average"),
        ("renamed-hi 313\n", "renamed-hi nan\n"),
        ("renamed-hi 313\n", "renamed-hi 313\nrenamed-hi 313\n"),
        ("external-periodic -0.75", "external-periodic NaN"),
        ("external-periodic -0.055", "external-periodic NaN"),
        ("external-periodic -0.055\n", "external-periodic -0.055\nexternal-periodic 0\n"),
        ("renamed-shadow 2\n", ""),
    ],
)
def test_rejects_invalid_steady_evidence(setup, before, after):
    steady, _, zones = setup
    source = _steady(zones, [1, 2])
    assert before in source
    with pytest.raises(ValueError):
        collect(source.replace(before, after, 1), steady, zones, stop=2)


def test_duplicate_residual_at_block_boundary_must_match(setup):
    steady, _, zones = setup
    first = _steady(zones, [1, 2])
    bad_second = _steady(zones, [2, 3, 4]).replace("2 1e-5", "2 2e-5", 1)
    with pytest.raises(ValueError, match="repeated residual differs"):
        collect(first + _SWITCH + bad_second, steady, zones)


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("Flow time = 0.002s, time step = 2", "Flow time = 0.001s, time step = 2"),
        ("time step = 2", "time step = 3"),
        ("CFD_TIME 0.002", "CFD_TIME 0.001"),
        ("CFD_TSTEP 2", "CFD_TSTEP 2.0"),
        ("CFD_DT 0.001", "CFD_DT nan"),
        ("CFD_DT 0.001", "CFD_DT 0.002"),
        ("CFD_DT 0.001", "CFD_DT 0.001\nCFD_DT 0.001"),
        ("CFD_TIME 0.002\n", ""),
    ],
)
def test_rejects_invalid_native_time_evidence(setup, before, after):
    _, transient, zones = setup
    first = _transient(zones, 1, [1, 2, 3])
    second = _transient(zones, 2, [3, 4, 5])
    assert before in second
    with pytest.raises(ValueError):
        collect(first + second.replace(before, after, 1), transient, zones)


def test_reopen_binds_final_data_and_checks_no_iterations(setup):
    steady, transient, zones = setup
    leading = (
        '> /file/read-case-data "final.cas.h5"\n'
        'Reading from HOST:"C:/case folder (test)/final.dat.h5" in NODE0 mode ...\n'
        '> /define/boundary-conditions/list-zones\n'
    )
    records = 'CFD_SAVED ((0 (unsteady? . #f) (data-file . initial.dat.h5)) (4 (unsteady? . #f) (data-file . "C:/case folder (test)/final.dat.h5")))\n'
    reports = _reports(zones)
    assert reopened(leading + records + reports, steady, zones)["iteration"] == 4
    with pytest.raises(ValueError, match="CFD_SAVED"):
        reopened(leading + records.replace("(4 ", "(2 ") + reports, steady, zones)
    with pytest.raises(ValueError, match="final.dat.h5"):
        reopened(leading.replace("/final.dat.h5", "/notfinal.dat.h5") + records + reports, steady, zones)
    with pytest.raises(ValueError, match="contains solver iterations"):
        reopened(leading + records + reports + "> /solve/iterate 2\n", steady, zones)

    time_records = "CFD_TIME 0.002\nCFD_DT 0.001\nCFD_TSTEP 2\n"
    reopened_transient = reopened(leading + time_records + reports, transient, zones)
    assert (reopened_transient["step"], reopened_transient["time_s"], reopened_transient["dt_s"]) == (2, 0.002, 0.001)
    assert "iteration" not in reopened_transient
    with pytest.raises(ValueError, match="CFD_TIME"):
        reopened(leading + time_records.replace("CFD_TIME 0.002", "CFD_TIME 0.003") + reports, transient, zones)
