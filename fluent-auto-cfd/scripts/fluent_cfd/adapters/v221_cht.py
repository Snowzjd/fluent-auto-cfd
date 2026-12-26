"""V221 Journal commands for data-only v2 CHT requests. No user command fragments."""
from __future__ import annotations

from ..config.models import CaseConfig, SIDES, SteadyControl, TransientControl
from ..config.physics_rules import validate_v221
from ..physics.initialization import initialization_commands
from ..physics.nitrogen import is_nitrogen
from .v221_nitrogen import additional_reports, material_commands
from ..physics.solution_plan import Segment, checked_names, is_second_order, segments
from .v221 import _CHANGE, _MESH, _READBACK, _SAVED, _journal, _read

_CLOCK = """(format #t "CFD_TIME ~a~%" (rpgetvar 'flow-time))
(format #t "CFD_DT ~a~%" (rpgetvar 'physical-time-step))
(format #t "CFD_TSTEP ~a~%" (rpgetvar 'time-step))"""


def physics_commands(case: CaseConfig, zones: dict, *, second_order: bool) -> list[str]:
    """Resolve model, numerics and boundary commands only for a mesh-based setup."""
    validate_v221(case)
    z = checked_names(zones)
    order = int(second_order)
    commands = [
        "/define/models/viscous/laminar yes",
        "/define/models/energy? yes no no no yes",
        f"/define/operating-conditions/operating-pressure {case.physics.operating_pressure_pa}",
        *(material_commands(case) if is_nitrogen(case) else ["/define/materials/copy fluid water-liquid"]),
        "/solve/set/p-v-coupling 20",
        f"/solve/set/discretization-scheme/pressure {12 if case.numerics.pressure == 'second-order' else 10}",
        f"/solve/set/discretization-scheme/mom {order}",
        f"/solve/set/discretization-scheme/temperature {order}",
    ]
    if not case.numerics.inlet_pressure_extrapolation:
        commands.append("/solve/set/bc-pressure-extrapolations no no no")
    if case.numerics.pressure_relaxation != 0.3:
        commands.append(f"/solve/set/under-relaxation/pressure {case.numerics.pressure_relaxation}")
    if case.numerics.momentum_relaxation != 0.7:
        commands.append(f"/solve/set/under-relaxation/mom {case.numerics.momentum_relaxation}")
    for side in SIDES:
        zone = z[side]
        b = getattr(case, side)
        commands.extend([
            f"/define/boundary-conditions/fluid {zone['cell']} yes {case.materials.fluid.fluent_name} "
            "no no no no 0 no 0 no 0 no 0 no 0 no 1 no no no no",
            f"/define/boundary-conditions/velocity-inlet {zone['inlet']} "
            f"no no yes yes no {b.inlet_velocity_m_s} no 0 no {b.inlet_temperature_k}",
            f"/define/boundary-conditions/pressure-outlet {zone['outlet']} "
            f"yes no {b.outlet_gauge_pressure_pa} no {b.backflow_temperature_k} no yes yes no no no",
        ])
    return commands


def setup(case: CaseConfig, zones: dict, mesh_format: str) -> str:
    z = checked_names(zones)
    commands = [_read(mesh_format), _MESH, *physics_commands(case, z, second_order=is_second_order(case))]
    if isinstance(case.control, TransientControl):
        commands += ["/define/models/unsteady-1st-order? yes", f"/solve/set/time-step {case.control.time_step_s}"]
    commands += ["/solve/monitors/residual/check-convergence? no no no no no", _READBACK,
                 "/file/write-case setup.cas.h5", *initialization_commands(case, z),
                 "/file/write-case-data initial.cas.h5"]
    return _journal(*commands)


def reports(zones: dict, control=None, *, nitrogen=False) -> str:
    z = checked_names(zones)
    commands = ["/report/fluxes/mass-flow yes no", "/report/fluxes/heat-transfer yes no"]
    for side in SIDES:
        for role in ("inlet", "outlet"):
            name = z[side][role]
            commands += [f"/report/surface-integrals/mass-weighted-avg {name} () temperature no",
                         f"/report/surface-integrals/area-weighted-avg {name} () pressure no"]
        commands.append(f"/report/surface-integrals/area-weighted-avg {z[side]['wall']} () wall-temperature no")
    cells = " ".join((z["hot"]["cell"], z["cold"]["cell"], z["solid"]))
    bulk = f"/report/volume-integrals/volume-avg {cells} () temperature no"
    if isinstance(control, TransientControl) and control.bulk_temperature_readback == "kelvin-celsius":
        # No setup or advance between reads. Require the restored K row in the same block.
        commands.extend(["/define/units temperature c", bulk, "/define/units temperature k"])
    if nitrogen:
        commands.extend(additional_reports(z))
    commands.append(bulk)
    return "\n".join(commands)


def solve(case: CaseConfig, zones: dict, part: Segment) -> str:
    validate_v221(case)
    if part not in segments(case):
        raise ValueError("Invalid checkpoint segment")
    c = case.control
    step_reports = reports(zones, c, nitrogen=is_nitrogen(case))
    commands = [f'/file/read-case-data "../{part.source}.cas.h5"']
    for start in range(part.start, part.stop, c.report_every):
        if isinstance(c, SteadyControl):
            if c.first_order_iterations and start == c.first_order_iterations:
                commands.append(_CHANGE)
            commands.append(f"/solve/iterate {c.report_every}")
        else:
            commands.extend([f"/solve/dual-time-iterate 1 {c.inner_iterations}", _CLOCK])
        commands.append(step_reports)
    return _journal(*commands, _READBACK, f'/file/write-case-data "../{part.target}.cas.h5"')


def reopen(case: CaseConfig, zones: dict) -> str:
    validate_v221(case)
    saved = _CLOCK if isinstance(case.control, TransientControl) else _SAVED
    return _journal('/file/read-case-data "../results/final.cas.h5"', saved, _READBACK, reports(zones, case.control, nitrogen=is_nitrogen(case)))
