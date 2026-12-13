"""V221 Solver journal generation. All filenames and TUI inputs are controlled here."""
from __future__ import annotations

from ..physics.case import load_case

_HEADER = """/file/set-batch-options no yes no
/file/start-transcript fluent.trn"""
_MESH = """/mesh/check-verbosity 2
/mesh/check
/mesh/quality
/define/boundary-conditions/list-zones"""
_READBACK = """/define/boundary-conditions/list-zones
/report/summary no
(format #t "CFD_OP ~a~%" (rpgetvar 'operating-pressure))
(format #t "CFD_GRAV ~a~%" (rpgetvar 'gravity?))
/file/write-settings state.set"""
_INITIAL = """/solve/initialize/set-defaults/pressure 0
/solve/initialize/set-defaults/x-velocity 0
/solve/initialize/set-defaults/y-velocity 0
/solve/initialize/set-defaults/z-velocity 0
/solve/initialize/set-defaults/temperature 303.15
/solve/initialize/initialize-flow
/solve/patch inner_fluid () temperature 313.15
/solve/patch annulus_fluid () temperature 293.15
/report/volume-integrals/minimum inner_fluid annulus_fluid tube_wall () temperature no
/report/volume-integrals/maximum inner_fluid annulus_fluid tube_wall () temperature no
/report/volume-integrals/maximum inner_fluid annulus_fluid () velocity-magnitude no
/report/volume-integrals/minimum inner_fluid annulus_fluid () pressure no
/report/volume-integrals/maximum inner_fluid annulus_fluid () pressure no
/file/write-case-data initial.cas.h5"""
_STEP = """/report/fluxes/mass-flow yes no
/report/fluxes/heat-transfer yes no
/report/surface-integrals/mass-weighted-avg inner_fluid_inlet () temperature no
/report/surface-integrals/area-weighted-avg inner_fluid_inlet () pressure no
/report/surface-integrals/mass-weighted-avg inner_fluid_outlet () temperature no
/report/surface-integrals/area-weighted-avg inner_fluid_outlet () pressure no
/report/surface-integrals/mass-weighted-avg annulus_fluid_inlet () temperature no
/report/surface-integrals/area-weighted-avg annulus_fluid_inlet () pressure no
/report/surface-integrals/mass-weighted-avg annulus_fluid_outlet () temperature no
/report/surface-integrals/area-weighted-avg annulus_fluid_outlet () pressure no"""
_SAVED = """(format #t "CFD_SAVED ~a~%" (rpgetvar 'autosave/solution-points))"""
_CHANGE = """/solve/set/discretization-scheme/mom 1
/solve/set/discretization-scheme/temperature 1"""


def _journal(*parts: str) -> str:
    return "\n".join((_HEADER, *parts, "/exit yes", ""))


def _read(mesh_format: str) -> str:
    suffix = {"fluent_msh": "msh", "fluent_msh_h5": "msh.h5"}[mesh_format]
    return f'/file/read-case "../input.{suffix}"'


def mesh_journal(mesh_format: str, *, double_pipe: bool) -> str:
    # V221 cannot evaluate cell-equivolume-skew without allocated field data.
    # This isolated inspection runs zero iterations and never supplies solve data.
    checks = []
    if double_pipe:
        checks = [
            "/solve/initialize/initialize-flow",
            "/report/volume-integrals/maximum inner_fluid annulus_fluid tube_wall () cell-equivolume-skew no",
            "/report/surface-integrals/area inner_fluid_inlet () no",
            "/report/surface-integrals/area annulus_fluid_inlet () no",
        ]
    return _journal(_read(mesh_format), _MESH, *checks)


def setup_journal() -> str:
    case = load_case()
    commands = [_read("fluent_msh"), _MESH, """/define/models/viscous/laminar yes
/define/models/energy? yes no no no yes
/define/operating-conditions/operating-pressure 101325
/define/materials/copy fluid water-liquid
/solve/set/p-v-coupling 20
/solve/set/discretization-scheme/pressure 12
/solve/set/discretization-scheme/mom 0
/solve/set/discretization-scheme/temperature 0"""]
    # DB constants and the solid default (aluminum) are checked on native readback.
    for side in ("hot", "cold"):
        zone = case["zones"][side]
        settings = case[side]
        speed = settings["inlet_velocity_m_s"]
        temp = settings["inlet_temperature_k"]
        backflow = settings["backflow_temperature_k"]
        commands.extend([
            f"/define/boundary-conditions/fluid {zone['cell']} yes water-liquid "
            "no no no no 0 no 0 no 0 no 0 no 0 no 1 no no no no",
            f"/define/boundary-conditions/velocity-inlet {zone['inlet']} "
            f"no no yes yes no {speed} no 0 no {temp}",
            f"/define/boundary-conditions/pressure-outlet {zone['outlet']} "
            f"yes no 0 no {backflow} no yes yes no no no",
        ])
    return _journal(*commands, "/solve/monitors/residual/check-convergence? no no no no no",
                    _READBACK, "/file/write-case setup.cas.h5", _INITIAL)


def solve_journal() -> str:
    case = load_case()
    control = case["solver"]
    commands = ['/file/read-case-data "../setup/initial.cas.h5"']
    for step in range(0, control["first_order_iterations"] + control["second_order_max_iterations"], 10):
        if step == control["first_order_iterations"]:
            commands.extend((_CHANGE, _READBACK))
        commands.extend(("/solve/iterate 10", _STEP))
    return _journal(*commands, '/file/write-case-data "../results/final.cas.h5"')


def reopen_journal() -> str:
    return _journal('/file/read-case-data "../results/final.cas.h5"', _SAVED, _READBACK, _STEP)
