"""Read-only V221 isosurfaces versus piecewise-constant volume cuts.

This command opens an additional serial Solver session only when explicitly
invoked. It never initializes, iterates, writes a solution or changes G3/G4.
"""
from __future__ import annotations

from ..physics.case import uses_pinned_grid

from math import isfinite
from pathlib import Path
import re
import shutil

from ..adapters.v221 import _journal
from ..checks import verify_read_pair
from ..environment import select_fluent
from ..physics.nitrogen import is_nitrogen
from ..physics.solution_plan import checked_names
from ..results import digest, document, execute, hashes, native_files
from ..verification import verified_run
from .field_reader import read_fields
from .sampling import along_path, along_variable_density_path

_REPORTS = (
    ("area", "", "Area", "m^2", "area_m2"),
    ("area-weighted-avg", " temperature", "Static Temperature", "K", "t_area_k"),
    ("area-weighted-avg", " pressure", "Static Pressure", "Pa", "p_area_pa"),
    ("mass-flow-rate", "", "Mass Flow Rate", "kg/s", "mass_flow_kg_s"),
    ("mass-weighted-avg", " temperature", "Static Temperature", "K", "t_mass_forward_k"),
)
_NUMBER = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"


def _comparison_grids(run):
    if is_nitrogen(run.case):
        from .nitrogen_fields import read_nitrogen_grids

        grids, _, _ = read_nitrogen_grids(run)
        return grids
    return read_fields(run.folder / "results", files=run.g3["files"], mesh=run.mesh, zones=run.zones,
                       reference=run.g3["metrics"])


def _plan(run, grids, fractions):
    fractions = list(fractions)
    if (not 1 <= len(fractions) <= 50 or not all(type(f) in (float, int) and 0 < f < 1 for f in fractions)
            or len({format(f, ".12g") for f in fractions}) != len(fractions)
            or sorted(fractions) != fractions):
        raise ValueError("Choose 1–50 distinct increasing internal axial fractions")
    zones = checked_names(run.zones)
    nitrogen = is_nitrogen(run.case)
    density = None if nitrogen else run.case.materials.fluid.constants()["density_kg_m3"]
    plans = []
    for side in ("hot", "cold"):
        axis = getattr(run.case, side).axis
        component = "xyz".index(axis[1])
        grid = grids[side]
        lo, hi = grid.bounds[component*2:component*2+2]
        if axis[0] == "-":
            lo, hi = hi, lo
        coords = [float(format(lo + f*(hi-lo), ".13g")) for f in fractions]
        if len(set(coords)) != len(coords):
            raise ValueError("Distinct coordinates required at native report precision")
        if nitrogen:
            rows = along_variable_density_path(grid, axis=axis, coordinates_m=coords)
        else:
            rows = along_path(grid, axis=axis, coordinates_m=coords, density_kg_m3=density)
        for index, (frac, coord, row) in enumerate(zip(fractions, coords, rows), 1):
            if row["backflow_fraction"] != 0 or (nitrogen and row["reverse_mass_flow_kg_s"] != 0):
                raise ValueError("A plane with reverse flux needs signed native reductions")
            if row["sample_coordinate_m"] != coord or (nitrogen and row["nominal_layer_m"] != coord):
                raise ValueError("Native comparison requires cuts away from coplanar cell faces")
            name = f"cfd-section-{side}-{index:03d}"
            if name in run.mesh.get("zones", {}):
                raise ValueError("Native section name already in use")
            plans.append(dict(name=name, side=side, axis=axis, fraction=frac,
                              cell=zones[side]["cell"], coordinate_m=coord, offline=row))
    return plans


def _commands(plan):
    name = plan["name"]
    yield (f'/surface/iso-surface {plan["axis"][1]}-coordinate {name} () '
           f'{plan["cell"]} () {plan["coordinate_m"]:.13g} ()')
    for command, argument, *_ in _REPORTS:
        yield f"/report/surface-integrals/{command} {name} (){argument} no"


def _parse(text, plans):
    """Require the entire ordered sequence and exactly one value per table."""
    blocks = re.split(r"(?m)^> ", text)
    selected = [s for s in blocks if s.startswith(("/surface/", "/report/"))]
    if len(selected) != len(plans) * 6:
        raise ValueError("Native section command count differs from the requested plan")
    rows = []
    for i, plan in enumerate(plans):
        group = selected[6*i:6*(i+1)]
        name = plan["name"]
        commands = list(_commands(plan))
        echoed = re.sub(r"range \[[^]\n]+\]", " ", group[0])
        if " ".join(echoed.split()) != commands[0]:
            raise ValueError(f"Unexpected native surface location or cell zone: {name}")
        values = {}
        for command, block, (_, _, label, unit, key) in zip(commands[1:], group[1:], _REPORTS):
            if block.splitlines()[0].strip() != command or not re.search(
                    rf"(?m)^\s*{re.escape(label)}\s+\[{re.escape(unit)}\]\s*$", block):
                raise ValueError(f"Wrong native table, units or TUI command: {key}")
            found = re.findall(rf"(?m)^\s*{re.escape(name)}\s+({_NUMBER})\s*$", block)
            if len(found) != 1 or not isfinite(float(found[0])):
                raise ValueError(f"Missing, repeated or nonfinite section value: {key}")
            value = float(found[0])
            measured = plan["offline"][key]
            # Fluent's iso-surface orientation follows increasing coordinate.
            oriented = value * (-1 if plan["axis"][0] == "-" else 1) if key == "mass_flow_kg_s" else value
            delta = abs(oriented - measured)
            tolerance = 0.01 if unit == "K" else max(1e-12, 0.001 * abs(oriented))
            values[key] = dict(native=value, unit=unit, oriented=oriented, sampled=measured, absolute_error=delta,
                               tolerance=tolerance, passed=delta <= tolerance)
        rows.append({**plan, "comparison": values, "passed": all(v["passed"] for v in values.values())})
    return rows


def compare_sections(directory, output, *, fractions, exe=None, limits=None):
    run = verified_run(directory)
    out = Path(output).resolve()
    if out.is_relative_to(run.folder) or out.exists():
        raise ValueError("Choose a fresh directory outside the verified archive")
    launcher = select_fluent(exe, run.manifest["version"])
    if digest(launcher) != run.manifest["solver_sha256"]:
        raise ValueError("Native section comparison requires the original Solver build")
    grids = _comparison_grids(run)
    plans = _plan(run, grids, fractions)
    journal = _journal('/file/read-case-data "../results/final.cas.h5"',
                       *(cmd for plan in plans for cmd in _commands(plan)))
    out.mkdir(parents=True)
    stage = out / "sections"
    inputs = out / "results"
    inputs.mkdir()
    expected = run.g3["files"]
    document(out / "request.json", {"run_id": run.folder.name, "files":expected, "plans":plans})
    try:
        for filename in ("final.cas.h5", "final.dat.h5"):
            shutil.copyfile(run.folder / "results" / filename, inputs / filename)
        if native_files(inputs, *expected) != expected:
            raise ValueError("Staged solution changed")
        text = execute(stage, launcher, journal, dict(limits or {}, double_pipe=uses_pinned_grid(run.case.mesh.sha256)), allow_repartition=True)
        verify_read_pair(out, "reopen", text)
        if (native_files(inputs, *expected) != expected or digest(launcher) != run.manifest["solver_sha256"]
                or native_files(run.folder / "results", *expected) != expected):
            raise ValueError("Solver or solution identity changed during section analysis")
        rows = _parse(text, plans)
        report = {"run_id":run.folder.name, "mesh_sha256":run.case.mesh.sha256, "case_sha256":run.case.sha256,
                  "solver_sha256":run.manifest["solver_sha256"], "source":expected,
                  "evidence": hashes(stage,"sections.jou","fluent.trn","console.log","execution.json","resources.jsonl"),
                  "passed":all(row["passed"] for row in rows), "sections":rows,
                  "scope":"Cell-centered section agreement, no outlet conservation or G5 claim"}
        document(out / "comparison.json", report)
    except (Exception, KeyboardInterrupt) as exc:
        document(out / "failure.json", {"passed":False,"reason":str(exc) or type(exc).__name__})
        raise
    # Remove only the two private staging copies after the native session and identities are verified.
    for filename in ("final.cas.h5", "final.dat.h5"):
        (inputs / filename).unlink()
    inputs.rmdir()
    return {"passed": report["passed"], "run_id":run.folder.name, "count":len(rows),
            "comparisons":len(rows)*len(_REPORTS), "report":str(out / "comparison.json")}


def replay_sections(directory, output):
    """Validate the native transcript and regenerate the offline cuts without a licence."""
    import json
    from ..results import read, transcript
    run = verified_run(directory)
    folder = Path(output).resolve(strict=True)
    stage = folder / "sections"
    report = json.loads(read(folder / "comparison.json"))
    if (report["run_id"] != run.folder.name or report["case_sha256"] != run.case.sha256
            or report["mesh_sha256"] != run.case.mesh.sha256 or report["source"] != run.g3["files"]
            or report["solver_sha256"] != run.manifest["solver_sha256"]
            or report["evidence"] != hashes(stage, "sections.jou", "fluent.trn",
                                             "console.log", "execution.json", "resources.jsonl")):
        raise ValueError("Section source or native evidence changed")
    fractions = [r["fraction"] for r in report["sections"] if r["side"] == "hot"]
    grids = _comparison_grids(run)
    plans = _plan(run, grids, fractions)
    expected = _journal('/file/read-case-data "../results/final.cas.h5"',
                        *(cmd for plan in plans for cmd in _commands(plan)))
    request = {"run_id":run.folder.name, "files":run.g3["files"], "plans":plans}
    if (read(stage / "sections.jou") != expected
            or json.loads(read(folder / "request.json")) != request):
        raise ValueError("Section protocol or sampled grid has changed")
    text = transcript(stage, allow_repartition=True)
    verify_read_pair(folder, "reopen", text)
    rows = _parse(text, plans)
    if report["sections"] != rows or report["passed"] is not all(r["passed"] for r in rows):
        raise ValueError("Invalid native section comparison")
    maxima = {}
    for _, _, _, unit, key in _REPORTS:
        readings = [row["comparison"][key] for row in rows]
        maxima[key] = {"unit":unit, "max_abs_error":max(r["absolute_error"] for r in readings),
                       "max_fraction_of_tolerance":max(r["absolute_error"]/r["tolerance"] for r in readings)}
    return {"run_id":run.folder.name,"passed":report["passed"],"cell_count":run.mesh["cell_count"],
            "case_sha256":run.case.sha256,"mesh_sha256":run.case.mesh.sha256,
            "source":report["source"],"native_evidence":report["evidence"],
            "fractions_per_side":fractions,"sections":len(rows),"values_checked":len(rows)*len(_REPORTS),
            "maxima":maxima, "comparison_sha256":digest(folder/"comparison.json"),
            "scope":"Positive-flow cell-centered cuts, not an outlet face conservation test"}
