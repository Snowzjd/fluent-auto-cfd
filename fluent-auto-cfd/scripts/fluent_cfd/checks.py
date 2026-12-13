"""Bind native mesh and initialized-state evidence to the exact solver inputs."""
from __future__ import annotations

import json
from math import isclose
from pathlib import Path
import re

from .adapters import v221
from .mesh_check import parse_mesh
from .physics.case import load_case
from .results import digest, document, execute, hashes, native_files, read, transcript
from .setup_audit import audit_setup


def _zone_number(text, name):
    hits = re.findall(rf"(?m)^\s*{name}\s+([-+eE.\d]+)\s*$", text)
    if len(hits) != 1:
        raise ValueError(f"Missing or ambiguous native report for {name}")
    return float(hits[0])


def verify_mesh_read(directory: Path, text: str, mesh_format: str) -> None:
    """Verify the actual requested and loaded file, including V221's relative ASCII read echo."""
    expected = v221._read(mesh_format)
    commands = re.findall(r"(?m)^> (/file/read-[^\n]+)", text)
    if len(commands) != 1 or not commands[0].startswith(expected):
        raise ValueError("Expected exactly one controlled native mesh read")
    body = text.split("> " + commands[0], 1)[1].split("\n> ", 1)[0]
    requested = re.search(r'"([^"]+)"', expected)[1]
    files = re.findall(r'(?m)^Reading (?:from [^"\n]*)?"([^"\n]+)"', body)
    if len(files) != 1 or (directory / files[0]).resolve() != (directory / requested).resolve():
        raise ValueError("Native mesh read does not point to the staged input")


def _inspect(text, regression):
    data = parse_mesh(text, double_pipe=regression)
    if regression:
        case = load_case()
        for side in ("hot", "cold"):
            name = case["zones"][side]["inlet"]
            part = text.split(f"> /report/surface-integrals/area {name} () no")
            if len(part) != 2:
                raise ValueError(f"Missing inlet area: {name}")
            area = _zone_number(part[1].split("> ")[0], name)
            if not isclose(area, case["geometry"]["inlet_area_m2"][side], rel_tol=1e-7):
                raise ValueError(f"Unexpected inlet area: {name}")
            data[side + "_area_m2"] = area
    return data


def mesh_gate(folder: Path, exe: Path, binding: dict, limits: dict, *, force=False):
    regression = binding["sha256"] == load_case()["mesh_sha256"]
    journal = v221.mesh_journal(binding["format"], double_pipe=regression)
    signature = {"mesh_sha256": binding["sha256"], "format": binding["format"],
                 "solver_sha256": digest(exe), "version": "V221", "schema": 1,
                 "profile": "DOUBLE-PIPE-CHT" if regression else "native-read-only"}
    evidence = ("mesh.jou", "execution.json", "fluent.trn", "console.log", "resources.jsonl")
    # Only this output root is trusted. Re-evaluate the original raw evidence
    # using today's rules, never a user-provided PASS flag.
    if not force:
        for path in sorted(folder.parent.glob("????????T??????Z-????????????/mesh/audit.json"), reverse=True):
            try:
                old = json.loads(read(path))
                if (old["key"] != signature or path.resolve().parent.parent.parent != folder.parent
                        or read(path.parent / "mesh.jou") != journal
                        or hashes(path.parent, *evidence) != old["evidence"]):
                    continue
                data = _inspect(transcript(path.parent), regression)
                if old["mesh"] == data:
                    return dict(old, reused=True, evidence_run=path.parent.parent.name)
            except (OSError, ValueError, TypeError, KeyError):
                continue
    text = execute(folder / "mesh", exe, journal, limits)
    data = _inspect(text, regression)
    report = {"key": signature, "mesh": data, "evidence": hashes(folder / "mesh", *evidence),
              "reused": False, "evidence_run": folder.name}
    document(folder / "mesh/audit.json", report)
    return report


def verify_read_pair(folder: Path, stage: str, text: str, *, source=None, transient=False) -> None:
    """Confirm both native reads and completion, before accepting any numeric rows."""
    pair = source or {"solve": "setup/initial", "reopen": "results/final"}[stage]
    if pair not in {"setup/initial", "results/final"} and not re.fullmatch(r"checkpoints/cp-\d{8}", pair):
        raise ValueError("Unexpected input pair")
    if (stage == "reopen") != (pair == "results/final"):
        raise ValueError("Wrong pair for stage")
    requested = re.findall(r'(?m)^> /file/read-[^\n]*', text)
    if len(requested) != 1 or not requested[0].startswith(f'> /file/read-case-data "../{pair}.cas.h5"'):
        raise ValueError(f"{stage}: expected one Case/Data read from the current run")
    recorded = re.findall(r'(?m)^Reading from [^"\n]*"([^"\n]+)" in NODE0 mode', text)
    expected = [(folder / f"{pair}.{suffix}.h5").resolve() for suffix in ("cas", "dat")]
    if [Path(name).resolve() for name in recorded] != expected:
        raise ValueError(f"{stage}: native Case/Data paths do not match this run")
    body = text.split(requested[0], 1)[1].split("\n> ", 1)[0]
    events = list(re.finditer(r'(?m)^Reading from [^"\n]*"([^"\n]+)" in NODE0 mode', body))
    if len(events) != 2:
        raise ValueError(f"{stage}: Case and Data reads must belong to the requested command")
    mesh_block = body[events[0].end():events[1].start()]
    data_block = body[events[1].end():]
    if (not re.search(r"Reading mesh \.\.\.[\s\S]*?Done\.", mesh_block)
            or "Reading results." in mesh_block or "Reading mesh ..." in data_block
            or not re.search(r"Reading results\.\s*(?:Parallel variables\.\.\.\s*)?Done\.", data_block)):
        raise ValueError(f"{stage}: incomplete native Case/Data read")
    forbidden = "initialize|patch"
    if stage == "reopen":
        forbidden += "|iterate|dual-time-iterate"
    else:
        forbidden += "|iterate" if transient else "|dual-time-iterate"
    if re.search(rf"(?m)^> /solve/(?:{forbidden})", text):
        raise ValueError(f"{stage}: unexpected initialization or change to loaded solution")


def audit_initial(text: str) -> dict:
    if "/solve/iterate" in text or text.count("> /solve/initialize/initialize-flow") != 1:
        raise ValueError("Expected a fresh, zero-iteration initialization")
    temperatures = {"inner_fluid": 313.15, "annulus_fluid": 293.15, "tube_wall": 303.15}
    for operation in ("minimum", "maximum"):
        cmd = f"> /report/volume-integrals/{operation} inner_fluid annulus_fluid tube_wall () temperature no"
        parts = text.split(cmd)
        if len(parts) != 2:
            raise ValueError(f"Missing initialization {operation}")
        report = parts[1].split("> ")[0]
        for name, temp in temperatures.items():
            if not isclose(_zone_number(report, name), temp, abs_tol=1e-6):
                raise ValueError(f"Wrong initial temperature: {name}")
    for field in ("pressure", "x-velocity", "y-velocity", "z-velocity"):
        values = re.findall(rf"(?m)^> /solve/initialize/set-defaults/{field} (\S+)", text)
        if len(values) != 1 or float(values[0]) != 0:
            raise ValueError(f"Missing zero initial condition: {field}")
    for operation, field in (("maximum", "velocity-magnitude"), ("minimum", "pressure"),
                             ("maximum", "pressure")):
        cmd = f"> /report/volume-integrals/{operation} inner_fluid annulus_fluid () {field} no"
        parts = text.split(cmd)
        if len(parts) != 2:
            raise ValueError(f"Missing initial field report for {field}")
        for zone in ("inner_fluid", "annulus_fluid"):
            value = _zone_number(parts[1].split("> ")[0], zone)
            if not isclose(value, 0, abs_tol=1e-12):
                raise ValueError(f"Nonzero initial {field} at {zone}")
    return {"iteration": 0, "temperatures_k": temperatures, "speed_max_m_s": 0.0,
            "gauge_pressure_range_pa": [0.0, 0.0]}


def setup_gate(folder, exe, limits, mesh):
    dest = folder / "setup"
    text = execute(dest, exe, v221.setup_journal(), limits)
    observed = parse_mesh(text, double_pipe=False)
    if any(mesh["mesh"][key] != value for key, value in observed.items()):
        raise ValueError("Setup mesh differs from verified mesh")
    data = audit_setup(text, settings=read(dest / "state.set"))
    data["initialization"] = audit_initial(text)
    data["files"] = native_files(dest, "setup.cas.h5", "initial.cas.h5", "initial.dat.h5")
    document(dest / "setup-readback.json", data)
    return data
