"""Inspect trusted, local Fluent 22.1 files without executing their contents.

The CFF fingerprint covers mesh topology and coordinates in native ID order.
Processor partitions are execution metadata. Legacy mesh bytes are bound by
the source digest until the read-only V221 baseline conversion, when a CFF
fingerprint becomes available. No user strings enter a journal.
"""

from __future__ import annotations

import math
import re
from hashlib import sha256
from pathlib import Path

import h5py
import numpy as np

from . import autotime, pseudo
from .phases import phases, udf_settings
from .storage import canonical, identity, regular, signature

_MAGIC = b"\x89HDF\r\n\x1a\n"
_LIMIT = 16 * 1024**2
_BLOCK = 4 * 1024**2
_ZONE = re.compile(
    r'^\(39 \(([1-9][0-9]*) ([\w-]+) ("(?:[^"\\]|\\.)*"|[^ ()\n]+) ([0-9]+)\)\(', re.MULTILINE | re.ASCII
)
_SAFE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_.:-]{0,75}")
_PHYSICS = (
    "materials",
    "domains",
    "named-expressions",
    "inline-expressions",
    "operating-pressure",
    "operating-temperature",
    "operating-density",
    "use-operating-density?",
    "gravity?",
    "gravity/x",
    "gravity/y",
    "gravity/z",
    "profile/parameter-list",
    "profile/update-interval",
    "floating-operating-pressure?",
    "monitor/commands",
    "udf/libname",
    "udf/compile/files",
)
_OPEN = (
    "velocity-inlet",
    "mass-flow-inlet",
    "pressure-inlet",
    "pressure-outlet",
    "outflow",
    "mass-flow-outlet",
    "pressure-far-field",
    "inlet-vent",
    "outlet-vent",
)
_RENAMED = "Data file refers to another Case name. Confirm the Case/Data pair and use --allow-renamed-pair"


def source_path(path: Path, role: str) -> tuple[Path, str]:
    path = regular(path)
    suffix = next((ext for ext in (f".{role}.h5", f".{role}") if path.name.lower().endswith(ext)), None)
    if suffix is None:
        raise ValueError(f"Expected .{role} or .{role}.h5")
    with path.open("rb") as stream:
        if (stream.read(8) == _MAGIC) != suffix.endswith(".h5"):
            raise ValueError(f"File signature does not agree with {suffix}")
    return path, suffix


def _safe(group, key):
    node = group
    for part in key.split("/"):
        link = node.get(part, getlink=True)
        if not isinstance(link, h5py.HardLink):
            raise ValueError(f"Missing or nonlocal CFF entry {part}")  # noqa: TRY004 - invalid file content
        node = node[part]
    if isinstance(node, h5py.Dataset):
        if node.is_virtual or node.external or node.dtype.kind not in "fiubS":
            raise ValueError("Unsupported CFF data storage")
        plist = node.id.get_create_plist()
        if any(plist.get_filter(i)[0] not in (1, 2, 3, 4, 5, 6) for i in range(plist.get_nfilters())):
            raise ValueError("Custom CFF filters are unsupported")
    return node


def _text(group, key) -> str:
    v = _safe(group, key)
    if (
        not isinstance(v, h5py.Dataset)
        or v.shape != (1,)
        or v.dtype.kind != "S"
        or v.dtype.itemsize > _LIMIT
    ):
        raise ValueError(f"Invalid CFF string: {key}")
    return bytes(v[0]).decode("latin1")


def _single(attrs, key):
    v = np.asarray(attrs[key])
    if v.dtype.kind not in "iu" or v.size != 1:
        raise ValueError(f"Invalid mesh attribute {key}")
    return int(v.item())


def blocks(dataset):
    if dataset.ndim == 0 or dataset.size == 0 or dataset.dtype.itemsize > _LIMIT:
        raise ValueError("Empty or invalid CFF array")
    size = math.prod(dataset.shape[1:]) * dataset.dtype.itemsize
    if size > _LIMIT:
        raise ValueError("Oversized CFF row")
    count = max(1, _BLOCK // size)
    for i in range(0, len(dataset), count):
        yield dataset[i : i + count]


def _counts(mesh) -> dict:
    counts = {k: _single(mesh.attrs, k) for k in ("dimension", "cellCount", "nodeCount", "faceCount")}
    if counts["dimension"] not in (2, 3) or min(counts.values()) <= 0:
        raise ValueError("Unsupported dimension or empty mesh")
    for path in ("nodes/coords", "cells/zoneTopology", "faces/c0", "faces/nodes", "faces/zoneTopology"):
        if not len(_safe(mesh, path)):
            raise ValueError(f"Empty CFF mesh entry: {path}")
    return counts


def _geometry(mesh) -> tuple[dict, str]:
    counts = _counts(mesh)
    h = sha256(canonical(counts))
    visited = set()

    def visit(group, prefix, depth):
        if depth > 9 or len(group) > 65536 or len(visited) > 100_000:
            raise ValueError("Oversized CFF mesh tree")
        address = h5py.h5o.get_info(group.id).addr
        if address in visited:
            raise ValueError("Cyclic or aliased CFF mesh")
        visited.add(address)
        for k in sorted(group.keys()):
            name = prefix + k
            node = _safe(group, k)
            if name == "cells/partition":
                continue
            if isinstance(node, h5py.Group):
                if prefix == "faces/nodes/":
                    attrs = {key: _single(node.attrs, key) for key in ("minId", "maxId") if key in node.attrs}
                    if len(group) > 1:
                        if set(attrs) != {"minId", "maxId"}:
                            raise ValueError("Missing CFF face section bounds")
                        h.update(canonical([name, attrs]))
                    elif attrs and attrs != {"minId": 1, "maxId": counts["faceCount"]}:
                        raise ValueError("CFF face section differs from face inventory")
                visit(node, name + "/", depth + 1)
                continue
            attrs = {key: _single(node.attrs, key) for key in ("minId", "maxId") if key in node.attrs}
            h.update(canonical([name, node.shape, node.dtype.str, attrs]))
            for chunk in blocks(node):
                if chunk.dtype.kind == "f" and not np.isfinite(chunk).all():
                    raise ValueError(f"Nonfinite mesh values in {name}")
                h.update(chunk.tobytes())

    visit(mesh, "", 0)
    return counts, h.hexdigest()


def _settings(text, *, clock_details=False):
    # Do not evaluate Scheme. V221 serialises one variable per line in these datasets.
    values = {}
    for match in re.finditer(r"^\(([^ \t\n()]+) (.*)\)$", text, re.MULTILINE):
        key = match[1]
        if key in values and (
            key in (*_PHYSICS, *pseudo.KEYS, "case-config", "flow/scheme", "rp-unsteady?")
            or clock_details
            and key in (*autotime.KEYS, "physical-time-step", "flow-time", "time-step")
        ):
            raise ValueError(f"Duplicate controlled variable: {key}")
        values[key] = match[2]
    return values


def _number(v):
    n = float(v)
    if not math.isfinite(n):
        raise ValueError("Nonfinite solver setting")
    return n


def _domain_record(domain: str):
    """V221 can reverse both domain order and variable order after read/write."""
    text = domain.strip()
    if text == "(64 ())":
        return text
    if not text.startswith("(64 (\n") or not text.endswith("\n)))"):
        raise ValueError("Unexpected CFF domain container")
    result = {}
    for group in text[6:-3].split("\n)\n"):
        first, *lines = group.strip().splitlines()
        if not re.fullmatch(r"\([1-9][0-9]*", first) or first in result or not lines:
            raise ValueError("Ambiguous CFF domain records")
        if any(not line.startswith("(") or not line.endswith(")") for line in lines):
            raise ValueError("Invalid CFF domain variable")
        result[first] = sorted(lines)
    return result


def _legacy(path):
    with path.open("rb") as stream:
        # Stop at the first binary section. Only read the bounded textual trailer for zones.
        head = stream.read(min(path.stat().st_size, _LIMIT)).decode("latin1")
        stream.seek(max(0, path.stat().st_size - _LIMIT))
        trailer = stream.read(_LIMIT).decode("latin1")
    head = head.split("\0", 1)[0].replace("\r", "")
    trailer = trailer[trailer.rfind("\0") + 1 :].replace("\r", "")
    marker = re.search(r"^\(39 \(", trailer, re.MULTILINE)
    if marker is None:
        raise ValueError("Expected V221 legacy Case thread records")
    end = trailer.find('\n(0 "', marker.start())
    threads = trailer[marker.start() : end if end > 0 else None].strip()

    def required(pattern):
        match = re.search(pattern, head, re.MULTILINE)
        if not match:
            raise ValueError("Incomplete legacy V221 Case header")
        return match[1]

    counts = {"dimension": int(required(r"^\(2 ([23])\)"))}
    for key, kind in (("cellCount", 12), ("nodeCount", 10), ("faceCount", 13)):
        counts[key] = int(required(rf"^\({kind} \(0 1 ([0-9a-fA-F]+) "), 16)
    domain = required(r"^(\(64 .+\))$")
    version = re.search(r'^\(0 "fluent(\d\d)\.(\d)\..*build-id: (\d+)"', head, re.MULTILINE)
    if not version:
        raise ValueError("Expected identifiable Fluent legacy Case")
    if re.search(r"\n\(29[ \n]", trailer):
        raise ValueError("Legacy profile sections require a separate review")
    return counts, None, head, threads, domain, ("V" + version[1] + version[2], int(version[3]))


def _origin(f):
    value = _text(f, "settings/Origin")
    m = re.fullmatch(r"ANSYS_FLUENT (\d\d)\.(\d) Build (\d+)", value)
    if not m:
        raise ValueError("Expected identifiable Fluent CFF origin")
    return "V" + m[1] + m[2], int(m[3])


def _cff(path, *, metadata_only=False):
    with h5py.File(path, "r") as f:
        version = _origin(f)
        if set(_safe(f, "meshes")) != {"1"}:
            raise ValueError("Only one CFF mesh is supported")
        mesh = _safe(f, "meshes/1")
        counts, geometry = (_counts(mesh), None) if metadata_only else _geometry(mesh)
        text = [_text(f, "settings/" + key + " Variables") for key in ("Rampant", "Thread", "Domain")]
        return counts, geometry, *text, version


def case_info(path: Path, *, clock_details=False, metadata_only=False) -> dict:
    path, ext = source_path(path, "cas")
    counts, geometry, raw, threads, domain, version = (
        _cff(path, metadata_only=metadata_only) if ext == ".cas.h5" else _legacy(path)
    )
    values = _settings(raw, clock_details=clock_details)
    cfg = values.get("case-config", "")
    flags = dict(re.findall(r"\(([\w/-]+\?) \. (#[tf])\)", cfg))
    if not {"rp-seg?", "rp-3d?", "rf-energy?", "rp-unsteady?"} <= flags.keys():
        raise ValueError("Missing V221 case-config identity")
    if (flags["rp-3d?"] == "#t") != (counts["dimension"] == 3):
        raise ValueError("Case dimension disagrees with the mesh")
    all_zones = _ZONE.findall(threads)
    zones = [{"id": int(z), "kind": t, "name": n.strip('"')} for z, t, n, d in all_zones if d == "1"]
    if (
        not zones
        or len(all_zones) != len(re.findall(r"^\(39 ", threads, re.MULTILINE))
        or (len({z["name"] for z in zones}) != len(zones) or len({z["id"] for z in zones}) != len(zones))
    ):
        raise ValueError("Ambiguous Case thread inventory")
    blocked = []
    if any(not _SAFE_NAME.fullmatch(z["name"]) for z in zones):
        blocked.append("noncanonical-zone-name")
    if "fluid" not in {z["kind"] for z in zones}:
        blocked.append("no-fluid-zone")
    if flags["rp-seg?"] != "#t":
        blocked.append("density-based")
    for k in ("sg-dynmesh?", "adapt/dynamic?", "floating-operating-pressure?", "rp-structure?"):
        if values.get(k) == "#t" or flags.get(k) == "#t":
            blocked.append(k)
    for k in ("monitor/commands", "uds/registered-models"):
        if values.get(k, "()") != "()":
            blocked.append(k)
    for k in (
        "autosave/frequency/data",
        "autosave/frequency/case",
        "autosave/flow-time-freq/data",
        "autosave/frequency/crank-angle",
    ):
        if _number(values.get(k, "0")) > 0:
            blocked.append(k)
    phase = phases(cfg, values, blocked)
    if phase and any(
        values.get(k) == "#t" or flags.get(k) == "#t"
        for k in ("rp-potential?", "rp-dual-potential?", "electric-conductivity/enabled?")
    ):
        blocked.append("electrical-multiphase-model")
    udf = udf_settings(values, threads, blocked)
    if phase and (flags["rf-energy?"] != "#t" or flags["rp-unsteady?"] != "#t"):
        blocked.append("boiling-requires-transient-energy")
    if values.get("residuals/print?") != "#t":
        blocked.append("residual-print-disabled")
    if not all(k in values for k in ("materials", "operating-pressure", "gravity?", "monitor/commands")):
        raise ValueError("Incomplete Case settings")
    # V221 may round-trip a simple shell material as a quoted symbol.
    normalized = re.sub(r'\(material \. "([A-Za-z0-9_-]+)"\)', r"(material . \1)", threads.strip())
    phys = {k: values.get(k) for k in _PHYSICS}
    phys.update(
        {
            k: v
            for k, v in values.items()
            if k.startswith("mp/boiling/") or (k.startswith("udf/") and k.endswith("-fcns"))
        }
    )
    phys["domain-record"] = _domain_record(domain)
    # 22.1 also rewrites the dormant structural time selector on fluid-only
    # Cases. Active structural models are independently blocked above.
    phys["case-config"] = re.sub(
        r"\((?:hyb-init|rp-unsteady|rp-dual-time|rp-structure-time)\? \. (?:#[tf]|[012])\)", "", cfg
    )
    info = {
        "format": "cff" if ext == ".cas.h5" else "legacy",
        **counts,
        "geometry_sha256": geometry,
        "boundary_sha256": sha256(normalized.encode("latin1")).hexdigest(),
        "physics_sha256": identity(phys),
        "zones": zones,
        "mode": "transient" if flags["rp-unsteady?"] == "#t" else "steady",
        "energy": flags["rf-energy?"] == "#t",
        "scheme": int(values["flow/scheme"]),
        "pressure_relaxation": _number(values["pressure/relax"]),
        "momentum_relaxation": _number(values["mom/relax"]),
        "dt": _number(values["physical-time-step"]),
        "inner": int(values["max-iterations-per-step"]),
        "release": version[0],
        "build": version[1],
        "udf": udf,
        "phases": phase,
        "blocked": sorted(set(blocked)),
    }
    if info["mode"] == "steady" and (
        info["scheme"] == 24 or values.get("pseudo-transient-formulation?") == "#t"
    ):
        info["pseudo_time"] = pseudo.settings(values)
    if clock_details and info["mode"] == "transient":
        info["time_controls"] = autotime.settings(values)
    return info


def guard(original, observed, *, mode: str, allow_legacy=False):
    if observed["blocked"]:
        raise ValueError("Protected Case has unsupported commands, hooks or model")
    if original["geometry_sha256"] is None and not allow_legacy:
        raise ValueError("Missing native legacy baseline")
    keys = [
        "cellCount",
        "faceCount",
        "nodeCount",
        "dimension",
        "boundary_sha256",
        "physics_sha256",
        "zones",
        "scheme",
        "energy",
        "udf",
        "phases",
    ]
    if original["geometry_sha256"] is not None:
        keys.append("geometry_sha256")
    differences = [key for key in keys if original[key] != observed[key]]
    if observed["mode"] != mode:
        differences.append("mode")
    if differences:
        raise ValueError("Protected Case changed: " + ", ".join(differences))


def open_ports(info: dict) -> list[str]:
    return [z["name"] for z in info["zones"] if z["kind"] in _OPEN]


def data_info(path: Path, info: dict, *, clock_details=False) -> dict:
    path, ext = source_path(path, "dat")
    if ext == ".dat.h5":
        with h5py.File(path, "r") as f:
            if _origin(f) != (info["release"], info["build"]):
                raise ValueError("Case/Data release or build mismatch")
            data = _text(f, "settings/Data Variables")
            name = _text(f, "settings/Case File")
            cells = _safe(f, "results/1/phase-1/cells")
            eulerian = info["phases"] and info["phases"]["mechanism"] == "eulerian-boiling"
            if "SV_P" not in cells or (
                not eulerian and ("SV_U" not in cells or (info["energy"] and "SV_T" not in cells))
            ):
                raise ValueError("Incompatible Data fields")
            if (
                info["energy"]
                and not eulerian
                and sum(len(_safe(cells, "SV_T/" + k)) for k in _safe(cells, "SV_T")) != info["cellCount"]
            ):
                raise ValueError("Temperature field size differs from the Case")
    else:
        with path.open("rb") as f:
            data = f.read(2 * 1024**2).split(b"\0", 1)[0].decode("latin1").replace("\r", "")
        sizes = re.search(r"^\(33 \((\d+) (\d+) (\d+)\)\)", data, re.MULTILINE)
        if not sizes or list(map(int, sizes.groups())) != [
            info[k] for k in ("cellCount", "faceCount", "nodeCount")
        ]:
            raise ValueError("Legacy Data grid differs from the Case")
        name = ""
    d = _settings(data, clock_details=clock_details)
    time_s, step = _number(d["flow-time"]), int(d["time-step"])
    if time_s < 0 or step < 0:
        raise ValueError("Negative restart clock")
    saved = d.get("autosave/solution-points", "")
    points = []
    for rec in re.split(r"(?=\(\d+ \(unsteady\? \. #)", saved):
        m = re.match(
            r"^\((\d+) \(unsteady\? \. (#[tf])\) \(flow-time \. (\S+?)\) \(time-step \. (\d+)\) "
            r'\(case-file \. "([^"]*)"\) \(data-file \. "([^"]*)"\)',
            rec,
        )
        if m and int(m[4]) == step and math.isclose(_number(m[3]), time_s, rel_tol=5e-11, abs_tol=1e-15):
            points.append(
                {
                    "iteration": int(m[1]),
                    "mode": "transient" if m[2] == "#t" else "steady",
                    "case": Path(m[5].replace("\\", "/")).name,
                    "imported": "(data-imported? . #t)" in rec,
                    "data": Path(m[6].replace("\\", "/")).name,
                }
            )
    # The Data may have been copied to the same basename as a historical
    # imported checkpoint. Never select a restart row by the current filename.
    current = [x for x in points if not x["imported"]] or points
    ref = Path(name.replace("\\", "/"))
    matches = [
        x for x in current if x["case"] in (ref.name, ref.stem, ref.stem.removesuffix(".cas"))
    ] or current
    if not matches:
        raise ValueError("Data has no matching saved flow-time/step identity")
    point = max(matches, key=lambda x: x["iteration"])
    if point["mode"] != info["mode"]:
        raise ValueError("Data time formulation differs from Case")
    extra = {}
    if clock_details and info["mode"] == "transient":
        extra["saved_dt_s"] = autotime.number(d.get("physical-time-step"))
    return {
        **extra,
        "step": step,
        "time_s": time_s,
        "case_reference": Path(name.replace("\\", "/")).name or point["case"],
        "iteration": point["iteration"],
    }


def _verify_pair_inventory(case, data, info):
    """Cross-check fluid cell ID coverage, including isothermal restarts."""
    from .fields import fluid_ranges

    with h5py.File(case, "r") as cf, h5py.File(data, "r") as df:
        active = fluid_ranges(_safe(cf, "meshes/1"), info)
        phase = info["phases"]
        paths = [(1, "SV_P")]
        eulerian = phase and phase["mechanism"] == "eulerian-boiling"
        if phase and "vapor_id" in phase:
            for component in ("vapor_id", "liquid_id"):
                paths.extend((phase[component], k) for k in ("SV_VOF", "SV_DENSITY"))
                if eulerian:
                    paths.extend(
                        (phase[component], k)
                        for k in ("SV_T", "SV_U", "SV_V", "SV_W")[: info["dimension"] + 1]
                    )
        if not eulerian:
            paths.extend((1, k) for k in ("SV_U", "SV_V", "SV_W")[: info["dimension"]])
            if info["energy"]:
                paths.append((1, "SV_T"))
        for phase_id, field in paths:
            group = _safe(df, f"results/1/phase-{phase_id}/cells/{field}")
            spans = []
            for k in group:
                ds = _safe(group, k)
                lo, hi = _single(ds.attrs, "minId") - 1, _single(ds.attrs, "maxId")
                if (
                    not isinstance(ds, h5py.Dataset)
                    or not 0 <= lo < hi <= info["cellCount"]
                    or ds.shape != (hi - lo,)
                    or ds.dtype.kind not in "iuf"
                ):
                    raise ValueError(f"Incompatible Data cell ID span for {field}")
                spans.append((lo, hi))
            _cover(active, spans, field)


def _cover(active, spans, field):
    """Require the union of non-overlapping Data spans to cover every fluid interval."""
    merged = []
    for lo, hi in sorted(spans):
        if merged and lo < merged[-1][1]:
            raise ValueError(f"Incompatible Data cell ID span for {field}")
        if merged and lo == merged[-1][1]:
            merged[-1] = (merged[-1][0], hi)
        else:
            merged.append((lo, hi))
    pos = 0
    for lo, hi in active:
        while pos < len(merged) and merged[pos][1] <= lo:
            pos += 1
        if pos == len(merged) or merged[pos][0] > lo or merged[pos][1] < hi:
            raise ValueError(f"Missing fluid cells in Data field {field}")


def _check_paired_data(case, ext, data, info, *, allow_renamed, clock_details):
    data, dext = source_path(data, "dat")
    if ext.endswith(".h5") != dext.endswith(".h5"):
        raise ValueError("Use matching Case and Data formats")
    restart = data_info(data, info, clock_details=clock_details)
    if ext.endswith(".h5"):
        _verify_pair_inventory(case, data, info)
    ref = restart["case_reference"].lower()
    renamed = ref not in (case.name.lower(), case.stem.lower(), case.name.lower().removesuffix(ext))
    if renamed and not allow_renamed:
        raise ValueError(_RENAMED)
    return restart, renamed


def metadata(case: Path, data: Path | None = None, *, allow_renamed=False):
    """Fast, explicitly unsealed lookup. Never used to prepare, run or replay a solve."""
    case, ext = source_path(case, "cas")
    info = case_info(case, clock_details=True, metadata_only=True)
    restart, renamed = None, False
    if data:
        restart, renamed = _check_paired_data(
            case, ext, data, info, allow_renamed=allow_renamed, clock_details=True
        )
    return {"case": info, "restart": restart, "renamed_pair": renamed}


def inspect(
    case: Path,
    data: Path | None = None,
    *,
    sha256_case=None,
    sha256_data=None,
    allow_renamed=False,
    clock_details=False,
):
    case, ext = source_path(case, "cas")
    csha = signature(case, sha256_case)
    info = case_info(case, clock_details=clock_details)
    files = {"source" + ext: csha}
    restart = None
    renamed = False
    if data:
        data, dext = source_path(data, "dat")
        dsha = signature(data, sha256_data)
        restart, renamed = _check_paired_data(
            case, ext, data, info, allow_renamed=allow_renamed, clock_details=clock_details
        )
        signature(data, dsha)
        files["source" + dext] = dsha
    elif sha256_data:
        raise ValueError("--data-sha256 requires --data")
    signature(case, csha)
    return {"case": info, "files": files, "restart": restart, "renamed_pair": renamed}
