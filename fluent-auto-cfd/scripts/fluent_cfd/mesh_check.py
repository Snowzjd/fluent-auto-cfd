"""Parse Fluent Solver mesh checks into independently verifiable evidence."""

from __future__ import annotations

import math
import re


_NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
_COMMAND = re.compile(r"(?m)^>[ \t]*(/\S+)(?:[ \t]+[^\r\n]*)?[ \t]*$")
_EXPECTED = {
    "annulus_fluid": ("fluid", "cell", 23040),
    "inner_fluid": ("fluid", "cell", 20480),
    "tube_wall": ("solid", "cell", 3840),
    "annulus_fluid_inlet": ("velocity-inlet", "face", 1152),
    "annulus_fluid_outlet": ("pressure-outlet", "face", 1152),
    "exterior:tube_wall": ("wall", "face", 384),
    "inner_fluid_inlet": ("velocity-inlet", "face", 1024),
    "inner_fluid_outlet": ("pressure-outlet", "face", 1024),
    "inner_tube_interface": ("wall", "face", 1280),
    "outer_tube_interface": ("wall", "face", 1280),
    "walls_annulus_fluid": ("wall", "face", 1280),
    "interior-annulus_fluid": ("interior", "face", 66688),
    "interior-inner_fluid": ("interior", "face", 59776),
    "interior-tube_wall": ("interior", "face", 10048),
    # Fluent creates these when the two-owner interfaces are read. The input
    # listing does not include independent face counts for created shadows.
    "inner_tube_interface-shadow": ("wall", "face", None),
    "outer_tube_interface-shadow": ("wall", "face", None),
}


def _sections(text):
    if not isinstance(text, str) or not text:
        raise ValueError("missing Fluent transcript")
    commands = list(_COMMAND.finditer(text))
    return [(match.group(1).lower(), match.group(0),
             text[match.end():commands[index + 1].start() if index + 1 < len(commands) else len(text)])
            for index, match in enumerate(commands)]


def _first(sections, name):
    for command, line, body in sections:
        if command == name:
            return line, body
    raise ValueError(f"missing Fluent command {name}")


def _number(value, label):
    try:
        result = float(value)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"invalid {label}") from exc
    if not math.isfinite(result):
        raise ValueError(f"non-finite {label}")
    return result


def _one(pattern, text, label):
    found = re.findall(pattern, text, re.IGNORECASE | re.MULTILINE)
    if len(found) != 1:
        raise ValueError(f"missing or ambiguous {label}")
    return found[0]


def _read_census(body):
    """Parse the V221 ASCII and HDF5 Solver mesh-read summaries."""
    hdf_nodes = re.findall(r"^[ \t]*(\d+)[ \t]+nodes,[ \t]+\d+[ \t]+node[ \t]+zones?[ \t]*\.\.\.",
                           body, re.IGNORECASE | re.MULTILINE)
    ascii_nodes = re.findall(r"^[ \t]*(\d+)[ \t]+nodes\.", body, re.IGNORECASE | re.MULTILINE)
    if len(hdf_nodes) + len(ascii_nodes) != 1:
        raise ValueError("missing or ambiguous node count")
    node_count = int((hdf_nodes or ascii_nodes)[0])
    if node_count <= 0:
        raise ValueError("nonpositive node count")
    # HDF summaries contain a total row and separate per-zone rows. ASCII
    # summaries contain per-zone rows followed by a final period instead.
    row_pattern = (r"^[ \t]*(\d+)[ \t]+([^\r\n]+?)[ \t]+(cells|faces),[ \t]*"
                   r"zone(?:[ \t]+id[ \t]*:[ \t]*|[ \t]+)(\d+)[ \t]*(?:\.|$)")
    read_rows = re.findall(row_pattern, body, re.IGNORECASE | re.MULTILINE)
    counts = {}
    for count, description, entity, zone_id in read_rows:
        zone_id = int(zone_id)
        if zone_id in counts or int(count) <= 0:
            raise ValueError("duplicate or empty mesh-read zone")
        counts[zone_id] = {"count": int(count), "description": description.strip().lower(),
                           "kind": "cell" if entity.lower() == "cells" else "face"}
    if not any(row["kind"] == "cell" for row in counts.values()) or not any(row["kind"] == "face" for row in counts.values()):
        raise ValueError("missing mesh cell or face census")
    if hdf_nodes:
        for entity in ("cell", "face"):
            total, zone_count = _one(
                rf"^[ \t]*(\d+)[ \t]+{entity}s,[ \t]+(\d+)[ \t]+{entity}[ \t]+zones?[ \t]*\.\.\.",
                body, f"HDF {entity} summary")
            values = [row["count"] for row in counts.values() if row["kind"] == entity]
            if int(total) != sum(values) or int(zone_count) != len(values):
                raise ValueError(f"HDF {entity} summary differs from zone census")
    return node_count, counts


def parse_mesh(text: str, *, double_pipe: bool = True) -> dict:
    """Read Fluent mesh evidence, with optional DOUBLE-PIPE regression gates.

    Native errors and transcript/process lifecycle are assessed by the caller.
    This function never equates the cell squish index with volume skewness.
    """
    sections = _sections(text)
    read = next(((line, body) for command, line, body in sections
                 if command in {"/file/read-case", "/file/read-case-data", "/file/read-mesh"}), None)
    if read is None or not re.search(r'(?im)^[ \t]*Reading[ \t]+(?:from[ \t]+[^"\r\n]*)?"[^"\r\n]+"', read[1]):
        raise ValueError("missing witnessed Fluent mesh read")
    node_count, counts = _read_census(read[1])

    _, mesh_check = _first(sections, "/mesh/check")
    if not re.search(r"(?m)^\s*Done\.\s*$", mesh_check):
        raise ValueError("mesh/check did not complete")
    extents = {}
    for axis in "xyz":
        low, high = _one(rf"^\s*{axis}-coordinate:\s*min\s*\(m\)\s*=\s*({_NUMBER})\s*,\s*max\s*\(m\)\s*=\s*({_NUMBER})",
                         mesh_check, f"{axis} extent")
        low, high = _number(low, f"{axis} minimum"), _number(high, f"{axis} maximum")
        if high < low:
            raise ValueError(f"reversed {axis} extent")
        extents[axis] = [low, high]
    if sum(high > low for low, high in extents.values()) < 2:
        raise ValueError("mesh does not have positive spatial dimensions")
    minimum_volume = _number(_one(rf"^\s*minimum volume\s*\(m3\)\s*:\s*({_NUMBER})", mesh_check,
                                  "minimum volume"), "minimum volume")
    total_volume = _number(_one(rf"^\s*total volume\s*\(m3\)\s*:\s*({_NUMBER})", mesh_check,
                                "total volume"), "total volume")
    if minimum_volume <= 0 or total_volume <= 0:
        raise ValueError("nonpositive minimum or total volume")

    _, quality = _first(sections, "/mesh/quality")
    oq = _number(_one(rf"^\s*Minimum Orthogonal Quality\s*=\s*({_NUMBER})", quality,
                      "minimum orthogonal quality"), "minimum orthogonal quality")
    if not 0 <= oq <= 1:
        raise ValueError("orthogonal quality outside [0, 1]")

    _, listing = _first(sections, "/define/boundary-conditions/list-zones")
    rows = re.findall(r"^\s*(\d+)\s+(\S+)\s+(\S+)\s+(?:(\S+)\s+)?(cell|face)\s*$",
                      listing, re.IGNORECASE | re.MULTILINE)
    zones, ids = {}, set()
    for zone_id, name, kind, material, entity in rows:
        zone_id = int(zone_id)
        if name in zones or zone_id in ids:
            raise ValueError("duplicate zone name or id")
        ids.add(zone_id)
        entry = {"id": zone_id, "type": kind.lower(), "kind": entity.lower(), "material": material or None}
        if zone_id in counts:
            source = counts[zone_id]
            if source["kind"] != entity.lower():
                raise ValueError(f"zone kind differs from mesh read: {name}")
            entry["count"] = source["count"]
        zones[name] = entry
    if not zones or not any(row["kind"] == "cell" for row in zones.values()) or not any(row["kind"] == "face" for row in zones.values()):
        raise ValueError("missing cell or face zone listing")
    missing = set(counts) - ids
    omitted = re.findall(r"(?m)^\s*Skipping zone (\S+) \(not referenced by grid\)\.", read[1])
    periodic_note = None
    if missing or omitted:
        # V221 can collapse a single translational periodic pair into its
        # primary zone. Retain the omitted source row as evidence, never as
        # a boundary the user can assign. Ambiguity remains a hard failure.
        primaries = [(name, info) for name, info in zones.items() if info["type"] == "periodic"]
        if double_pipe or len(missing) != 1 or len(omitted) != 1 or len(primaries) != 1:
            raise ValueError("mesh-read zones absent from zone listing")
        shadow_id = next(iter(missing))
        shadow = counts[shadow_id]
        name, primary = primaries[0]
        if (omitted[0] in zones or shadow["kind"] != "face"
                or shadow["description"].split()[-1] != "shadow"
                or primary.get("count") != shadow["count"]
                or counts[primary["id"]]["description"].split()[-1] != "periodic"):
            raise ValueError("unconfirmed periodic shadow in native listing")
        vector = []
        for axis in "xyz":
            prefix = rf"Periodic zone\s+{primary['id']}:\s+" if axis == "x" else ""
            lo, hi = _one(rf"^\s*{prefix}{axis}-translation: min \(m\) = ({_NUMBER}), max \(m\) = ({_NUMBER})",
                          mesh_check, f"periodic {axis} translation")
            lo, hi = _number(lo, "periodic min"), _number(hi, "periodic max")
            if not math.isclose(lo, hi, rel_tol=1e-6, abs_tol=1e-12):
                raise ValueError("nonuniform periodic translation")
            vector.append(lo)
        if not any(vector):
            raise ValueError("zero periodic translation")
        periodic_note = {"listed": name, "unlisted": omitted[0], "source_shadow_id": shadow_id,
                         "faces": shadow["count"], "translation_m": vector}

    result = {"zones": zones, "node_count": node_count,
              "cell_count": sum(row["count"] for row in counts.values() if row["kind"] == "cell"),
              "face_count": sum(row["count"] for row in counts.values() if row["kind"] == "face"),
              "extents_m": extents, "minimum_volume_m3": minimum_volume,
              "total_volume_m3": total_volume, "min_orthogonal_quality": oq}
    if not double_pipe:
        if periodic_note:
            result["periodic_readback"] = periodic_note
        return result

    if node_count != 50421 or result["cell_count"] != 47360 or result["face_count"] != 145088:
        raise ValueError("double-pipe mesh census mismatch")
    expected_extents = {"x": (-.008, .008), "y": (-.008, .008), "z": (0., .020)}
    for axis, bounds in expected_extents.items():
        if not all(math.isclose(actual, target, rel_tol=1e-6, abs_tol=1e-10)
                   for actual, target in zip(extents[axis], bounds)):
            raise ValueError(f"double-pipe {axis} extent mismatch")
    if not math.isclose(total_volume, 4.014782067898802e-6, rel_tol=1e-6):
        raise ValueError("double-pipe total volume mismatch")
    if set(zones) != set(_EXPECTED):
        raise ValueError("double-pipe zone inventory mismatch")
    for name, (kind, entity, count) in _EXPECTED.items():
        zone = zones[name]
        if zone["type"] != kind or zone["kind"] != entity or (count is not None and zone.get("count") != count):
            raise ValueError(f"double-pipe zone mismatch: {name}")
        if count is None and "count" in zone:
            raise ValueError(f"unexpected shadow source census: {name}")
        if entity == "face" and count is not None:
            description = counts[zone["id"]]["description"].split()
            if not description or description[-1] != kind:
                raise ValueError(f"double-pipe source face type mismatch: {name}")
    if oq < .15:
        raise ValueError("double-pipe orthogonal quality below 0.15")

    skew_sections = [(line, body) for command, line, body in sections
                     if command == "/report/volume-integrals/maximum" and
                     re.search(r"\bcell-equivolume-skew\b", line, re.IGNORECASE)]
    if len(skew_sections) != 1:
        raise ValueError("missing or ambiguous cell-equivolume-skew report")
    line, body = skew_sections[0]
    if not re.search(r"Cell Equivolume Skew", body, re.IGNORECASE):
        raise ValueError("missing cell-equivolume-skew report header")
    zone_skews = {}
    for name in ("inner_fluid", "annulus_fluid", "tube_wall", "Net"):
        raw = _one(rf"^\s*{re.escape(name)}\s+({_NUMBER})\s*$", body, f"skew {name}")
        value = _number(raw, f"skew {name}")
        if not 0 <= value <= 1:
            raise ValueError(f"skew outside [0, 1]: {name}")
        zone_skews[name] = value
    if not math.isclose(zone_skews["Net"], max(zone_skews[n] for n in ("inner_fluid", "annulus_fluid", "tube_wall")), rel_tol=1e-5, abs_tol=1e-8):
        raise ValueError("Net skew disagrees with the domain maxima")
    if zone_skews["Net"] > .85:
        raise ValueError("double-pipe volume skew exceeds 0.85")
    result.update(max_equivolume_skew=zone_skews["Net"], equivolume_skew_by_domain={k: v for k, v in zone_skews.items() if k != "Net"})
    return result
