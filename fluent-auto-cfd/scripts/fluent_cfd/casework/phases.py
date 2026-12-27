"""Read the active V221 phase interaction, never infer it from default constants."""

from __future__ import annotations

import math
import re

from .storage import regular, signature


def _named_setting(text: str, name: str):
    if len(re.findall(r"\(" + re.escape(name) + r"\s", text)) != 1:
        return None
    m = re.search(r"\(" + re.escape(name) + r" \(constant \. ([^() ]+)\)\)", text)
    if m:
        n = float(m[1])
        if not math.isfinite(n):
            raise ValueError(f"Nonfinite phase setting {name}")
        return n
    return None


def phases(cfg: str, values: dict, blocked: list) -> dict | None:
    m = re.search(r"\(sg-mphase\? \. ([^() ]+)\)", cfg)
    if not m:
        raise ValueError("No phase model in case-config")
    model = m[1]
    if model == "#f":
        return None
    raw = values["domains"]
    # IDs are explicit. Vapor can be the primary or the secondary phase.
    domains = {int(i): name for i, name in re.findall(r"\(\((\d+) phase-domain ([a-zA-Z0-9_.:-]+)\)", raw)}
    mechanism = re.findall(r"\(mass-transfer \((\d+) (\d+) \(([\w-]+)\b", raw)
    if len(domains) != 2 or len(mechanism) != 1:
        blocked.append("expected-two-phases-and-one-mass-transfer-pair")
        return {"model": model, "mechanism": "unknown"}
    liquid, vapor, kind = mechanism[0]
    liquid, vapor = int(liquid), int(vapor)
    if {liquid, vapor} != set(domains):
        blocked.append("ambiguous-phase-pair")
        return {"model": model, "mechanism": "unknown"}
    selected = re.search(r"\(evap-cond-model-option \(([\w-]+) \.", raw)
    if model == "vof" and kind == "evaporation-condensation" and selected and selected[1] == "evap-cond-lee":
        name = "vof-lee"
    elif model in ("eulerian", "eulerian-model", "multi-fluid") and kind in ("boiling", "wall-boiling"):
        name = "eulerian-boiling"
        closures = {}
        if values.get("mp/boiling/rpi-model?") == "#t":
            for key in ("bubble-departure-diameter", "bubble-departure-frequency",
                        "nucleate-site-density", "area-influence-coeff"):
                law = re.search(r"\(" + key + r"\s+\(([\w-]+)\b", raw)
                if not law or law[1] == "none":
                    blocked.append("rpi-missing-" + key)
                else:
                    closures[key] = law[1]
        if values.get("mp/boiling-model?") != "#t":
            blocked.append("wall-boiling-switch-inactive")
        heat = re.findall(r"\(heat-coeff\s+\(([^\s()]+)\s+([^\s()]+)\s+\(([\w-]+)", raw)
        if (
            len(heat) != 1
            or heat[0][2] == "none"
            or set(heat[0][:2]) not in (set(domains.values()), {str(k) for k in domains})
        ):
            blocked.append("wall-boiling-needs-interphase-heat-exchange")
    else:
        blocked.append("unrecognized-boiling-mechanism")
        name = kind
    return {
        "model": model,
        "mechanism": name,
        **({
            "wall_heat": heat[0][2] if len(heat) == 1 else None,
            "wall_laws": closures,
            "rpi": values.get("mp/boiling/rpi-model?") == "#t",
        } if name == "eulerian-boiling" else {}),
        "liquid_id": liquid,
        "vapor_id": vapor,
        "liquid": domains[liquid],
        "vapor": domains[vapor],
        "lee_evaporation_per_s": _named_setting(raw, "lee-evap-freq") if name == "vof-lee" else None,
        "lee_condensation_per_s": _named_setting(raw, "lee-cond-freq") if name == "vof-lee" else None,
        "saturation_temperature_k": _named_setting(raw, "sat-temperature"),
    }


def udf_settings(values, threads, blocked):
    lib = values.get("udf/libname", "()")
    files = values.get("udf/compile/files", "()")
    hooks = {k: v for k, v in values.items() if k.startswith("udf/") and k.endswith("-fcns") and v != "()"}
    if lib == files == "()" and not hooks and "::" not in threads:
        return None
    m = re.fullmatch(r'\("([A-Za-z][A-Za-z0-9_]{0,40})"\)', lib)
    if not m:
        blocked.append("requires-one-local-compiled-udf")
        return None
    library = m[1]
    q = re.fullmatch(
        r'\(\("' + re.escape(library) + r'" \(source((?: "[A-Za-z_][A-Za-z0-9_-]{0,96}\.c")+)\) '
        r'\(header((?: "[A-Za-z_][A-Za-z0-9_-]{0,96}\.h")*)\)\)\)',
        files,
    )
    if not q or values.get("udf/use-auto-recompile?") != "#t":
        blocked.append("missing-or-nonlocal-udf-source-manifest")
        return None
    names = re.findall(r'"([^"]+)"', files)[1:]
    if not names or len(names) > 48 or len({name.lower() for name in names}) != len(names):
        blocked.append("ambiguous-udf-source-manifest")
    if any(re.fullmatch(r"(?i)(?:con|prn|aux|nul|com\d|lpt\d)\.[ch]", x) for x in names):
        blocked.append("reserved-udf-source-name")
    return {"library": library, "files": names, "hooks": sorted(hooks)}


def udf_hashes(info: dict, folder) -> dict:
    udf = info["udf"]
    if not udf:
        if folder is not None:
            raise ValueError("The given Case does not declare a supported UDF")
        return {}
    if folder is None:
        raise ValueError("This Case requires an audited --trusted-udf-dir with its exact source list")
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError("Expected a trusted local UDF source directory")
    result = {}
    for name in udf["files"]:
        source = regular(folder / name)
        if source.parent != folder.resolve() or source.stat().st_size > 32 * 1024**2:
            raise ValueError(f"Invalid UDF source {name}")
        result[name] = signature(source)
    return result
