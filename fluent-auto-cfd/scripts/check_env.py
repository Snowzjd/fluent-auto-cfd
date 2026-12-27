"""Read-only dependency check for one requested path. Uses the active interpreter."""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
from importlib import metadata
from pathlib import Path

# Installed Skill layout and source-tree layout both contain their own version and constraints.
SKILL = Path(__file__).resolve().parents[1]
ROOT = SKILL if (SKILL / "VERSION").is_file() else SKILL.parent
PROFILES = {
    "log": (None, set()),
    "probe": ("requirements-case.txt", {"numpy", "h5py"}),
    "case": ("requirements-case.txt", None),
    "mesh": ("requirements.txt", None),
    "post": ("requirements-post.txt", None),
}
_IMPORTS = {"pyyaml": "yaml", "vtk": "vtkmodules"}


def _constraints(filename, seen=None):
    if seen is None:
        seen = set()
    if filename in seen or not re.fullmatch(r"requirements(-[a-z]+)?\.txt", filename):
        raise ValueError("Invalid requirements include")
    seen.add(filename)
    for line in (ROOT / filename).read_text(encoding="utf8").splitlines():
        line = line.partition("#")[0].strip()
        if line.startswith("-r "):
            yield from _constraints(line[3:].strip(), seen)
        elif line:
            match = re.fullmatch(r"([a-zA-Z0-9_.-]+)((?:[=<>!].*)?)", line)
            if not match:
                raise ValueError("Unsupported dependency declaration")
            yield match[1].lower(), match[2]


def _status(version, constraints):
    # Basic numeric releases in the shipped requirements do not need a package manager.
    try:
        from packaging.specifiers import SpecifierSet
        from packaging.version import InvalidVersion
    except ImportError:
        if not re.fullmatch(r"\d+(?:\.\d+){0,3}", version):
            return "check_version"

        def parts(raw):
            xs = tuple(map(int, raw.split(".")))
            return xs + (0,) * (4 - len(xs))

        v = parts(version)
        for rule in filter(None, constraints.split(",")):
            m = re.fullmatch(r"(>=|<|==)(\d+(?:\.\d+){0,3})", rule)
            if not m:
                return "check_version"
            bound = parts(m[2])
            if not {">=": v >= bound, "<": v < bound, "==": v == bound}[m[1]]:
                return "version_mismatch"
        return "present"
    try:
        return "present" if version in SpecifierSet(constraints) else "version_mismatch"
    except InvalidVersion:
        return "check_version"


def check(profile):
    filename, wanted = PROFILES[profile]
    packages = {}
    for name, constraints in (_constraints(filename) if filename else ()):
        if wanted is not None and name not in wanted:
            continue
        try:
            version = metadata.version(name)
        except metadata.PackageNotFoundError:
            version = None
        present = (
            version is not None
            and importlib.util.find_spec(_IMPORTS.get(name, name)) is not None
        )
        packages[name] = {
            "constraint": constraints,
            "version": version,
            "status": _status(version, constraints) if present else "missing",
        }
    if wanted and set(packages) != wanted:
        raise ValueError("Incomplete dependency declarations")
    compatible = sys.version_info >= (3, 11) and all(
        p["status"] == "present" for p in packages.values()
    )
    return {
        "skill_version": (ROOT / "VERSION").read_text(encoding="ascii").strip(),
        "profile": profile,
        "python": sys.executable,
        "python_version": sys.version.split()[0],
        "python_312_tested_series": sys.version_info[:2] == (3, 12),
        "windows_64bit_host": sys.platform == "win32" and sys.maxsize > 2**32,
        "packages": packages,
        "declared_packages_available": compatible,
        "requirements_file": filename,
        "solver_started": False,
        "license_checked": False,
        "scope": "Checks installed metadata and import paths only. It does not load libraries or validate Fluent.",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=sorted(PROFILES), nargs="?", default="case")
    args = parser.parse_args(argv)
    try:
        result = check(args.profile)
    except (OSError, ValueError) as exc:
        print(json.dumps({"status": "failed", "error": str(exc)}), file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0 if result["declared_packages_available"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
