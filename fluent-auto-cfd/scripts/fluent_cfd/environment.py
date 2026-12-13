"""Find and verify a local Fluent installation without starting it."""

from __future__ import annotations

import ctypes as ct
from ctypes import wintypes as wt
import os
from pathlib import Path
import re


_RELEASE = re.compile(r"V\d{3}")
_BIN = Path("fluent", "ntbin", "win64", "fluent.exe")


def _version_from_file(executable: Path) -> str:
    if os.name != "nt":
        raise RuntimeError("Fluent executable verification requires Windows")
    api = ct.WinDLL("version", use_last_error=True)
    api.GetFileVersionInfoSizeW.argtypes = (wt.LPCWSTR, ct.c_void_p)
    api.GetFileVersionInfoSizeW.restype = wt.DWORD
    api.GetFileVersionInfoW.argtypes = (wt.LPCWSTR, wt.DWORD, wt.DWORD, ct.c_void_p)
    api.GetFileVersionInfoW.restype = wt.BOOL
    api.VerQueryValueW.argtypes = (ct.c_void_p, wt.LPCWSTR, ct.c_void_p, ct.c_void_p)
    api.VerQueryValueW.restype = wt.BOOL

    name = str(executable)
    size = api.GetFileVersionInfoSizeW(name, None)
    if not size:
        raise RuntimeError(f"Cannot read Fluent version resource: {executable}")
    resource = ct.create_string_buffer(size)
    if not api.GetFileVersionInfoW(name, 0, size, resource):
        raise RuntimeError(f"Cannot read Fluent version resource: {executable}")

    fixed = ct.POINTER(wt.DWORD)()
    length = wt.UINT()
    if not api.VerQueryValueW(resource, "\\", ct.byref(fixed), ct.byref(length)):
        raise RuntimeError(f"Missing Fluent version information: {executable}")
    if length.value < 52 or fixed[0] != 0xFEEF04BD:
        raise RuntimeError(f"Invalid Fluent version information: {executable}")
    major, minor = divmod(fixed[2], 1 << 16)
    release = f"V{major}{minor}"
    if not _RELEASE.fullmatch(release):
        raise RuntimeError(f"Unrecognized Fluent file version {major}.{minor}: {executable}")
    return release


def _verify(exe: Path) -> tuple[Path, str]:
    try:
        executable = exe.expanduser().resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise RuntimeError(f"Fluent executable path does not exist: {exe}") from exc
    if not executable.is_file() or executable.name.casefold() != "fluent.exe":
        raise RuntimeError(f"Expected a Fluent launcher executable (fluent.exe): {executable}")
    return executable, _version_from_file(executable)


def _candidates():
    roots = [
        Path(value) for key, value in os.environ.items()
        if re.fullmatch(r"AWP_ROOT\d{3}", key, flags=re.IGNORECASE) and value
    ]
    for root in roots:
        yield root / _BIN

    parents = {root.parent for root in roots}
    parents.update(
        Path(os.environ[key]) / "ANSYS Inc"
        for key in ("ProgramFiles", "ProgramW6432")
        if os.environ.get(key)
    )
    for parent in sorted(parents):
        yield from (
            root / _BIN
            for root in sorted(parent.glob("v[0-9][0-9][0-9]"))
        )
    for entry in os.get_exec_path():
        if entry:
            yield Path(entry.strip('"')) / "fluent.exe"


def discover() -> list[dict]:
    """Return local launcher paths and releases verified from file metadata."""
    found = {}
    checked = set()
    for path in _candidates():
        key = os.path.normcase(os.path.abspath(path))
        if key in checked:
            continue
        checked.add(key)
        try:
            executable, version = _verify(path)
        except RuntimeError:
            continue
        found[executable] = {"executable": str(executable), "version": version}
    return sorted(found.values(), key=lambda item: (item["version"], item["executable"]))


def select_fluent(exe: Path | str | None = None, version: str = "V221") -> Path:
    """Choose one verified installation of the requested release."""
    release = version.upper()
    if not _RELEASE.fullmatch(release):
        raise RuntimeError(f"Invalid Fluent release: {version!r}")
    if exe is not None:
        executable, actual = _verify(Path(exe))
        if actual != release:
            raise RuntimeError(f"Incompatible Fluent release {actual}; expected {release}: {executable}")
        return executable

    installations = discover()
    matching = [Path(item["executable"]) for item in installations if item["version"] == release]
    if len(matching) == 1:
        return matching[0]
    if matching:
        paths = ", ".join(map(str, matching))
        raise RuntimeError(f"Multiple Fluent {release} installations found; specify an executable: {paths}")
    detected = ", ".join(sorted({item["version"] for item in installations})) or "none"
    raise RuntimeError(f"Fluent {release} was not found (detected releases: {detected})")
