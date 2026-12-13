"""Read pure-nitrogen properties from the caller's REFPROP 9.1 Windows installation."""
from __future__ import annotations

import ctypes as ct
from ctypes import wintypes as wt
from math import isfinite
import os
from pathlib import Path


def _file_version(path: Path) -> str:
    version_api = ct.WinDLL("version.dll", use_last_error=True)
    size = version_api.GetFileVersionInfoSizeW
    size.argtypes = [wt.LPCWSTR, ct.POINTER(wt.DWORD)]
    size.restype = wt.DWORD
    read = version_api.GetFileVersionInfoW
    read.argtypes = [wt.LPCWSTR, wt.DWORD, wt.DWORD, ct.c_void_p]
    read.restype = wt.BOOL
    query = version_api.VerQueryValueW
    query.argtypes = [ct.c_void_p, wt.LPCWSTR, ct.POINTER(ct.c_void_p), ct.POINTER(wt.UINT)]
    query.restype = wt.BOOL

    count = size(str(path), None)
    if not count:
        raise ValueError("Cannot identify the REFPROP.EXE Windows file version")
    data = ct.create_string_buffer(count)
    value, length = ct.c_void_p(), wt.UINT()
    if not read(str(path), 0, count, data) or not query(data, "\\", ct.byref(value), ct.byref(length)):
        raise ValueError("Cannot read the REFPROP.EXE Windows file version")
    if length.value < 52:
        raise ValueError("Incomplete REFPROP.EXE Windows file version")
    magic, _, high, low = ct.cast(value, ct.POINTER(ct.c_uint32 * 4)).contents
    if magic != 0xFEEF04BD:
        raise ValueError("Invalid REFPROP.EXE Windows file version")
    return ".".join(str(part) for part in (high >> 16, high & 65535, low >> 16, low & 65535))


def _fortran_path(path: Path, capacity: int):
    # REFPROP 9.1 uses Windows narrow strings and fixed-length Fortran arguments.
    try:
        value = str(path).encode("mbcs", errors="strict")
    except UnicodeError as exc:
        raise ValueError("Use a REFPROP directory representable in the Windows system code page") from exc
    if len(value) >= capacity:
        raise ValueError("The REFPROP installation path exceeds the legacy API limit")
    return ct.create_string_buffer(value, capacity)


def _check(error, message, operation: str) -> None:
    if error.value:
        detail = message.raw.split(b"\0", 1)[0].decode("mbcs", errors="replace").strip()
        raise ValueError(f"REFPROP {operation} returned {error.value}" + (f". {detail}" if detail else ""))


class RefpropNitrogen:
    """Small REFPROP 9.1 adapter matching the qualified pure-nitrogen TP input."""

    def __init__(self, root: Path):
        if os.name != "nt" or ct.sizeof(ct.c_void_p) != 8:
            raise ValueError("Local REFPROP 9.1 reconstruction requires 64-bit Python on Windows")
        root = root.resolve(strict=True)
        executable = root / "REFPROP.EXE"
        nitrogen = root / "FLUIDS" / "NITROGEN.FLD"
        mixing = root / "FLUIDS" / "HMX.BNC"
        self.dll_path = root / "REFPRP64.DLL"
        for file in (executable, self.dll_path, nitrogen, mixing):
            if not file.is_file():
                raise ValueError(f"REFPROP installation is missing {file.name}")

        self.version = _file_version(executable)
        if self.version != "9.1.0.0":
            raise ValueError(f"REFPROP 9.1.0.0 is required. Found REFPROP.EXE {self.version}")
        self._dll = ct.WinDLL(str(self.dll_path), use_last_error=True)
        real = ct.POINTER(ct.c_double)
        integer = ct.POINTER(ct.c_int)
        buffer, length = ct.POINTER(ct.c_char), ct.c_size_t
        signatures = {
            "RPVersion": [buffer, length],
            "SETUPdll": [integer, buffer, buffer, buffer, integer, buffer, length, length, length, length],
            "WMOLdll": [real, real],
            "CRITPdll": [real, real, real, real, integer, buffer, length],
            "TPFLSHdll": [real]*15 + [integer, buffer, length],
            "TRNPRPdll": [real]*5 + [integer, buffer, length],
        }
        for name, arguments in signatures.items():
            try:
                function = getattr(self._dll, name)
            except AttributeError as exc:
                raise ValueError(f"Unsupported REFPROP DLL. Missing {name}") from exc
            function.argtypes = arguments
            function.restype = None

        version_string = ct.create_string_buffer(255)
        self._dll.RPVersion(version_string, len(version_string))
        reported = version_string.value.decode("ascii", errors="replace").strip()
        if reported != "9.1":
            raise ValueError(f"REFPROP 9.1 DLL is required. DLL reported {reported!r}")

        fluid = _fortran_path(nitrogen, 10000)
        mix = _fortran_path(mixing, 255)
        reference = ct.create_string_buffer(b"DEF")
        error, message = ct.c_int(), ct.create_string_buffer(255)
        self._dll.SETUPdll(ct.byref(ct.c_int(1)), fluid, mix, reference, ct.byref(error), message,
                           len(fluid), len(mix), 3, len(message))
        _check(error, message, "SETUP")

        self._composition = (ct.c_double * 20)(1.0)
        weight = ct.c_double()
        self._dll.WMOLdll(self._composition, ct.byref(weight))
        self._weight = weight.value
        if not isfinite(self._weight) or self._weight <= 0:
            raise ValueError("Invalid REFPROP molecular weight")
        critical_t, critical_p, critical_density = (ct.c_double() for _ in range(3))
        self._dll.CRITPdll(self._composition, ct.byref(critical_t), ct.byref(critical_p),
                           ct.byref(critical_density), ct.byref(error), message, len(message))
        _check(error, message, "CRITP")
        self._critical_temperature_k = critical_t.value
        self._critical_pressure_pa = critical_p.value * 1000.0
        if not all(isfinite(value) and value > 0 for value in
                   (self._critical_temperature_k, self._critical_pressure_pa)):
            raise ValueError("Invalid REFPROP critical point")

    def tp(self, temperature_k: float, pressure_pa: float) -> dict:
        if not all(isfinite(value) and value > 0 for value in (temperature_k, pressure_pa)):
            raise ValueError("Expected finite positive temperature in K and absolute pressure in Pa")
        if temperature_k <= self._critical_temperature_k or pressure_pa <= self._critical_pressure_pa:
            raise ValueError("Expected temperature and pressure above nitrogen's critical point")
        double, ref = ct.c_double, ct.byref
        temperature, pressure = double(temperature_k), double(pressure_pa / 1000.0)
        density, liquid_density, vapor_density = double(), double(), double()
        liquid, vapor = (double * 20)(), (double * 20)()
        quality, energy, enthalpy, entropy, cv, cp, sound_speed = (double() for _ in range(7))
        error, message = ct.c_int(), ct.create_string_buffer(255)
        self._dll.TPFLSHdll(ref(temperature), ref(pressure), self._composition, ref(density),
                            ref(liquid_density), ref(vapor_density), liquid, vapor, ref(quality),
                            ref(energy), ref(enthalpy), ref(entropy), ref(cv), ref(cp), ref(sound_speed),
                            ref(error), message, len(message))
        _check(error, message, "TPFLSH")
        if quality.value != 999 or not isfinite(density.value) or density.value <= 0:
            raise ValueError("REFPROP TPFLSH did not return a valid supercritical state")

        viscosity, conductivity = double(), double()
        self._dll.TRNPRPdll(ref(temperature), ref(density), self._composition, ref(viscosity),
                            ref(conductivity), ref(error), message, len(message))
        _check(error, message, "TRNPRP")
        if not all(isfinite(value) and value > 0 for value in (viscosity.value, conductivity.value)):
            raise ValueError("REFPROP returned invalid transport properties")

        molar_mass = self._weight / 1000.0
        cp_si = cp.value / molar_mass
        viscosity_si = viscosity.value * 1.e-6
        return {
            "temperature_k": temperature_k, "pressure_pa": pressure_pa, "phase": "supercritical",
            "reference_state": "DEF", "fluids": ["NITROGEN.FLD"], "mole_fractions": [1.0],
            "molecular_weight_g_mol": self._weight,
            "refprop_version": self.version, "refprop_version_source": "REFPROP.EXE Windows file version",
            "density_kg_m3": density.value * self._weight,
            "cp_j_kg_k": cp_si, "enthalpy_j_kg": enthalpy.value / molar_mass,
            "dynamic_viscosity_pa_s": viscosity_si, "thermal_conductivity_w_m_k": conductivity.value,
            "prandtl": cp_si * viscosity_si / conductivity.value,
        }

