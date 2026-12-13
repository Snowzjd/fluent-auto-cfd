"""Read active V221 property methods from both summary and Scheme data. Never evaluate Scheme."""
from __future__ import annotations

from math import isclose
import re

from ..setup_audit import _one, _section, _row
from .material_library import TemperatureTable
from .nitrogen import MOLECULAR_WEIGHT, validate_nitrogen

_FIELDS = {
    "density_kg_m3": ("density", "Density kg/m^3"),
    "specific_heat_j_kg_k": ("specific-heat", "Cp (Specific Heat) J/(kg K)"),
    "thermal_conductivity_w_m_k": ("thermal-conductivity", "Thermal Conductivity W/(m K)"),
    "dynamic_viscosity_pa_s": ("viscosity", "Viscosity kg/(m s)"),
}
_NUM = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][-+]?\d+)?"


def _children(body):
    """Return the direct child lists of one settings record, without nested defaults."""
    if any(ch in body for ch in ('"', "'", ";")):
        raise ValueError("Unexpected quoted expression in native materials")
    result = []
    depth = 0
    for i, char in enumerate(body):
        if char == "(":
            if not depth:
                start = i + 1
            depth += 1
        elif char == ")":
            depth -= 1
            if depth < 0:
                raise ValueError("Unbalanced material record")
            if not depth:
                result.append(body[start:i])
        elif not depth and not char.isspace():
            raise ValueError("Unexpected token between material records")
    if depth or not result:
        raise ValueError("Missing or unbalanced material records")
    return result


def _entry(items, name):
    matches = [item[len(name)+1:] for item in items if item.startswith(name+" ")]
    if len(matches) != 1:
        raise ValueError(f"Missing or duplicate material entry {name}")
    return matches[0]


def _constant(records, block, key, label, target):
    method = _children(_entry(records, key))[0]
    match = re.fullmatch(r"constant \. (" + _NUM + ")", method)
    if not match or float(match[1]) != target:
        raise ValueError(f"Invalid active constant for {key}")
    return _row(block,label+" constant",target)


def _verify_table(records, block, key, label, target):
    native = _children(_entry(records,key))[0]
    prefix = "polynomial piecewise-linear "
    if not native.startswith(prefix):
        raise ValueError("Expected active piecewise-linear material method for "+key)
    printed = _one(rf"^{re.escape(label)} polynomial (.+)$",block,label)
    for body, sep, displayed in ((native[len(prefix):],r" \. ",False),(printed," ",True)):
        entries = _children(body)
        if len(entries) != len(target.values):
            raise ValueError("Incomplete V221 temperature table for "+key)
        for index, (pair,t,v) in enumerate(zip(entries,target.temperature_k,target.values,strict=True)):
            match = re.fullmatch(f"({_NUM}){sep}({_NUM})",pair)
            if not match or float(match[1]) != t:
                raise ValueError(f"Invalid {key} temperature knot {index}")
            value = float(match[2])
            # Check the full settings value separately. Summary uses eight significant digits.
            if not (value == float(format(v, ".8g")) if displayed else isclose(value,v,rel_tol=1.e-13)):
                raise ValueError(f"Wrong {key} property at knot {index}")


def audit_tables(summary, settings, case):
    validate_nitrogen(case)
    section = _section(summary,"Material Properties","Cell Zone Conditions")
    raw = _one(r"^\(materials \((.+)\)\)$",settings,"material database")
    database = _children(raw)
    result = {}
    for material in (case.materials.fluid,case.materials.solid):
        name, kind = material.fluent_name, material.kind
        block = _one(rf"^Material: {name} \({kind}\)\n([\s\S]*?)(?=^Material: |\Z)",section,name)
        entries = _children(_entry(database, name+" "+kind))
        result[name] = {}
        for field,(key,label) in _FIELDS.items():
            prop = getattr(material,field)
            if isinstance(prop,TemperatureTable):
                _verify_table(entries,block,key,label,prop)
                result[name][field] = {"method":"piecewise-linear","nodes":len(prop.values),
                    "interval_k":[prop.temperature_k[0],prop.temperature_k[-1]]}
            elif prop is not None:
                result[name][field] = _constant(entries,block,key,label,prop)
        if kind == "fluid":
            result[name]["molecular_weight_kg_kmol"] = _constant(
                entries,block,"molecular-weight","Molecular Weight kg/kmol",MOLECULAR_WEIGHT)
    return result
