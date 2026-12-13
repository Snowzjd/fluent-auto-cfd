"""Expand explicit SI parameter rows into checked immutable V221 cases."""

from __future__ import annotations

import math
from typing import Self

from pydantic import BaseModel, ConfigDict, model_validator

from ..config.loader import parse_document
from ..config.models import CaseConfig, SIDES
from ..config.physics_rules import validate_v221


MAX_CASES = 4096
_UNITS = {
    f"{side}.{field}": unit
    for side in SIDES
    for field, unit in (
        ("inlet_velocity_m_s", "m/s"),
        ("inlet_temperature_k", "K"),
        ("outlet_gauge_pressure_pa", "Pa"),
    )
}


class Parameter(BaseModel):
    """A whitelisted case field and its inclusive range in the declared SI unit."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid", allow_inf_nan=False,
                              revalidate_instances="always")

    field: str
    unit: str
    lower: float
    upper: float

    @model_validator(mode="after")
    def supported(self) -> Self:
        if self.field not in _UNITS:
            raise ValueError(f"Unsupported batch parameter {self.field!r}")
        if self.unit != _UNITS[self.field]:
            raise ValueError(f"{self.field} requires the SI unit {_UNITS[self.field]!r}")
        if self.lower >= self.upper or not math.isfinite(self.upper - self.lower):
            raise ValueError("A batch parameter requires a strictly increasing finite interval")
        if self.unit in {"K", "m/s"} and self.lower <= 0:
            raise ValueError(f"{self.field} requires a positive lower bound")
        return self


def _parameters(parameters: list[Parameter | dict] | tuple[Parameter | dict, ...]) -> list[Parameter]:
    if not isinstance(parameters, (list, tuple)) or not 1 <= len(parameters) <= len(_UNITS):
        raise ValueError(f"Expected between 1 and {len(_UNITS)} batch parameters")
    checked = [Parameter.model_validate(parameter) for parameter in parameters]
    if len({parameter.field for parameter in checked}) != len(checked):
        raise ValueError("A batch parameter cannot be declared more than once")
    return checked


def _rows(parameters: list[Parameter], rows: list[dict]) -> list[dict[str, float]]:
    if not isinstance(rows, list) or not 1 <= len(rows) <= MAX_CASES:
        raise ValueError(f"Expected between 1 and {MAX_CASES} parameter rows")
    fields = {parameter.field for parameter in parameters}
    checked, seen = [], set()
    for index, row in enumerate(rows, start=1):
        if not isinstance(row, dict) or row.keys() != fields:
            raise ValueError(f"Row {index} must contain every declared field and no others")
        values = {}
        for parameter in parameters:
            field = parameter.field
            value = row[field]
            if type(value) not in (int, float):
                raise ValueError(f"Row {index}: {field} requires a JSON number")
            try:
                numeric = float(value)
            except OverflowError as exc:
                raise ValueError(f"Row {index}: {field} requires a finite value") from exc
            if not math.isfinite(numeric):
                raise ValueError(f"Row {index}: {field} requires a finite value")
            if not parameter.lower <= numeric <= parameter.upper:
                raise ValueError(f"Row {index}: {field} is outside [{parameter.lower}, {parameter.upper}]")
            values[field] = 0.0 if numeric == 0 else numeric
        identity = tuple(values.values())
        if identity in seen:
            raise ValueError(f"Row {index} duplicates an earlier parameter combination")
        seen.add(identity)
        checked.append(values)
    return checked


def parse_parameter_table(raw: bytes | str) -> tuple[list[Parameter], list[dict[str, float]]]:
    """Read a strict JSON object with exactly the ``parameters`` and ``rows`` keys."""
    if isinstance(raw, str):
        raw = raw.encode("utf-8")
    if not isinstance(raw, bytes):
        raise ValueError("Expected UTF-8 JSON bytes or text")
    table = parse_document(raw, ".json")
    if table.keys() != {"parameters", "rows"} or not isinstance(table["parameters"], list):
        raise ValueError("A parameter table needs exactly the parameters and rows arrays")
    parameters = _parameters(table["parameters"])
    return parameters, _rows(parameters, table["rows"])


def expand_cases(base: CaseConfig, parameters: list[Parameter | dict], rows: list[dict]) -> list[CaseConfig]:
    """Return V221 cases in row order, or reject the table without returning any cases.

    The base name and all fields outside the allowlist are preserved. Backflow
    and initial temperatures are inherited from the base case.
    """
    if not isinstance(base, CaseConfig):
        raise ValueError("Expected an immutable base CaseConfig")
    base = CaseConfig.model_validate(base)
    validate_v221(base)
    checked = _rows(_parameters(parameters), rows)
    cases, identities = [], set()
    for index, row in enumerate(checked, start=1):
        document = base.model_dump(mode="json")
        for field, value in row.items():
            side, key = field.split(".")
            document[side][key] = value
        try:
            case = CaseConfig.model_validate(document)
            validate_v221(case)
        except ValueError as exc:
            raise ValueError(f"Row {index}: invalid V221 case: {exc}") from exc
        identity = case.sha256
        if identity in identities:
            raise ValueError(f"Row {index} duplicates an earlier resolved case")
        identities.add(identity)
        cases.append(case)
    return cases
