"""Validated SI material properties for reusable CFD configurations."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Iterator
from math import fsum, isfinite
from typing import Annotated, Literal, Self

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, TypeAdapter, model_validator

from .case import load_case


def _freeze_list(value: object) -> object:
    return tuple(value) if isinstance(value, list) else value


_Positive = Annotated[float, Field(strict=True, gt=0, allow_inf_nan=False)]
_Temperature = TypeAdapter(_Positive)
_TemperatureRange = Annotated[tuple[_Positive, _Positive], BeforeValidator(_freeze_list)]
_Samples = Annotated[tuple[_Positive, ...], Field(min_length=2), BeforeValidator(_freeze_list)]
_FluentName = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]*$")]
_PROPERTY_NAMES = (
    "density_kg_m3",
    "specific_heat_j_kg_k",
    "thermal_conductivity_w_m_k",
    "dynamic_viscosity_pa_s",
)


class TemperatureTable(BaseModel):
    """Paired Kelvin and SI property samples with piecewise linear interpolation."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    temperature_k: _Samples
    values: _Samples

    @model_validator(mode="after")
    def _validate_samples(self) -> Self:
        if len(self.temperature_k) != len(self.values):
            raise ValueError("temperature_k and values must have the same length")
        if any(left >= right for left, right in zip(self.temperature_k, self.temperature_k[1:])):
            raise ValueError("temperature_k must be strictly increasing")
        return self

    def _check_bounds(self, temperature_k: float) -> None:
        low_k, high_k = self.temperature_k[0], self.temperature_k[-1]
        if not low_k <= temperature_k <= high_k:
            raise ValueError(f"Temperature {temperature_k:g} K is outside table range [{low_k:g}, {high_k:g}] K")

    def _interpolate(self, temperature_k: float) -> float:
        self._check_bounds(temperature_k)
        right = bisect_left(self.temperature_k, temperature_k)
        if self.temperature_k[right] == temperature_k:
            return self.values[right]

        left = right - 1
        left_distance = temperature_k - self.temperature_k[left]
        right_distance = self.temperature_k[right] - temperature_k
        span = self.temperature_k[right] - self.temperature_k[left]
        left_value, right_value = self.values[left], self.values[right]
        if left_distance <= right_distance:
            return left_value + (right_value - left_value) * (left_distance / span)
        return right_value + (left_value - right_value) * (right_distance / span)


_Property = _Positive | TemperatureTable


class Material(BaseModel):
    """Fluid or solid thermophysical data in SI units."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    kind: Literal["fluid", "solid"]
    fluent_name: _FluentName
    density_kg_m3: _Property
    specific_heat_j_kg_k: _Property
    thermal_conductivity_w_m_k: _Property
    dynamic_viscosity_pa_s: _Property | None = None
    source: str | None = None
    valid_temperature_k: _TemperatureRange | None = None

    @model_validator(mode="after")
    def _validate_material(self) -> Self:
        if self.kind == "fluid" and self.dynamic_viscosity_pa_s is None:
            raise ValueError("dynamic_viscosity_pa_s is required for fluids")
        if self.kind == "solid" and self.dynamic_viscosity_pa_s is not None:
            raise ValueError("dynamic_viscosity_pa_s must be omitted or null for solids")

        tables = [prop.temperature_k for _, prop in self._properties() if isinstance(prop, TemperatureTable)]
        bounds = self.valid_temperature_k
        if bounds is not None and bounds[0] >= bounds[1]:
            raise ValueError("valid_temperature_k must be ordered from lower to upper temperature")
        if tables:
            low_k = max(samples[0] for samples in tables)
            high_k = min(samples[-1] for samples in tables)
            if low_k > high_k:
                raise ValueError("Material property tables must have a common temperature interval")
            if bounds is not None and not low_k <= bounds[0] < bounds[1] <= high_k:
                raise ValueError("valid_temperature_k must be covered by all material property tables")
        return self

    def _properties(self) -> Iterator[tuple[str, _Property]]:
        for name in _PROPERTY_NAMES:
            prop = getattr(self, name)
            if prop is not None:
                yield name, prop

    def _check_temperature(self, temperature_k: float) -> float:
        temperature = _Temperature.validate_python(temperature_k)
        if self.valid_temperature_k is not None:
            low_k, high_k = self.valid_temperature_k
            if not low_k <= temperature <= high_k:
                raise ValueError(f"Temperature {temperature:g} K is outside material range [{low_k:g}, {high_k:g}] K")
        return temperature

    def at(self, temperature_k: float) -> dict[str, float]:
        """Evaluate each applicable property at the given Kelvin temperature."""
        temperature = self._check_temperature(temperature_k)
        return {
            name: prop._interpolate(temperature) if isinstance(prop, TemperatureTable) else prop
            for name, prop in self._properties()
        }

    def constants(self) -> dict[str, float]:
        """Return constant properties, raising if any property is tabulated."""
        result = {}
        for name, prop in self._properties():
            if isinstance(prop, TemperatureTable):
                raise ValueError(f"{name} is temperature-dependent")
            result[name] = prop
        return result

    def enthalpy_delta(self, t1_k: float, t2_k: float) -> float:
        """Integrate cp from t1_k to t2_k to obtain a signed difference in J/kg."""
        first = self._check_temperature(t1_k)
        second = self._check_temperature(t2_k)
        cp = self.specific_heat_j_kg_k
        if isinstance(cp, TemperatureTable):
            low_k, high_k = sorted((first, second))
            start = cp._interpolate(low_k)
            stop = cp._interpolate(high_k)
            lower = bisect_right(cp.temperature_k, low_k)
            upper = bisect_left(cp.temperature_k, high_k)
            points = (low_k, *cp.temperature_k[lower:upper], high_k)
            values = (start, *cp.values[lower:upper], stop)
            try:
                area = fsum(
                    (right_k - left_k) * (left_cp + (right_cp - left_cp) / 2)
                    for left_k, right_k, left_cp, right_cp in zip(points, points[1:], values, values[1:])
                )
            except OverflowError as exc:
                raise ValueError("Enthalpy difference is outside the finite numeric range") from exc
            delta = area if second >= first else -area
        else:
            delta = cp * (second - first)
        if not isfinite(delta):
            raise ValueError("Enthalpy difference is outside the finite numeric range")
        return delta


def builtin_materials() -> dict[str, Material]:
    """Load fresh constant-property entries from the double-pipe case baseline."""
    materials = load_case()["materials"]
    source = "DOUBLE-PIPE-CHT baseline (physics/case.py)"
    return {
        "water": Material(kind="fluid", source=source, **materials["water"]),
        "aluminum": Material(kind="solid", source=source, **materials["aluminum"]),
    }
