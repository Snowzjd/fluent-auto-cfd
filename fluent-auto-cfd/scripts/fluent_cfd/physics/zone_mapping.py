"""Bind the CHT configuration to a native Fluent zone inventory."""

from __future__ import annotations

import re
from typing import Annotated

from pydantic import AfterValidator, BaseModel, BeforeValidator, ConfigDict, model_validator


_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.:-]*")
_NUMBER = re.compile(r"[0-9]+(?:\.[0-9]*)?(?:[eEsSfFdDlL]-?[0-9]+)?")
_SIDES = ("hot", "cold")
_SIDE_ROLES = {
    "cell": ("cell", "fluid"),
    "inlet": ("face", "velocity-inlet"),
    "outlet": ("face", "pressure-outlet"),
    "wall": ("face", "wall"),
    "shadow": ("face", "wall"),
}


def _name(value: str) -> str:
    # A numeric token can be interpreted as a zone ID in Fluent TUI.
    if not _NAME.fullmatch(value) or _NUMBER.fullmatch(value):
        raise ValueError(f"unsafe Fluent zone name {value!r}")
    return value


def _pattern(value: str) -> str:
    if value.count("*") != 1:
        raise ValueError("a zone pattern must contain one wildcard '*'")
    _name(value.replace("*", "x"))
    if value == "*":
        raise ValueError("a zone pattern must contain a literal segment")
    return value


def _freeze_list(value):
    return tuple(value) if isinstance(value, list) else value


_ZoneName = Annotated[str, AfterValidator(_name)]
_ZonePattern = Annotated[str, AfterValidator(_pattern)]


class _ZoneModel(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")


class ZoneRule(_ZoneModel):
    """Look for a unique exact alias before using the optional wildcard."""

    aliases: Annotated[tuple[_ZoneName, ...], BeforeValidator(_freeze_list)] = ()
    pattern: _ZonePattern | None = None

    @model_validator(mode="after")
    def _check_rule(self) -> ZoneRule:
        if not self.aliases and self.pattern is None:
            raise ValueError("a zone rule requires aliases or a pattern")
        if len({alias.casefold() for alias in self.aliases}) != len(self.aliases):
            raise ValueError("duplicate aliases in zone rule")
        return self


_Binding = _ZoneName | ZoneRule
_BindingList = Annotated[tuple[_Binding, ...], BeforeValidator(_freeze_list)]


class SideZones(_ZoneModel):
    cell: _Binding
    inlet: _Binding
    outlet: _Binding
    wall: _Binding
    shadow: _Binding


class ZoneMap(_ZoneModel):
    """Explicit names and optional controlled rules for two-fluid CHT."""

    hot: SideZones
    cold: SideZones
    solid: _Binding
    insulated: _BindingList
    periodic: _BindingList


def _validate_inventory(observed: dict) -> None:
    ids, names = set(), set()
    for name, zone in observed.items():
        if not isinstance(name, str):
            raise ValueError(f"invalid Fluent zone name {name!r}")
        _name(name)
        if not isinstance(zone, dict) or zone.get("kind") not in ("cell", "face"):
            raise ValueError(f"invalid mesh zone record for {name!r}")
        zone_id = zone.get("id")
        if type(zone_id) is not int or zone_id <= 0 or not isinstance(zone.get("type"), str):
            raise ValueError(f"invalid mesh zone record for {name!r}")
        if name.casefold() in names or zone_id in ids:
            raise ValueError(f"duplicate mesh zone name or id for {name!r}")
        names.add(name.casefold())
        ids.add(zone_id)


def _lookup(binding: _Binding, observed: dict, field: str) -> str:
    if isinstance(binding, str):
        if binding not in observed:
            raise ValueError(f"{field}: explicit zone {binding!r} is missing")
        return binding

    matches = [alias for alias in binding.aliases if alias in observed]
    if not matches and binding.pattern is not None:
        prefix, suffix = binding.pattern.split("*")
        matcher = re.compile(re.escape(prefix) + ".*" + re.escape(suffix))
        matches = [name for name in observed if matcher.fullmatch(name)]
    if len(matches) != 1:
        raise ValueError(f"{field}: zone rule matched {len(matches)} zones: {sorted(matches)}")
    return matches[0]


def _validate_ownership(resolved: dict, owners: dict, observed: dict) -> None:
    solid = resolved["solid"]
    domains = {solid, *(resolved[side]["cell"] for side in _SIDES)}
    for side in _SIDES:
        zones = resolved[side]
        fluid = zones["cell"]
        expected = {"inlet": [fluid], "outlet": [fluid], "wall": [fluid, solid], "shadow": [solid, fluid]}
        for role, expected_owners in expected.items():
            name = zones[role]
            if owners.get(name) != expected_owners:
                raise ValueError(f"{side}.{role}: zone {name!r} must have owners {expected_owners}")
    for role in ("insulated", "periodic"):
        for name in resolved[role]:
            adjacent = owners.get(name)
            if not isinstance(adjacent, list) or not adjacent or any(
                not isinstance(cell, str) or cell not in domains for cell in adjacent
            ):
                raise ValueError(f"{role}: zone {name!r} requires valid cell ownership")
            if role == "insulated" and len(adjacent) != 1:
                raise ValueError(f"insulated: zone {name!r} must have one owner")
            if role == "periodic" and (len(adjacent) != 2 or adjacent[0] == solid or adjacent[0] != adjacent[1]):
                raise ValueError(f"periodic: zone {name!r} must have two copies of the same fluid owner in one cell domain")
    unknown = sorted(owners.keys() - observed.keys())
    if unknown:
        raise ValueError(f"ownership records for zones absent from the mesh inventory: {unknown}")


def resolve_zones(requested: dict, observed: dict, *, owners: dict | None = None) -> dict:
    """Return the configured zones with rules resolved to native zone names.

    ``observed`` is the ``zones`` inventory from ``parse_mesh``. Optional
    ``owners`` maps each face to ``[owner]`` or ``[owner, opposite]``. Without
    ownership evidence, the resolver checks the Fluent wall-shadow convention
    and cannot check cell adjacency.
    """
    rules = ZoneMap.model_validate(requested)
    _validate_inventory(observed)
    assigned = {}

    def bind(binding: _Binding, field: str, expected: tuple[str, str]) -> str:
        name = _lookup(binding, observed, field)
        zone = observed[name]
        actual = (zone["kind"], zone["type"])
        if actual != expected:
            raise ValueError(f"{field}: zone {name!r} must be {expected}, got {actual}")
        if name in assigned:
            raise ValueError(f"{field}: zone {name!r} is already bound to {assigned[name]}")
        assigned[name] = field
        return name

    resolved = {
        side: {
            role: bind(getattr(getattr(rules, side), role), f"{side}.{role}", signature)
            for role, signature in _SIDE_ROLES.items()
        }
        for side in _SIDES
    }
    resolved["solid"] = bind(rules.solid, "solid", ("cell", "solid"))
    for role, zone_type in (("insulated", "wall"), ("periodic", "periodic")):
        resolved[role] = [
            bind(binding, f"{role}[{index}]", ("face", zone_type))
            for index, binding in enumerate(getattr(rules, role))
        ]

    unbound = sorted(name for name, zone in observed.items() if name not in assigned
                     and (zone["kind"], zone["type"]) != ("face", "interior"))
    if unbound:
        raise ValueError(f"unbound cell or boundary zones: {unbound}")

    for side in _SIDES:
        wall, shadow = resolved[side]["wall"], resolved[side]["shadow"]
        conventional_shadow = f"{wall}-shadow"
        if wall.endswith("-shadow") or (
            (owners is None or conventional_shadow in observed) and shadow != conventional_shadow
        ):
            raise ValueError(f"{side}.shadow: zone {shadow!r} does not pair with wall {wall!r}")
    if any(name.endswith("-shadow") for name in resolved["insulated"]):
        raise ValueError("insulated: a wall shadow cannot be an insulated wall")
    if owners is not None:
        _validate_ownership(resolved, owners, observed)
    return resolved
