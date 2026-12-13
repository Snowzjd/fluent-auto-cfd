import json

import pytest
from pydantic import ValidationError

from fluent_cfd.physics.case import load_case
from fluent_cfd.physics.zone_mapping import ZoneMap, resolve_zones


@pytest.fixture
def mapping():
    request = load_case()["zones"]
    request["insulated"] = [request.pop("exterior"), request.pop("ends")]
    request["periodic"] = []
    return request


@pytest.fixture
def inventory(mapping):
    rows = [(mapping["solid"], "cell", "solid", "aluminum", 10)]
    for side in ("hot", "cold"):
        names = mapping[side]
        rows.extend([
            (names["cell"], "cell", "fluid", "air", 10),
            (names["inlet"], "face", "velocity-inlet", None, 4),
            (names["outlet"], "face", "pressure-outlet", None, 4),
            (names["wall"], "face", "wall", "air", 4),
            (names["shadow"], "face", "wall", "aluminum", None),
            (f"interior-{names['cell']}", "face", "interior", None, 12),
        ])
    rows.extend((name, "face", "wall", None, 2) for name in mapping["insulated"])
    records = {}
    for zone_id, (name, kind, zone_type, material, count) in enumerate(rows, start=1):
        zone = {"id": zone_id, "type": zone_type, "kind": kind, "material": material}
        if count is not None:
            zone["count"] = count
        records[name] = zone
    return records


@pytest.fixture
def owners(mapping):
    solid = mapping["solid"]
    result = {mapping["insulated"][0]: [mapping["cold"]["cell"]], mapping["insulated"][1]: [solid]}
    for fluid in (mapping["hot"], mapping["cold"]):
        cell = fluid["cell"]
        result[fluid["inlet"]] = result[fluid["outlet"]] = [cell]
        result[fluid["wall"]] = [cell, solid]
        result[fluid["shadow"]] = [solid, cell]
    return result


def _add_zone(inventory, name, zone_type, *, kind="face"):
    inventory[name] = {"id": 1 + max(row["id"] for row in inventory.values()), "type": zone_type,
                       "kind": kind, "material": None}


def test_explicit_names_use_the_native_inventory(mapping, inventory, owners):
    assert resolve_zones(mapping, inventory) == mapping
    assert resolve_zones(mapping, inventory, owners=owners) == mapping


def test_unique_exact_alias_takes_precedence_over_broad_pattern(mapping, inventory):
    expected = mapping["hot"]["inlet"]
    mapping["hot"]["inlet"] = {"aliases": ["legacy-inlet", expected], "pattern": "*_fluid_inlet"}
    assert resolve_zones(mapping, inventory)["hot"]["inlet"] == expected


def test_pattern_fallback_binds_verbatim_nonstandard_name(mapping, inventory, owners):
    original = mapping["hot"]["inlet"]
    native_name = "tpms.hot:connection_03"
    inventory[native_name] = inventory.pop(original)
    owners[native_name] = owners.pop(original)
    mapping["hot"]["inlet"] = {"aliases": ["legacy-inlet"], "pattern": "tpms.hot:connection_*"}
    assert resolve_zones(mapping, inventory, owners=owners)["hot"]["inlet"] == native_name


@pytest.mark.parametrize(("rule", "error"), [
    ({"aliases": ["inner_fluid_inlet", "annulus_fluid_inlet"]}, "matched 2 zones"),
    ({"pattern": "*_fluid_inlet"}, "matched 2 zones"),
    ({"pattern": "unseen-*"}, "matched 0 zones"),
    ("unseen-inlet", "explicit zone 'unseen-inlet' is missing"),
    ({"aliases": ["inner_fluid_outlet"], "pattern": "inner_fluid_in*"}, "must be"),
])
def test_choices_fail_closed(mapping, inventory, rule, error):
    mapping["hot"]["inlet"] = rule
    with pytest.raises(ValueError, match=error):
        resolve_zones(mapping, inventory)


@pytest.mark.parametrize("binding", [
    None, "", 42, "17", "1e3", "hot zone", "hot/zone", "hot*", "hot?", 'foo"', "hot\n", "hot;quit", "(hot)",
    {}, {"aliases": []}, {"aliases": "hot"}, {"aliases": [None]}, {"aliases": ["hot", "hot"]},
    {"pattern": "*"}, {"pattern": "hot"}, {"pattern": "hot**"}, {"pattern": "hot[1]*"},
    {"pattern": "hot*", "regex": True},
])
def test_zone_model_rejects_unsafe_or_unconstrained_bindings(mapping, binding):
    mapping["hot"]["inlet"] = binding
    with pytest.raises(ValidationError):
        ZoneMap.model_validate(mapping)


def test_zone_model_is_frozen_and_round_trips_as_json_lists(mapping):
    mapping["hot"]["inlet"] = {"aliases": ["legacy-inlet"], "pattern": "inner_fluid_in*"}
    mapping["cold"]["outlet"] = {"aliases": ["annulus_fluid_outlet"]}
    model = ZoneMap.model_validate(mapping)
    assert model.insulated == tuple(mapping["insulated"])
    assert model.hot.inlet.aliases == ("legacy-inlet",)
    dumped = model.model_dump(mode="json")
    assert dumped["insulated"] == mapping["insulated"]
    assert ZoneMap.model_validate(json.loads(json.dumps(dumped))) == model
    assert ZoneMap.model_validate_json(json.dumps(dumped)) == model
    with pytest.raises(ValidationError, match="frozen"):
        model.solid = "other"
    with pytest.raises(ValidationError, match="frozen"):
        model.hot.inlet.aliases = ("other",)
    mapping["hot"]["temperature"] = 300
    with pytest.raises(ValidationError, match="extra"):
        ZoneMap.model_validate(mapping)


def test_duplicate_roles_and_duplicate_inventory_are_rejected(mapping, inventory):
    mapping["insulated"].append(mapping["hot"]["wall"])
    with pytest.raises(ValueError, match="already bound to hot.wall"):
        resolve_zones(mapping, inventory)
    mapping["insulated"].pop()
    inventory["duplicate-id"] = inventory[mapping["hot"]["inlet"]].copy()
    with pytest.raises(ValueError, match="duplicate mesh zone name or id"):
        resolve_zones(mapping, inventory)


@pytest.mark.parametrize(("name", "zone_type", "kind", "error"), [
    ("unbound-wall", "wall", "face", "unbound .*unbound-wall"),
    ("unbound-fluid", "fluid", "cell", "unbound .*unbound-fluid"),
    ("unsafe/wall", "wall", "face", "unsafe Fluent zone name"),
])
def test_native_inventory_requires_safe_and_complete_zone_roles(mapping, inventory, name, zone_type, kind, error):
    _add_zone(inventory, name, zone_type, kind=kind)
    with pytest.raises(ValueError, match=error):
        resolve_zones(mapping, inventory)


def test_wrong_shadow_binding_is_rejected_with_or_without_owners(mapping, inventory, owners):
    hot, cold = mapping["hot"], mapping["cold"]
    hot["shadow"], cold["shadow"] = cold["shadow"], hot["shadow"]
    for evidence in (None, owners):
        with pytest.raises(ValueError, match=r"hot\.shadow: .* does not pair"):
            resolve_zones(mapping, inventory, owners=evidence)


def test_cross_domain_port_and_bad_shadow_owners_are_rejected(mapping, inventory, owners):
    hot, cold = mapping["hot"], mapping["cold"]
    hot["inlet"], cold["inlet"] = cold["inlet"], hot["inlet"]
    with pytest.raises(ValueError, match=r"hot\.inlet: .* must have owners"):
        resolve_zones(mapping, inventory, owners=owners)
    hot["inlet"], cold["inlet"] = cold["inlet"], hot["inlet"]
    owners[hot["shadow"]] = [mapping["solid"], cold["cell"]]
    with pytest.raises(ValueError, match=r"hot\.shadow: .* must have owners"):
        resolve_zones(mapping, inventory, owners=owners)


def test_reciprocal_owners_prove_a_nonstandard_shadow_name(mapping, inventory, owners):
    original = mapping["hot"]["shadow"]
    name = "tpms.contact-solid.7"
    inventory[name] = inventory.pop(original)
    owners[name] = owners.pop(original)
    mapping["hot"]["shadow"] = name
    assert resolve_zones(mapping, inventory, owners=owners) == mapping
    with pytest.raises(ValueError, match=r"hot\.shadow: .* does not pair"):
        resolve_zones(mapping, inventory)


def test_insulated_wall_cannot_have_an_opposite_cell(mapping, inventory, owners):
    owners[mapping["insulated"][0]] = [mapping["cold"]["cell"], mapping["solid"]]
    with pytest.raises(ValueError, match=r"insulated: .* must have one owner"):
        resolve_zones(mapping, inventory, owners=owners)


def test_periodic_primary_can_be_the_only_native_periodic_zone(mapping, inventory, owners):
    name = "cold_span_minus"
    _add_zone(inventory, name, "periodic")
    mapping["periodic"] = [name]
    owners[name] = [mapping["cold"]["cell"]] * 2
    assert resolve_zones(mapping, inventory) == mapping
    assert resolve_zones(mapping, inventory, owners=owners) == mapping


@pytest.mark.parametrize("roles", [("cold",), ("hot", "cold"), ("solid", "solid"), ("cold", "cold", "cold")])
def test_periodic_ownership_requires_two_identical_fluid_domains(mapping, inventory, owners, roles):
    name = "cold_span_minus"
    _add_zone(inventory, name, "periodic")
    mapping["periodic"] = [name]
    cells = {**{side: mapping[side]["cell"] for side in ("hot", "cold")}, "solid": mapping["solid"]}
    owners[name] = [cells[role] for role in roles]
    with pytest.raises(ValueError, match=r"periodic: .* must have two copies of the same fluid owner"):
        resolve_zones(mapping, inventory, owners=owners)
