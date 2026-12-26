"""Bounded, data-only YAML/JSON. The two shipped layers never reference other files."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import re
import sys

import yaml
from yaml.events import AliasEvent, CollectionEndEvent, CollectionStartEvent

from .models import CaseConfig, VERSION

_TEMPLATES = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[3])) / "templates"
_MAX_BYTES = 1024 * 1024
_MAX_DEPTH = 24


def _unique(pairs):
    values = {}
    for key, value in pairs:
        if type(key) is not str or key in {"<<", "extends", "include", "inherit"}:
            raise ValueError(f"Invalid or reserved configuration key: {key!r}")
        if key in values:
            raise ValueError(f"Duplicate configuration key: {key}")
        values[key] = value
    return values


class _DataLoader(yaml.SafeLoader):
    # Restrict implicit scalar types to JSON-like booleans, numbers and null.
    yaml_implicit_resolvers = {}


for tag, pattern in (
    ("bool", r"^(?:true|false)$"),
    ("null", r"^null$"),
    ("int", r"^-?(?:0|[1-9][0-9]*)$"),
    ("float", r"^-?(?:0|[1-9][0-9]*)(?:\.[0-9]+(?:[eE][-+]?[0-9]+)?|[eE][-+]?[0-9]+)$"),
):
    _DataLoader.add_implicit_resolver("tag:yaml.org,2002:" + tag, re.compile(pattern), None)
_DataLoader.add_constructor("tag:yaml.org,2002:map",
                            lambda loader, node: _unique(loader.construct_pairs(node, deep=True)))


def _bounded(value, depth=0):
    if depth > _MAX_DEPTH:
        raise ValueError("Configuration nesting is too deep")
    if isinstance(value, dict):
        for child in value.values():
            _bounded(child, depth + 1)
    elif isinstance(value, list):
        for child in value:
            _bounded(child, depth + 1)
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Non-finite configuration number")


def parse_document(raw: bytes, suffix: str) -> dict:
    if len(raw) > _MAX_BYTES or not raw:
        raise ValueError("A configuration must be nonempty and at most 1 MiB")
    text = raw.decode("utf-8-sig")
    try:
        if suffix.lower() == ".json":
            data = json.loads(text, object_pairs_hook=_unique)
        elif suffix.lower() in {".yaml", ".yml"}:
            depth = 0
            for event in yaml.parse(text, Loader=_DataLoader):
                if isinstance(event, AliasEvent) or getattr(event, "tag", None) or getattr(event, "anchor", None):
                    raise ValueError("YAML aliases, anchors and explicit tags are not supported")
                if isinstance(event, CollectionStartEvent):
                    depth += 1
                    if depth > _MAX_DEPTH:
                        raise ValueError("Configuration nesting is too deep")
                elif isinstance(event, CollectionEndEvent):
                    depth -= 1
            data = yaml.load(text, Loader=_DataLoader)
        else:
            raise ValueError("Use a .yaml, .yml or .json configuration")
    except (yaml.YAMLError, RecursionError) as exc:
        raise ValueError(f"Invalid configuration document: {exc}") from exc
    if type(data) is not dict or not data:
        raise ValueError("Configuration root must be a nonempty mapping")
    _bounded(data)
    return data


def _merge(base: dict, override: dict) -> dict:
    result = deepcopy(base)
    for key, value in override.items():
        if isinstance(result.get(key), dict) and isinstance(value, dict):
            result[key] = _merge(result[key], value)
        else:
            # Arrays are replaced in full. Neither concatenation nor list splicing is implicit.
            result[key] = deepcopy(value)
    return result


def expand(data: dict) -> CaseConfig:
    if data.get("schema_version") != VERSION:
        raise ValueError(f"Explicit schema_version {VERSION!r} required; use config migrate for v1")
    if "template" not in data:
        return CaseConfig.model_validate(data)
    profiles = {"water-aluminum": "water-aluminum.yaml", "scn2-ss316": "scn2-ss316.json"}
    if not isinstance(data["template"], str) or data["template"] not in profiles:
        raise ValueError("Unknown domain template; expected water-aluminum or scn2-ss316")
    values = {}
    for name in ("base.yaml", profiles[data["template"]]):
        path = _TEMPLATES / name
        if name == "scn2-ss316.json" and not path.is_file():
            raise ValueError(
                "The optional SCN2 profile is missing. Build it with tools/prepare_nitrogen.py "
                "--refprop-root <licensed REFPROP 9.1 directory> in this distribution."
            )
        layer = parse_document(path.read_bytes(), Path(name).suffix)
        if "template" in layer or "schema_version" in layer:
            raise ValueError("Shipped templates cannot inherit or set schema_version")
        values = _merge(values, layer)
    requested = {k: v for k, v in data.items() if k != "template"}
    # A material replacement must carry all its properties and attribution.
    # Do not retain the baseline density/source when a different material is chosen.
    if "materials" in requested and isinstance(requested["materials"], dict):
        for role in requested["materials"]:
            values["materials"].pop(role, None)
    return CaseConfig.model_validate(_merge(values, requested))


def load_source(path: Path) -> tuple[CaseConfig, bytes, str]:
    """Read once so the archival copy, raw hash and parsed inputs have a common source."""
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a regular local configuration file: {path}")
    with path.open("rb") as stream:
        raw = stream.read(_MAX_BYTES + 1)
    case = expand(parse_document(raw, path.suffix))
    from .physics_rules import validate_physics
    validate_physics(case)
    return case, raw, hashlib.sha256(raw).hexdigest()


def load_config(path: Path) -> CaseConfig:
    return load_source(path)[0]
