"""Offline CLI functions. No installation discovery or Solver launch."""
from __future__ import annotations

from ..results import document
from .loader import load_config, load_source
from .migrations import differences, upgrade_v1
from .models import CaseConfig
from .physics_rules import validate_v221


def register(actions):
    group = actions.add_parser("config", help="validate or migrate data-only YAML/JSON without Fluent")
    sub = group.add_subparsers(dest="action", required=True)
    from pathlib import Path
    check = sub.add_parser("validate", help="check units, model dependencies and adapter compatibility")
    check.add_argument("case", type=Path)
    check.add_argument("--require-v221", action="store_true")
    for name in ("migrate", "schema", "resolve"):
        cmd = sub.add_parser(name)
        if name != "schema":
            cmd.add_argument("case", type=Path)
        cmd.add_argument("--output", type=Path, required=True, help="new JSON file, never overwritten")
    diff = sub.add_parser("diff")
    diff.add_argument("first", type=Path)
    diff.add_argument("second", type=Path)


def invoke(args):
    if args.action == "diff":
        left, right = load_config(args.first), load_config(args.second)
        return {"first_sha256": left.sha256, "second_sha256": right.sha256,
                "changes": differences(left, right)}
    if args.action == "validate":
        case, _, raw_hash = load_source(args.case)
        reason = None
        try:
            validate_v221(case)
        except ValueError as exc:
            if args.require_v221:
                raise
            reason = str(exc)
        return {"status": "valid", "name": case.name, "mode": case.control.mode,
                "source_sha256": raw_hash, "case_sha256": case.sha256, "eligible_v221": not reason,
                "adapter_limitation": reason, "license": "not_checked_offline"}
    if args.action == "schema":
        document(args.output, CaseConfig.model_json_schema())
        return {"schema": str(args.output), "kind": "resolved configuration"}
    case = upgrade_v1(args.case) if args.action == "migrate" else load_config(args.case)
    document(args.output, case.model_dump(mode="json"))
    if load_config(args.output) != case:
        raise ValueError("Configuration round-trip failed")
    return {"output": str(args.output), "case_sha256": case.sha256}
