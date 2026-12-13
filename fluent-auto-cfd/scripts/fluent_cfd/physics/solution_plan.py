"""Translate checked physical inputs into a bounded sequence of solver advances."""
from __future__ import annotations

from dataclasses import dataclass
from math import isclose

from ..config.models import CaseConfig, SteadyControl
from .zone_mapping import ZoneMap, resolve_zones


def bind_inventory(case: CaseConfig, mesh: dict) -> dict:
    target = case.mesh
    if mesh["cell_count"] != target.cell_count:
        raise ValueError("Solver cell count differs from the configured grid")
    if not target.min_orthogonal_quality <= mesh["min_orthogonal_quality"] <= 1:
        raise ValueError("Orthogonal quality is below the case-specific limit")
    if not 0 < mesh["minimum_volume_m3"] <= mesh["total_volume_m3"]:
        raise ValueError("Invalid native cell volume")
    for axis in "xyz":
        observed = mesh["extents_m"][axis]
        bounds = getattr(target.extents_m, axis)
        if len(observed) != 2 or not all(isclose(x, y, rel_tol=1e-6, abs_tol=1e-10)
                                         for x, y in zip(observed, bounds)):
            raise ValueError(f"Native {axis} extent disagrees with the SI configuration; no automatic scaling")
    resolved = resolve_zones(case.zones.model_dump(mode="json"), mesh["zones"])
    periodic = mesh.get("periodic_readback")
    if resolved["periodic"]:
        if (not periodic or [periodic["listed"]] != resolved["periodic"]
                or len(periodic["translation_m"]) != 3 or not target.periodic_translation_m
                or not all(isclose(x, y, rel_tol=1e-6, abs_tol=1e-12)
                           for x, y in zip(periodic["translation_m"], target.periodic_translation_m))):
            raise ValueError("Translational periodicity was not confirmed by Fluent")
    elif periodic:
        raise ValueError("Unexpected periodic pair")
    return resolved


def checked_names(zones: dict) -> dict:
    explicit = ZoneMap.model_validate(zones).model_dump(mode="json")
    names = [*explicit["hot"].values(), *explicit["cold"].values(), explicit["solid"],
             *explicit["insulated"], *explicit["periodic"]]
    if any(type(name) is not str for name in names) or len(names) != len(set(names)):
        raise ValueError("Journal generation needs distinct, resolved native names")
    return explicit


@dataclass(frozen=True)
class Segment:
    start: int  # excluded
    stop: int   # included
    terminal: bool

    @property
    def source(self):
        return "setup/initial" if not self.start else f"checkpoints/cp-{self.start:08d}"

    @property
    def target(self):
        return "results/final" if self.terminal else f"checkpoints/cp-{self.stop:08d}"

    @property
    def directory(self):
        return "solve" if self.terminal else f"segment-{self.stop:08d}"


def segments(case: CaseConfig) -> list[Segment]:
    c = case.control
    budget = c.total if isinstance(c, SteadyControl) else c.steps
    stride = c.checkpoint_every or budget
    return [Segment(start, min(start + stride, budget), start + stride >= budget)
            for start in range(0, budget, stride)]


def is_second_order(case: CaseConfig, completed: int = 0) -> bool:
    ctl = case.control
    return not isinstance(ctl, SteadyControl) or not ctl.first_order_iterations or completed > ctl.first_order_iterations
