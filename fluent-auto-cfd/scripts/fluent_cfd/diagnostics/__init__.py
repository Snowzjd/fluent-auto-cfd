"""Read-only diagnostics on independently replayed Fluent results."""

from .rules import audit_run
from .spatial import locate_regions

__all__ = ["audit_run", "locate_regions"]
