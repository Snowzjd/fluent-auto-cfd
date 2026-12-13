"""Offline parameter tables and experimental designs for configured CHT cases."""

from .doe import design, regular_grid
from .parameters import MAX_CASES, Parameter, expand_cases, parse_parameter_table

__all__ = ["MAX_CASES", "Parameter", "design", "expand_cases", "parse_parameter_table", "regular_grid"]

