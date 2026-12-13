"""V221 volume-average temperature precision for constant-property storage.

All physical values remain SI. A redundant Celsius read is used only to
resolve interval energy changes at very small time increments.
"""
from __future__ import annotations

from decimal import Decimal
from math import isfinite, ulp

from .quantities import _number


def dual_readback(control):
    return getattr(control, "bulk_temperature_readback", "kelvin") == "kelvin-celsius"


def paired_temperature(kelvin, celsius):
    """Cross-check both native 8-significant-digit intervals before converting to SI."""
    from .conservation import _rounding
    if any(type(v) not in (float,int) or not isfinite(v) for v in (kelvin,celsius)) or kelvin <= 0:
        raise ValueError("Invalid native temperature pair")
    converted = Decimal(str(celsius)) + Decimal("273.15")
    rounded_c = Decimal(str(_rounding(celsius)))
    rounded_k = Decimal(str(_rounding(kelvin)))
    # Both reports represent the same state. Do not combine them statistically.
    if converted <= 0 or abs(converted-Decimal(str(kelvin))) > rounded_k + rounded_c:
        raise ValueError("Inconsistent Celsius and Kelvin volume-mean reporting intervals")
    quantity = float(converted)
    bound = float(rounded_c) + 2 * ulp(quantity)
    if not isfinite(quantity) or not isfinite(bound) or bound > _rounding(kelvin):
        raise ValueError("Redundant Celsius report does not improve Kelvin resolution")
    return quantity, bound


def storage_reading(sample, domain, control):
    from .conservation import _rounding
    value = _number(sample,domain + "_t_bulk")
    extra = "bulk_c_" + domain
    if dual_readback(control):
        return paired_temperature(value,_number(sample,extra))
    if extra in sample:
        raise ValueError("Unrequested Celsius bulk-temperature reading")
    return value,_rounding(value)
