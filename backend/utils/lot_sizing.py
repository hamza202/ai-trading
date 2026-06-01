"""Risk-based position sizing.

lots = (risk_fraction * equity) / (stop_distance_price * contract_size)

rounded DOWN to the broker volume step and floored at the minimum lot. The cash
risked if the stop is hit (before costs) is ``stop_distance * contract_size * lots``.
"""

from __future__ import annotations

import math


def risk_based_lots(
    equity: float,
    stop_distance_price: float,
    *,
    risk_fraction: float,
    contract_size: float,
    volume_min: float = 0.01,
    volume_step: float = 0.01,
) -> float:
    if stop_distance_price <= 0 or equity <= 0 or risk_fraction <= 0:
        return 0.0
    raw = (risk_fraction * equity) / (stop_distance_price * contract_size)
    stepped = math.floor(raw / volume_step) * volume_step
    return round(max(stepped, volume_min), 8)
