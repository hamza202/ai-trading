"""Guard: the MT5 bridge must never reference any order/position/trade API.

This is a safety invariant for a live, trade-enabled account. If someone adds a
trading call to the bridge, this test fails loudly.
"""

from pathlib import Path

BRIDGE = Path(__file__).resolve().parents[2] / "bridge" / "mt5_bridge.py"

# Exact MetaTrader5 mutating/trade API names. Matching exact tokens avoids
# tripping on prose like "order/position" in the module docstring.
FORBIDDEN = [
    "order_send",
    "order_check",
    "order_calc_margin",
    "order_calc_profit",
    "positions_get",
    "positions_total",
    "history_orders_get",
    "history_orders_total",
    "history_deals_get",
    "history_deals_total",
]


def test_bridge_has_no_trading_calls():
    src = BRIDGE.read_text(encoding="utf-8")
    offenders = [name for name in FORBIDDEN if name in src]
    assert not offenders, f"bridge references forbidden trade API: {offenders}"
