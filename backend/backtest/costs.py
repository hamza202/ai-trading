"""Realistic, broker-specific cost model.

Cost is charged on EVERY fill (entry and exit), so a round trip pays the full
spread plus slippage and commission on both sides:

    half_spread_price = (spread_points_eff * point) / 2 * news_mult
    slippage_price    = slippage_points * point + slippage_atr_frac * atr
    per_fill_cash     = (half_spread_price + slippage_price) * lots * contract_size
                        + commission_per_lot * lots

``spread_points_eff`` is the bar's real recorded spread when ``use_recorded_spread``
is set, otherwise the configured fixed spread. This anchors the proof: a random
strategy's net PnL must equal minus the sum of these costs.
"""

from __future__ import annotations

from backend.utils.config import CostsCfg, SymbolSpec


class CostModel:
    def __init__(self, costs: CostsCfg, symbol: SymbolSpec):
        self.c = costs
        self.point = symbol.point
        self.contract_size = symbol.contract_size

    def spread_points_eff(self, bar_spread_points: float, *, news: bool = False) -> float:
        pts = bar_spread_points if self.c.use_recorded_spread else self.c.fixed_spread_points
        return pts * (self.c.news_spread_mult if news else 1.0)

    def per_fill_cash(
        self,
        lots: float,
        bar_spread_points: float,
        *,
        atr: float = 0.0,
        news: bool = False,
    ) -> float:
        half_spread_price = (self.spread_points_eff(bar_spread_points, news=news) * self.point) / 2.0
        slippage_price = self.c.slippage_points * self.point + self.c.slippage_atr_frac * atr
        cash = (half_spread_price + slippage_price) * lots * self.contract_size
        cash += self.c.commission_per_lot * lots
        return cash


class ZeroCostModel(CostModel):
    """All costs disabled — used by the proof's negative control."""

    def per_fill_cash(self, *args, **kwargs) -> float:  # noqa: D401
        return 0.0
