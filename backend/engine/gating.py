"""Gating: turn a calibrated confidence + context into trade / NO_TRADE.

Below the calibrated-confidence threshold => NO_TRADE, regardless of how clean the
setup looks (calibration-check Step 3). Also reject low R:R, news-regime, and
HTF-misaligned setups. Returns the list of rejection reason keys (empty = passed).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class GateConfig:
    min_confidence: int = 60          # on the CALIBRATED probability (0-100)
    min_rr_tp1: float = 1.25
    block_high_vol_news: bool = True  # keep enabled: news-proxy via regime_code==2
    require_htf_align: bool = True
    block_market_safety_caution: bool = True
    max_entry_from_anchor_atr: float = 1.25
    min_stop_atr: float = 0.45
    max_long_rsi: float = 62.0
    min_short_rsi: float = 38.0


def gate(
    *,
    confidence: int,
    rr_tp1: float,
    regime_code: int,
    trend_dir: float,
    side: int,
    cfg: GateConfig,
    market_safety: str = "safe",
) -> list[str]:
    reasons: list[str] = []
    if confidence < cfg.min_confidence:
        reasons.append("low_confidence")
    if rr_tp1 < cfg.min_rr_tp1:
        reasons.append("rr_too_low")
    if cfg.block_high_vol_news and regime_code == 2:
        reasons.append("high_vol_news")
    # With a real higher-timeframe trend (Phase 2 ``htf_trend_dir`` passed as
    # ``trend_dir``), reject ANY setup that fights it — not only in the trending
    # regime. A flat HTF (trend_dir == 0) imposes no constraint.
    if cfg.require_htf_align and trend_dir != 0 and side != trend_dir:
        reasons.append("htf_misaligned")
    if cfg.block_market_safety_caution and market_safety != "safe":
        reasons.append("market_not_safe")
    return reasons
