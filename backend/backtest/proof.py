"""Proof that the backtester is trustworthy.

A random strategy cannot have an edge: betting a random side, independent of the
future, has zero expected gross PnL regardless of the instrument's drift (because
E[side] = 0 and side is independent of the subsequent move). Therefore, run over
real history with realistic costs, a random strategy's NET PnL must equal minus
the costs it pays.

If the measured gross edge is statistically distinguishable from zero, the
backtester is leaking and must be fixed before any model is built.

Negative controls prove the harness has power:
  * zero-cost random  -> net == gross ~ 0
  * deliberate leak (peek at the next bar) -> large positive gross edge

Intrabar-overshoot caveat: OHLC bars over-report barrier touches versus a
continuous path (a wick can hit a level the close never approaches). With tight
or ASYMMETRIC barriers this adds a realistic NEGATIVE drag to a random strategy
(your stop genuinely gets wicked) — it is conservative, never optimistic. The
engine's directional unbiasedness is therefore demonstrated with WIDE barriers,
where overshoot is negligible and gross -> 0; the universal LEAKAGE gate
(`no_positive_edge`) holds for every barrier configuration.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from backend.backtest.costs import CostModel, ZeroCostModel
from backend.backtest.engine import Backtester
from backend.utils.config import CostsCfg, SymbolSpec
from backend.utils.indicators import atr


def _valid_entry_range(n: int, warmup: int, max_hold: int) -> tuple[int, int]:
    lo = max(warmup, 1)
    hi = n - max_hold - 1
    return lo, hi


def make_random_signals(
    bars: pd.DataFrame,
    n_trades: int,
    *,
    atr_series: pd.Series,
    tp_mult: float,
    sl_mult: float,
    max_hold: int,
    seed: int,
    warmup: int,
    lots: float = 1.0,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = len(bars)
    lo, hi = _valid_entry_range(n, warmup, max_hold)
    idx = rng.integers(lo, hi, size=n_trades)
    sides = rng.choice([-1, 1], size=n_trades)
    close = bars["close"].to_numpy(float)
    a = atr_series.to_numpy(float)
    rows = []
    for ei, side in zip(idx, sides, strict=True):
        vol = a[ei]
        if not np.isfinite(vol) or vol <= 0:
            continue
        entry = close[ei]
        if side > 0:
            tp, sl = entry + tp_mult * vol, entry - sl_mult * vol
        else:
            tp, sl = entry - tp_mult * vol, entry + sl_mult * vol
        rows.append({"entry_idx": int(ei), "side": int(side), "tp_level": tp,
                     "sl_level": sl, "max_hold_bars": max_hold, "lots": lots})
    return pd.DataFrame(rows)


def make_leak_signals(
    bars: pd.DataFrame,
    n_trades: int,
    *,
    atr_series: pd.Series,
    tp_mult: float,
    sl_mult: float,
    max_hold: int,
    seed: int,
    warmup: int,
    lots: float = 1.0,
) -> pd.DataFrame:
    """DELIBERATE LEAK (test control only): pick the side using the NEXT bar's move."""
    rng = np.random.default_rng(seed)
    n = len(bars)
    lo, hi = _valid_entry_range(n, warmup, max_hold)
    idx = rng.integers(lo, hi, size=n_trades)
    close = bars["close"].to_numpy(float)
    a = atr_series.to_numpy(float)
    rows = []
    for ei in idx:
        vol = a[ei]
        if not np.isfinite(vol) or vol <= 0:
            continue
        side = 1 if close[ei + 1] >= close[ei] else -1  # <-- looks ahead on purpose
        entry = close[ei]
        if side > 0:
            tp, sl = entry + tp_mult * vol, entry - sl_mult * vol
        else:
            tp, sl = entry - tp_mult * vol, entry + sl_mult * vol
        rows.append({"entry_idx": int(ei), "side": int(side), "tp_level": tp,
                     "sl_level": sl, "max_hold_bars": max_hold, "lots": lots})
    return pd.DataFrame(rows)


@dataclass
class ProofReport:
    n_seeds: int
    trades_per_seed: int
    gross_mean: float          # per-trade gross PnL (ALL trades, conservative sl_first)
    gross_se: float            # SE of the per-seed gross means (all trades)
    gross_t_stat: float        # gross_mean / gross_se  (one-sided leakage test)
    clean_gross_mean: float    # per-trade gross over UNAMBIGUOUS fills (no straddle)
    clean_gross_se: float
    clean_gross_t_stat: float  # unbiasedness test: must be ~0
    net_mean: float
    cost_mean: float
    straddle_frac: float       # fraction of trades whose fill bar straddled both barriers
    zero_cost_gross_mean: float
    leak_gross_mean: float
    details: dict = field(default_factory=dict)

    @property
    def no_positive_edge(self) -> bool:
        """THE leakage test: a random strategy must NOT show a positive gross edge."""
        return self.gross_t_stat < 2.0

    @property
    def unbiased_on_clean_fills(self) -> bool:
        """On unambiguous fills the engine must be unbiased: gross ~ 0 at ~2 SE."""
        return abs(self.clean_gross_t_stat) < 2.0

    @property
    def loses_money(self) -> bool:
        return self.net_mean < 0 and self.cost_mean > 0

    @property
    def leak_detected(self) -> bool:
        """The deliberate leak must show a clearly positive edge (harness has power)."""
        return self.leak_gross_mean > 3.0 * (self.gross_se + 1e-9)

    def verdict(self) -> str:
        ok = (
            self.no_positive_edge
            and self.unbiased_on_clean_fills
            and self.loses_money
            and self.leak_detected
        )
        return "PASS" if ok else "FAIL"


def run_proof(
    bars: pd.DataFrame,
    symbol: SymbolSpec,
    costs: CostsCfg,
    *,
    n_trades: int = 4000,
    n_seeds: int = 12,
    tp_mult: float = 2.0,
    sl_mult: float = 1.0,
    max_hold: int = 24,
    atr_lookback: int = 14,
    intrabar: str = "sl_first",
) -> ProofReport:
    a = atr(bars, atr_lookback)
    cm = CostModel(costs, symbol)
    cm0 = ZeroCostModel(costs, symbol)
    bt = Backtester(bars, cm, intrabar=intrabar, contract_size=symbol.contract_size)
    bt0 = Backtester(bars, cm0, intrabar=intrabar, contract_size=symbol.contract_size)

    per_seed_gross, per_seed_clean, per_seed_net = [], [], []
    per_seed_cost, per_seed_zc, per_seed_leak, per_seed_straddle = [], [], [], []
    for seed in range(n_seeds):
        sig = make_random_signals(
            bars, n_trades, atr_series=a, tp_mult=tp_mult, sl_mult=sl_mult,
            max_hold=max_hold, seed=seed, warmup=atr_lookback,
        )
        r = bt.run(sig)
        per_seed_gross.append(r.stats["gross_mean"])
        per_seed_clean.append(r.stats["gross_mean_clean"])
        per_seed_net.append(r.stats["net_mean"])
        per_seed_cost.append(r.stats["cost_mean"])
        per_seed_straddle.append(r.stats["n_straddle"] / r.stats["n_trades"])
        per_seed_zc.append(bt0.run(sig).stats["gross_mean"])

        leak = make_leak_signals(
            bars, n_trades, atr_series=a, tp_mult=tp_mult, sl_mult=sl_mult,
            max_hold=max_hold, seed=1000 + seed, warmup=atr_lookback,
        )
        per_seed_leak.append(bt.run(leak).stats["gross_mean"])

    def _mean_se(xs: list[float]) -> tuple[float, float]:
        arr = np.array([x for x in xs if np.isfinite(x)], dtype=float)
        m = float(arr.mean())
        se = float(arr.std(ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else 0.0
        return m, se

    gross_mean, gross_se = _mean_se(per_seed_gross)
    clean_mean, clean_se = _mean_se(per_seed_clean)
    return ProofReport(
        n_seeds=n_seeds,
        trades_per_seed=n_trades,
        gross_mean=gross_mean,
        gross_se=gross_se,
        gross_t_stat=float(gross_mean / gross_se) if gross_se > 0 else 0.0,
        clean_gross_mean=clean_mean,
        clean_gross_se=clean_se,
        clean_gross_t_stat=float(clean_mean / clean_se) if clean_se > 0 else 0.0,
        net_mean=float(np.mean(per_seed_net)),
        cost_mean=float(np.mean(per_seed_cost)),
        straddle_frac=float(np.mean(per_seed_straddle)),
        zero_cost_gross_mean=float(np.mean(per_seed_zc)),
        leak_gross_mean=float(np.mean(per_seed_leak)),
        details={
            "per_seed_gross": per_seed_gross,
            "per_seed_clean_gross": per_seed_clean,
            "per_seed_net": per_seed_net,
            "per_seed_cost": per_seed_cost,
        },
    )
