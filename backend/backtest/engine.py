"""Event-driven backtester.

Takes a set of signals (entry bar, side, tp/sl price levels, max hold, lots) and
simulates each trade over the bars, resolving the exit with the SAME barrier-touch
logic the labeler uses, then charging realistic costs on both fills. Produces a
trade ledger, an (additive) equity curve, and summary stats.

Causality: a trade opened at the close of ``entry_idx`` is resolved only from bars
strictly after it. Costs use the spread recorded on the actual fill bars. Nothing
here reads the future of a bar before it closes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from backend.labeling.triple_barrier import first_touch

from .costs import CostModel


def _resolve_breakeven(high, low, start, end, side, tp, sl, entry, be_r, intrabar):
    """First-touch resolution WITH a breakeven stop: once price has moved +``be_r``*risk in
    our favour, the stop is ratcheted to ``entry`` for all SUBSEQUENT bars. Returns
    ``(idx, outcome, price, straddle)`` like ``first_touch`` (outcome adds "breakeven"), or
    ``None`` if neither barrier is touched in range.

    Causal & conservative: arming happens only AFTER the bar that reaches the trigger (we
    never assume intrabar order helped us), and an adverse+favourable straddle resolves to
    the stop side ("sl_first"). Risk is the ORIGINAL entry-to-stop distance.
    """
    risk = abs(entry - sl)
    if be_r is None or risk <= 0:
        return None  # caller falls back to plain first_touch
    trigger = entry + be_r * risk * side
    armed = False
    for i in range(start, end + 1):
        eff_sl = entry if armed else sl
        if side > 0:
            tp_hit, sl_hit = high[i] >= tp, low[i] <= eff_sl
        else:
            tp_hit, sl_hit = low[i] <= tp, high[i] >= eff_sl
        if tp_hit and sl_hit:
            if intrabar == "tp_first":
                return i, "tp", tp, True
            return i, ("breakeven" if armed else "sl"), eff_sl, True
        if sl_hit:
            return i, ("breakeven" if armed else "sl"), eff_sl, False
        if tp_hit:
            return i, "tp", tp, False
        if not armed:  # arm for the NEXT bar if this bar's favourable extreme reached trigger
            fav = high[i] if side > 0 else low[i]
            if (side > 0 and fav >= trigger) or (side < 0 and fav <= trigger):
                armed = True
    return None


@dataclass
class BacktestResult:
    trades: pd.DataFrame
    equity: pd.Series
    stats: dict


class Backtester:
    def __init__(
        self,
        bars: pd.DataFrame,
        cost_model: CostModel,
        *,
        intrabar: str = "sl_first",
        contract_size: float = 100.0,
        initial_equity: float = 10_000.0,
    ):
        self.bars = bars.reset_index(drop=True)
        self.cm = cost_model
        self.intrabar = intrabar
        self.contract_size = contract_size
        self.initial_equity = initial_equity
        self._high = self.bars["high"].to_numpy(float)
        self._low = self.bars["low"].to_numpy(float)
        self._close = self.bars["close"].to_numpy(float)
        self._spread = self.bars["spread_points"].to_numpy(float)
        self._times = pd.to_datetime(self.bars["time_utc"], utc=True).to_numpy()

    def run(self, signals: pd.DataFrame, *, default_lots: float = 1.0) -> BacktestResult:
        n = len(self.bars)
        rows = []
        for s in signals.itertuples(index=False):
            ei = int(s.entry_idx)
            side = int(s.side)
            if ei < 0 or ei >= n - 1:
                continue
            tp = float(s.tp_level)
            sl = float(s.sl_level)
            max_hold = int(getattr(s, "max_hold_bars", 24))
            lots = float(getattr(s, "lots", np.nan))
            if not np.isfinite(lots):
                lots = default_lots
            if lots <= 0:
                continue

            be_r = getattr(s, "breakeven_r", None)
            be_r = float(be_r) if (be_r is not None and np.isfinite(be_r)) else None
            decay_bars = getattr(s, "momentum_decay_bars", None)
            decay_bars = int(decay_bars) if (decay_bars is not None and np.isfinite(decay_bars)) else None
            min_prog_r = getattr(s, "momentum_min_progress_r", None)
            min_prog_r = float(min_prog_r) if (min_prog_r is not None and np.isfinite(min_prog_r)) else None

            entry_price = self._close[ei]
            scan_end = min(ei + max_hold, n - 1)
            touch = None
            if be_r is not None:  # T5 exit overlay: ratchet stop to entry after +be_r favourable
                touch = _resolve_breakeven(self._high, self._low, ei + 1, scan_end, side,
                                           tp, sl, entry_price, be_r, self.intrabar)
            if touch is None:
                touch = first_touch(self._high, self._low, ei + 1, scan_end, side, tp, sl, self.intrabar)
            if touch is not None:
                exit_idx, outcome, exit_price, straddle = touch
            else:
                exit_idx, outcome, exit_price, straddle = scan_end, "vertical", self._close[scan_end], False

            # Optional time-based quality exit (5m-friendly): if, after N bars, price has not
            # made at least +min_progress_r*R favourable progress, close early at market.
            if decay_bars is not None and min_prog_r is not None and decay_bars > 0 and min_prog_r >= 0.0:
                d_idx = min(ei + decay_bars, scan_end)
                if d_idx > ei and (touch is None or exit_idx > d_idx):
                    risk = abs(entry_price - sl)
                    if risk > 0:
                        seg = slice(ei + 1, d_idx + 1)
                        if side > 0:
                            mfe_r = (float(self._high[seg].max()) - entry_price) / risk
                        else:
                            mfe_r = (entry_price - float(self._low[seg].min())) / risk
                        if mfe_r < min_prog_r:
                            exit_idx, outcome, exit_price, straddle = (
                                d_idx,
                                "momentum_decay",
                                float(self._close[d_idx]),
                                False,
                            )

            gross = (exit_price - entry_price) * side * lots * self.contract_size
            cost = self.cm.per_fill_cash(lots, self._spread[ei]) + self.cm.per_fill_cash(
                lots, self._spread[exit_idx]
            )
            net = gross - cost
            rows.append(
                {
                    "entry_idx": ei,
                    "exit_idx": exit_idx,
                    "t_entry": self._times[ei],
                    "t_exit": self._times[exit_idx],
                    "side": side,
                    "lots": lots,
                    "entry_price": entry_price,
                    "exit_price": exit_price,
                    "outcome": outcome,
                    "straddle": bool(straddle),
                    "gross_cash": gross,
                    "cost_cash": cost,
                    "net_cash": net,
                }
            )

        trades = pd.DataFrame(rows)
        return BacktestResult(trades=trades, equity=self._equity(trades), stats=self._stats(trades))

    def _equity(self, trades: pd.DataFrame) -> pd.Series:
        if trades.empty:
            return pd.Series([self.initial_equity])
        ordered = trades.sort_values("t_exit")
        eq = self.initial_equity + ordered["net_cash"].cumsum()
        eq.index = pd.to_datetime(ordered["t_exit"], utc=True)
        return eq

    def _stats(self, trades: pd.DataFrame) -> dict:
        if trades.empty:
            return {"n_trades": 0}
        net = trades["net_cash"]
        clean = trades[~trades["straddle"]]
        return {
            "n_trades": int(len(trades)),
            "n_straddle": int(trades["straddle"].sum()),
            "gross_total": float(trades["gross_cash"].sum()),
            "cost_total": float(trades["cost_cash"].sum()),
            "net_total": float(net.sum()),
            "gross_mean": float(trades["gross_cash"].mean()),
            "gross_mean_clean": float(clean["gross_cash"].mean()) if len(clean) else float("nan"),
            "net_mean": float(net.mean()),
            "cost_mean": float(trades["cost_cash"].mean()),
            "win_rate": float((net > 0).mean()),
            "net_std": float(net.std(ddof=1)) if len(net) > 1 else 0.0,
            "outcomes": trades["outcome"].value_counts().to_dict(),
        }
