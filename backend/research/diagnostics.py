"""Trade post-mortem: WHY does a strategy lose?

Runs a strategy's events through a per-trade simulation that records, for every trade,
the Maximum Favourable / Adverse Excursion (MFE/MAE in R units), the exit reason, the
cost as a fraction of the move, and the regime/session at entry. The aggregates separate
the distinct failure modes so a fix can be targeted rather than guessed:

  * costs dominate          -> cost/|gross| high; gross ~ 0 -> need bigger targets/fewer trades
  * stops too tight         -> losers' median MFE >= ~1R (price was in profit, then stopped)
  * targets too far / greedy-> winners give back large MFE; many timeouts
  * no signal               -> win rate ~ breakeven, MFE/MAE symmetric, regime-flat
  * regime/session specific -> losses concentrate in one regime/session

This is a measuring instrument, not a fix. It tells you which lever to pull.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from backend.backtest.costs import CostModel
from backend.features.build import build_features
from backend.labeling.primary import primary_events
from backend.labeling.triple_barrier import structure_levels
from backend.utils.indicators import atr


def _events_with_levels(bars, spec, atr_lookback):
    """Mirror the loop's event + barrier construction so the diagnosis matches the test."""
    feats = build_features(bars, atr_lookback=atr_lookback, timeframe=spec.timeframe)
    a = atr(bars, atr_lookback)
    ev = primary_events(bars, feats, spec.primary, **spec.primary_kwargs())
    ef = spec.event_filter()
    if ef is not None:
        ev = ef(ev, bars, feats)
    if ev.empty:
        return ev, feats, a
    ei = ev["entry_idx"].to_numpy(int)
    sd = ev["side"].to_numpy(int)
    if spec.barrier_mode == "structure":
        tp, sl = structure_levels(bars, ei, sd, a, rr=spec.rr)
    elif spec.barrier_mode == "event":
        tp, sl = ev["tp_level"].to_numpy(float), ev["sl_level"].to_numpy(float)
    else:
        av = a.to_numpy(float)
        close = bars["close"].to_numpy(float)
        tp = close[ei] + spec.tp * av[ei] * sd
        sl = close[ei] - spec.sl * av[ei] * sd
    ev = ev.assign(tp_level=tp, sl_level=sl)
    return ev, feats, a


def analyze_strategy(bars, spec, costs_cfg, symbol_spec, *, atr_lookback=14, max_hold=24) -> dict:
    bars = bars.reset_index(drop=True)
    ev, feats, a = _events_with_levels(bars, spec, atr_lookback)
    if ev.empty:
        return {"error": "no events"}
    high = bars["high"].to_numpy(float)
    low = bars["low"].to_numpy(float)
    close = bars["close"].to_numpy(float)
    spread = bars["spread_points"].to_numpy(float)
    n = len(bars)
    cm = CostModel(costs_cfg, symbol_spec)
    regime = feats["regime_code"].to_numpy(float) if "regime_code" in feats else np.full(n, np.nan)
    sess_cols = [c for c in ("session_london", "session_overlap", "session_newyork", "session_asia") if c in feats]

    rows = []
    for r in ev.itertuples():
        ei, side, tp, sl = int(r.entry_idx), int(r.side), float(r.tp_level), float(r.sl_level)
        if ei >= n - 1 or not (np.isfinite(tp) and np.isfinite(sl)):
            continue
        entry = close[ei]
        R = abs(entry - sl)
        if R <= 0:
            continue
        scan_end = min(ei + max_hold, n - 1)
        exit_idx, outcome, exit_price = scan_end, "timeout", close[scan_end]
        for i in range(ei + 1, scan_end + 1):
            tp_hit = high[i] >= tp if side > 0 else low[i] <= tp
            sl_hit = low[i] <= sl if side > 0 else high[i] >= sl
            if sl_hit:  # conservative: adverse barrier wins on a tie
                exit_idx, outcome, exit_price = i, "sl", sl
                break
            if tp_hit:
                exit_idx, outcome, exit_price = i, "tp", tp
                break
        seg = slice(ei + 1, exit_idx + 1)
        if side > 0:
            mfe = (high[seg].max() - entry) if exit_idx > ei else 0.0
            mae = (entry - low[seg].min()) if exit_idx > ei else 0.0
        else:
            mfe = (entry - low[seg].min()) if exit_idx > ei else 0.0
            mae = (high[seg].max() - entry) if exit_idx > ei else 0.0
        gross = (exit_price - entry) * side
        cost_cash = cm.per_fill_cash(1.0, spread[ei]) + cm.per_fill_cash(1.0, spread[exit_idx])
        gross_cash = gross * symbol_spec.contract_size
        net_cash = gross_cash - cost_cash
        rows.append({
            "outcome": outcome, "win": net_cash > 0,
            "gross_cash": gross_cash, "cost_cash": cost_cash, "net_cash": net_cash,
            "mfe_R": mfe / R, "mae_R": mae / R, "bars_held": exit_idx - ei,
            "regime": regime[ei], "side": side,
            "session": next((c.replace("session_", "") for c in sess_cols
                             if feats[c].to_numpy(float)[ei] > 0), "none"),
        })
    df = pd.DataFrame(rows)
    if df.empty:
        return {"error": "no resolvable trades"}

    losers = df[~df["win"]]
    winners = df[df["win"]]
    n_t = len(df)
    win_rate = float(df["win"].mean())
    avg_net = float(df["net_cash"].mean())
    avg_gross = float(df["gross_cash"].mean())
    avg_cost = float(df["cost_cash"].mean())
    avg_R = abs(avg_gross) if avg_gross else 1.0
    # breakeven win rate for the realized average win/loss sizes
    aw = float(winners["net_cash"].mean()) if len(winners) else 0.0
    al = float(-losers["net_cash"].mean()) if len(losers) else 0.0
    be_wr = al / (aw + al) if (aw + al) > 0 else float("nan")
    # profit factor = gross profit / gross loss (both net-of-cost, cash); >1 is profitable.
    win_sum = float(winners["net_cash"].sum()) if len(winners) else 0.0
    loss_sum = float(-losers["net_cash"].sum()) if len(losers) else 0.0
    profit_factor = (win_sum / loss_sum) if loss_sum > 0 else (float("inf") if win_sum > 0 else 0.0)
    # how far the realized win rate clears the breakeven required for this win/loss geometry
    edge_over_be = (win_rate - be_wr) if be_wr == be_wr else float("nan")
    # loss clustering
    streak = mx = 0
    for w in df["win"]:
        streak = 0 if w else streak + 1
        mx = max(mx, streak)

    def _grp(col):
        return {str(k): {"n": int(len(g)), "win_rate": round(float(g["win"].mean()), 3),
                         "gross_mean": round(float(g["gross_cash"].mean()), 1),
                         "net_mean": round(float(g["net_cash"].mean()), 1)}
                for k, g in df.groupby(col)}

    return {
        "n_trades": n_t, "win_rate": round(win_rate, 3),
        "avg_net": round(avg_net, 1), "avg_gross": round(avg_gross, 1), "avg_cost": round(avg_cost, 1),
        "cost_to_gross": round(avg_cost / (abs(avg_gross) + 1e-9), 2),
        "avg_win": round(aw, 1), "avg_loss": round(al, 1),
        "profit_factor": (round(profit_factor, 2) if np.isfinite(profit_factor) else None),
        "outcomes": {k: int(v) for k, v in df["outcome"].value_counts().items()},
        "breakeven_win_rate": round(be_wr, 3) if be_wr == be_wr else None,
        "edge_over_breakeven": round(edge_over_be, 3) if edge_over_be == edge_over_be else None,
        "losers_median_mfe_R": round(float(losers["mfe_R"].median()), 2) if len(losers) else None,
        "losers_pct_reached_1R": round(float((losers["mfe_R"] >= 1.0).mean()), 3) if len(losers) else None,
        "winners_median_mae_R": round(float(winners["mae_R"].median()), 2) if len(winners) else None,
        "max_consecutive_losses": int(mx),
        "by_regime": _grp("regime"),
        "by_session": _grp("session"),
        "diagnosis": _diagnose(win_rate, be_wr, avg_cost, avg_gross, losers),
    }


def _diagnose(win_rate, be_wr, avg_cost, avg_gross, losers) -> list[str]:
    out = []
    if abs(avg_gross) < 1.5 * avg_cost:
        out.append("COSTS DOMINATE: average move is small relative to round-trip cost; "
                   "need materially larger targets or far fewer/higher-quality trades.")
    if len(losers) and (losers["mfe_R"] >= 1.0).mean() > 0.4:
        out.append("STOPS TOO TIGHT: >40% of losers were +1R in profit before reversing to the "
                   "stop; a wider stop, a breakeven move, or a partial/trailing exit may help.")
    if be_wr == be_wr and win_rate < be_wr - 0.02:
        out.append(f"BELOW BREAKEVEN: win rate {win_rate:.2f} < required {be_wr:.2f} for this R:R.")
    if avg_gross <= 0:
        out.append("NO GROSS EDGE: entries have non-positive expectancy even before costs — the "
                   "signal itself does not predict direction; no exit tweak fixes this.")
    if not out:
        out.append("No single dominant failure mode; edge (if any) is marginal vs noise.")
    return out
