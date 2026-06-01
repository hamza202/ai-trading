"""Expected-value ranker — Phase 2, the conditional path.

The meta-model ([train.py](backend/models/train.py)) answers a binary question: "will this
setup hit TP before SL?" It treats a +0.2R scrape and a +3R runner as the same win. A
ranker instead predicts the *magnitude* of the outcome — E[realized_R] per trade — so the
decision engine can take only the top slice by expected value, not merely "probably a win".

This is built as a SIBLING to ``train_meta_model``, never a replacement, and under a hard
condition the constitution demands: **it must prove OOS discrimination or be dropped.** We
already measured that direction is unpredictable from OHLCV (AUC~0.50); a magnitude ranker
on the same features will most likely fail too. So the verdict here is binary and honest:

  * RANKER EDGE  — OOS rank-IC (Spearman of predicted vs realized R) clears a margin AND the
                   top predicted-R quintile beats the bottom on realized net/trade AND is
                   net-positive. Only then is the fitted model returned for downstream use.
  * NO RANKING EDGE — anything less. ``model`` is returned as ``None``; the caller must keep
                   the existing path. "It didn't discriminate" -> drop it, don't ship it.

Like every other path it is OOS by construction: purged K-Fold + embargo for the IC, a
held-out test window for the net check. It proposes nothing for promotion on its own.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone

from backend.backtest.costs import CostModel
from backend.backtest.engine import Backtester
from backend.features.build import build_features
from backend.features.registry import feature_columns
from backend.labeling.meta import build_training_set
from backend.labeling.primary import primary_events
from backend.labeling.triple_barrier import BarrierConfig
from backend.utils.indicators import atr
from backend.validation.purged_cv import purged_kfold_splits, time_splits_with_embargo

# Discrimination bar. Rank-IC ~ 0 means the ranker carries no information about which trade
# pays more; we require a small but real positive IC before believing it ranks at all.
MIN_RANK_IC = 0.05
MIN_TEST_TRADES = 30


def _regressor(model: str):
    if model == "linear":
        from sklearn.linear_model import Ridge
        return Ridge(alpha=1.0)
    try:
        from lightgbm import LGBMRegressor
        return LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
                             min_child_samples=50, subsample=0.8, colsample_bytree=0.8,
                             n_jobs=-1, verbose=-1)
    except Exception:  # noqa: BLE001
        from sklearn.ensemble import HistGradientBoostingRegressor
        return HistGradientBoostingRegressor(max_depth=4, learning_rate=0.05)


def _spearman_ic(pred: np.ndarray, real: np.ndarray) -> float:
    """Spearman rank correlation = Pearson correlation of the ranks. NaN-safe, [-1, 1]."""
    m = np.isfinite(pred) & np.isfinite(real)
    if m.sum() < 20:
        return float("nan")
    rp = pd.Series(pred[m]).rank().to_numpy()
    rr = pd.Series(real[m]).rank().to_numpy()
    if rp.std() == 0 or rr.std() == 0:
        return float("nan")
    return float(np.corrcoef(rp, rr)[0, 1])


def train_ranker_model(
    bars: pd.DataFrame,
    symbol_spec,
    costs_cfg,
    *,
    primary_kind: str = "breakout",
    model: str = "gbm",
    barrier_cfg: BarrierConfig | None = None,
    atr_lookback: int = 14,
    n_purged_splits: int = 5,
    embargo: int = 50,
    timeframe: str | None = None,
    feature_subset: list[str] | None = None,
    event_filter=None,
    barrier_mode: str = "atr",
    rr: float = 2.0,
    primary_kwargs: dict | None = None,
    top_quantile: float = 0.8,
) -> tuple[object | None, dict]:
    """Train + OOS-evaluate an E[realized_R] ranker. Returns (model_or_None, report).

    ``model`` (the fitted regressor) is returned ONLY if the ranker discriminates OOS;
    otherwise it is None and ``report['verdict']`` explains why it was dropped.
    """
    cfg = barrier_cfg or BarrierConfig()
    bars = bars.reset_index(drop=True)
    feats = build_features(bars, atr_lookback=atr_lookback, timeframe=timeframe)
    a = atr(bars, atr_lookback)
    events = primary_events(bars, feats, primary_kind, **(primary_kwargs or {}))
    if event_filter is not None:
        events = event_filter(events, bars, feats)
    ds = build_training_set(bars, feats, events, cfg, atr_lookback=atr_lookback,
                            barrier_mode=barrier_mode, rr=rr)
    if len(ds) < 500:
        return None, {"error": "too few events", "n_events": int(len(ds))}
    ds = ds.sort_values("t_entry").reset_index(drop=True)

    cols = feature_subset if feature_subset is not None else feature_columns()
    X = ds[cols]
    y = ds["realized_R"].to_numpy(float)      # target = realized R per trade (magnitude + sign)
    w = ds["sample_weight"].to_numpy(float)
    t_entry = ds["t_entry"].to_numpy()
    t_touch = ds["t_touch"].to_numpy()

    report: dict = {
        "primary_kind": primary_kind, "model": model, "n_events": int(len(ds)),
        "target": "realized_R", "mean_realized_R": float(np.mean(y)),
        "barriers": {"tp": cfg.tp_atr_mult, "sl": cfg.sl_atr_mult, "max_hold": cfg.max_hold_bars},
    }

    # --- purged K-Fold OOS predictions -> rank IC ---------------------------- #
    oos_p = np.full(len(ds), np.nan)
    for tr, te in purged_kfold_splits(t_entry, t_touch, n_splits=n_purged_splits,
                                      embargo_frac=embargo / len(ds)):
        if len(tr) < 100 or len(te) == 0:
            continue
        reg = clone(_regressor(model))
        reg.fit(X.iloc[tr], y[tr], sample_weight=w[tr])
        oos_p[te] = reg.predict(X.iloc[te])
    ic = _spearman_ic(oos_p, y)
    report["oos_rank_ic"] = ic

    # --- held-out test window: does top predicted-R quintile pay more, net? -- #
    tr, _ca, teidx = time_splits_with_embargo(len(ds), embargo=embargo)
    reg = clone(_regressor(model))
    reg.fit(X.iloc[tr], y[tr], sample_weight=w[tr])
    p_test = reg.predict(X.iloc[teidx])
    test_rows = ds.iloc[teidx].copy()
    test_rows["pred_R"] = p_test

    cm = CostModel(costs_cfg, symbol_spec)
    bt = Backtester(bars, cm, contract_size=symbol_spec.contract_size)
    av = a.to_numpy(float)

    def _bt(rows: pd.DataFrame) -> dict:
        if rows.empty:
            return {"n_trades": 0, "net_total": 0.0, "net_mean": 0.0, "win_rate": float("nan")}
        sig = []
        for r in rows.itertuples():
            ei, side, vol = int(r.entry_idx), int(r.side), av[int(r.entry_idx)]
            if not np.isfinite(vol) or vol <= 0:
                continue
            entry = bars["close"].iloc[ei]
            sig.append({"entry_idx": ei, "side": side,
                        "tp_level": entry + cfg.tp_atr_mult * vol * side,
                        "sl_level": entry - cfg.sl_atr_mult * vol * side,
                        "max_hold_bars": cfg.max_hold_bars, "lots": 1.0})
        res = bt.run(pd.DataFrame(sig))
        return {k: res.stats.get(k) for k in ("n_trades", "net_total", "net_mean", "win_rate")}

    cut = test_rows["pred_R"].quantile(top_quantile)
    top = test_rows[test_rows["pred_R"] >= cut]
    bot = test_rows[test_rows["pred_R"] <= test_rows["pred_R"].quantile(1 - top_quantile)]
    top_bt, bot_bt, all_bt = _bt(top), _bt(bot), _bt(test_rows)
    report["edge"] = {
        "top_quantile": top_quantile, "take_all": all_bt,
        "top_selected": top_bt, "bottom_selected": bot_bt, "n_top": int(len(top)),
    }

    top_net = top_bt["net_mean"] or 0.0
    bot_net = bot_bt["net_mean"] or 0.0
    discriminates = bool(
        np.isfinite(ic) and ic >= MIN_RANK_IC
        and top_bt["n_trades"] >= MIN_TEST_TRADES
        and top_net > bot_net and top_net > 0
    )
    report["discriminates"] = discriminates
    report["verdict"] = (
        "RANKER EDGE (top predicted-R trades pay more, net>0 OOS; IC clears margin)"
        if discriminates else
        f"NO RANKING EDGE (rank IC={ic:.3f}, top net/trade={top_net:.1f}); dropped — keep existing path"
    )
    return (reg if discriminates else None), report
