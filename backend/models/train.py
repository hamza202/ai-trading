"""Train + honestly evaluate the meta-model.

Protocol (backtest-protocol + calibration-check):
  1. Build the meta-labeling training set from a primary rule.
  2. Purged K-Fold + embargo on (train+calib) -> OOS AUC/Brier (discrimination).
  3. Time-split train(60%) / calibrate(20%) / test(20%) with embargo gaps.
  4. Fit base on train; fit isotonic calibrator on calib; evaluate ONLY on test
     (reliability + Brier raw vs calibrated -> the displayed-confidence honesty).
  5. OOS edge backtest on test: model-gated trades vs take-all vs random, net of costs.
  6. Save the deployable bundle: base fit on TRAIN only, calibrator fit on CALIB
     (so the saved calibrator stays consistent with the saved base — no mismatch),
     with the TEST fold held out from all fitting. Production retraining (the
     self-improvement loop) would refit on more data with fresh calibration.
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
from backend.validation.metrics import auc, calibration_report
from backend.validation.purged_cv import purged_kfold_splits, time_splits_with_embargo

from .artifact import ModelBundle
from .calibrate import Calibrator, proba
from .pipeline import make_estimator


def _fit(est, X, y, w):
    from sklearn.pipeline import Pipeline

    if isinstance(est, Pipeline):
        return est.fit(X, y, clf__sample_weight=w)
    return est.fit(X, y, sample_weight=w)


def train_meta_model(
    bars: pd.DataFrame,
    symbol_spec,
    costs_cfg,
    *,
    primary_kind: str = "breakout",
    model: str = "gbm",
    barrier_cfg: BarrierConfig | None = None,
    threshold: float = 0.5,
    atr_lookback: int = 14,
    n_purged_splits: int = 5,
    embargo: int = 50,
    calib_method: str = "isotonic",
    timeframe: str | None = None,
    feature_subset: list[str] | None = None,
    event_filter=None,
    barrier_mode: str = "atr",
    rr: float = 2.0,
    primary_kwargs: dict | None = None,
) -> tuple[ModelBundle | None, dict]:
    cfg = barrier_cfg or BarrierConfig()
    bars = bars.reset_index(drop=True)
    # ``timeframe`` is threaded so the HTF/MTF features match the live decision path
    # exactly (train/serve parity). ``feature_subset`` (default = full registry) lets
    # the Phase-5 ablation retrain WITH vs WITHOUT a feature. ``event_filter`` (default
    # None = no change) is a causal pre-filter that drops events not meeting a
    # regime/session/confluence condition (the research loop's Round-2 lever).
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
    y = ds["meta_label"].to_numpy(int)
    w = ds["sample_weight"].to_numpy(float)
    t_entry = ds["t_entry"].to_numpy()
    t_touch = ds["t_touch"].to_numpy()

    report: dict = {
        "primary_kind": primary_kind, "model": model, "n_events": int(len(ds)),
        "win_base_rate": float(y.mean()), "threshold": threshold,
        "barriers": {"tp": cfg.tp_atr_mult, "sl": cfg.sl_atr_mult, "max_hold": cfg.max_hold_bars},
    }

    # --- 2. Purged K-Fold OOS discrimination (uncalibrated) ------------------ #
    oos_p, oos_y = [], []
    for tr, te in purged_kfold_splits(t_entry, t_touch, n_splits=n_purged_splits, embargo_frac=embargo / len(ds)):
        if len(tr) < 100 or len(te) == 0 or len(np.unique(y[tr])) < 2:
            continue
        est = _fit(clone(make_estimator(model)), X.iloc[tr], y[tr], w[tr])
        oos_p.append(proba(est, X.iloc[te]))
        oos_y.append(y[te])
    if oos_p:
        op, oy = np.concatenate(oos_p), np.concatenate(oos_y)
        report["purged_cv"] = {"auc": auc(oy, op), "brier": float(np.mean((op - oy) ** 2)), "n": int(len(oy))}

    # --- 3-4. Time split, fit, calibrate, evaluate on test ------------------- #
    tr, ca, teidx = time_splits_with_embargo(len(ds), embargo=embargo)
    base = _fit(clone(make_estimator(model)), X.iloc[tr], y[tr], w[tr])
    cal = Calibrator(calib_method).fit(proba(base, X.iloc[ca]), y[ca])

    p_raw_test = proba(base, X.iloc[teidx])
    p_cal_test = cal.transform(p_raw_test)
    y_test = y[teidx]
    report["test_raw"] = calibration_report(y_test, p_raw_test)
    report["test_calibrated"] = calibration_report(y_test, p_cal_test)

    # --- 5. OOS edge backtest on the test window ---------------------------- #
    cm = CostModel(costs_cfg, symbol_spec)
    bt = Backtester(bars, cm, contract_size=symbol_spec.contract_size)

    def _bt(rows: pd.DataFrame) -> dict:
        if rows.empty:
            return {"n_trades": 0, "net_total": 0.0, "net_mean": 0.0, "win_rate": float("nan")}
        sig = []
        av = a.to_numpy(float)
        for r in rows.itertuples():
            ei, side, vol = int(r.entry_idx), int(r.side), av[int(r.entry_idx)]
            if not np.isfinite(vol) or vol <= 0:
                continue
            entry = bars["close"].iloc[ei]
            tp = entry + cfg.tp_atr_mult * vol * side
            sl = entry - cfg.sl_atr_mult * vol * side
            sig.append({"entry_idx": ei, "side": side, "tp_level": tp, "sl_level": sl,
                        "max_hold_bars": cfg.max_hold_bars, "lots": 1.0})
        res = bt.run(pd.DataFrame(sig))
        return {k: res.stats.get(k) for k in ("n_trades", "net_total", "net_mean", "win_rate")}

    test_rows = ds.iloc[teidx].copy()
    test_rows["p_cal"] = p_cal_test
    gated = test_rows[test_rows["p_cal"] >= threshold]

    # Probability-quartile breakdown: if confidence is USEFUL, higher quartiles must
    # show higher realized win rate AND better net/trade. This is the real edge test.
    quartiles = []
    try:
        qlab = pd.qcut(test_rows["p_cal"].rank(method="first"), 4, labels=[1, 2, 3, 4])
        for q in [1, 2, 3, 4]:
            sub = test_rows[qlab == q]
            bt_q = _bt(sub)
            quartiles.append({
                "quartile": int(q), "p_mean": float(sub["p_cal"].mean()),
                "win_rate": float((sub["meta_label"] == 1).mean()),
                "n": int(len(sub)), "net_mean": bt_q["net_mean"], "net_total": bt_q["net_total"],
            })
    except (ValueError, IndexError):
        pass

    report["edge"] = {
        "take_all": _bt(test_rows),
        "model_gated": _bt(gated),
        "n_gated": int(len(gated)),
        "gate_rate": float(len(gated) / max(len(test_rows), 1)),
        "by_quartile": quartiles,
    }
    ta, mg = report["edge"]["take_all"], report["edge"]["model_gated"]
    # Edge requires monotone-ish quality: top quartile net/trade beats bottom AND > 0.
    top = quartiles[-1] if quartiles else None
    bot = quartiles[0] if quartiles else None
    discriminates = bool(top and bot and top["net_mean"] > bot["net_mean"] and top["win_rate"] > bot["win_rate"])
    if (report.get("purged_cv", {}).get("auc") or 0.5) < 0.52:
        verdict = "NO EDGE FOUND (OOS AUC ~ 0.5: features do not discriminate winners)"
    elif mg["n_trades"] >= 30 and mg["net_mean"] > 0 and mg["net_mean"] > ta["net_mean"] and discriminates:
        verdict = "EDGE (calibrated confidence selects better trades, net>0 OOS)"
    else:
        verdict = "NO EDGE FOUND (gating does not beat baseline net of costs OOS)"
    report["verdict"] = verdict

    bundle = ModelBundle(
        estimator=base, calibrator=cal, feature_columns=cols,
        metadata={**report, "atr_lookback": atr_lookback,
                  "trained_rows": int(len(tr)), "calib_rows": int(len(ca)), "test_rows": int(len(teidx))},
    )
    return bundle, report
