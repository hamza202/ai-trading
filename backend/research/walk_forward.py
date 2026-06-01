"""Reusable, cost-aware walk-forward — the generalization of ``scripts/walkforward_4h.py``.

Expanding-window walk-forward: train on the past, test on the next block, repeat.
Per fold we fit the GBM base on the train core, calibrate isotonic on a held-out train
tail, learn the confidence threshold ON TRAIN ONLY, then apply it to the future OOS
block and run the real ``Backtester`` (spread + slippage) on the gated trades.

Honest guards (identical to the trusted 4h script): strictly forward folds; an
overlapping-label purge at each train/test boundary; the threshold learned on train (no
look-ahead). If the gated, top-confidence trades stay net-positive across folds,
selectivity is a real edge; if they go net-negative once costs are applied, the gross
signal does not survive.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.base import clone

from backend.backtest.costs import CostModel
from backend.backtest.engine import Backtester
from backend.features.build import build_features
from backend.labeling.meta import build_training_set
from backend.labeling.primary import primary_events
from backend.labeling.triple_barrier import BarrierConfig, structure_levels
from backend.models.calibrate import Calibrator, proba
from backend.models.pipeline import make_estimator
from backend.utils.indicators import atr
from backend.validation.metrics import expected_calibration_error


@dataclass
class WalkForwardResult:
    spec_hash: str
    n_events: int
    n_folds_used: int
    # pooled gated out-of-sample performance (the trades we would actually take)
    pooled_net_mean: float
    pooled_net_total: float
    n_gated: int
    win_rate: float          # cost-aware: fraction of gated trades with net_cash > 0
    cost_mean: float         # mean round-trip cost per gated trade
    per_fold: list[dict] = field(default_factory=list)
    frac_folds_positive: float = 0.0
    gated_net_series: list[float] = field(default_factory=list)  # per-trade net (Sharpe/PBO)
    quartile_monotonic: bool = False
    oos_ece: float = float("nan")

    @property
    def has_trades(self) -> bool:
        return self.n_gated > 0


def spec_hash(*, timeframe, primary, feature_subset, barrier_cfg, threshold_quantile,
              model, calib_method, event_kwargs=None) -> str:
    """Stable short hash identifying a research config (used by the lockbox ledger)."""
    payload = {
        "timeframe": timeframe,
        "primary": primary,
        "features": sorted(feature_subset),
        "barriers": [barrier_cfg.tp_atr_mult, barrier_cfg.sl_atr_mult, barrier_cfg.max_hold_bars],
        "threshold_quantile": threshold_quantile,
        "model": model,
        "calib_method": calib_method,
        "event_kwargs": event_kwargs or {},
    }
    blob = json.dumps(payload, sort_keys=True, default=str).encode()
    return hashlib.sha1(blob).hexdigest()[:16]


def walk_forward(
    bars: pd.DataFrame,
    symbol_spec,
    costs_cfg,
    *,
    timeframe: str,
    primary: str = "breakout",
    feature_subset: list[str],
    barrier_cfg: BarrierConfig | None = None,
    threshold_quantile: float = 0.75,
    model: str = "gbm",
    calib_method: str = "isotonic",
    atr_lookback: int = 14,
    n_blocks: int = 6,
    min_train_blocks: int = 2,
    event_kwargs: dict | None = None,
    event_filter=None,
    barrier_mode: str = "atr",
    rr: float = 2.0,
    breakeven_r: float | None = None,
    hash_override: str | None = None,
) -> WalkForwardResult:
    bcfg = barrier_cfg or BarrierConfig()
    event_kwargs = event_kwargs or {}
    bars = bars.reset_index(drop=True)
    sh = hash_override or spec_hash(
        timeframe=timeframe, primary=primary, feature_subset=feature_subset,
        barrier_cfg=bcfg, threshold_quantile=threshold_quantile, model=model,
        calib_method=calib_method, event_kwargs=event_kwargs,
    )

    feats = build_features(bars, atr_lookback=atr_lookback, timeframe=timeframe)
    a = atr(bars, atr_lookback)
    av = a.to_numpy(float)
    ev = primary_events(bars, feats, primary, **event_kwargs)
    if event_filter is not None:
        ev = event_filter(ev, bars, feats)
    ds = (build_training_set(bars, feats, ev, bcfg, atr_lookback=atr_lookback,
                             barrier_mode=barrier_mode, rr=rr)
          .sort_values("t_entry").reset_index(drop=True))

    empty = WalkForwardResult(spec_hash=sh, n_events=int(len(ds)), n_folds_used=0,
                              pooled_net_mean=0.0, pooled_net_total=0.0, n_gated=0,
                              win_rate=float("nan"), cost_mean=float("nan"))
    if len(ds) < n_blocks * 20 or len(np.unique(ds["meta_label"])) < 2:
        return empty

    if barrier_mode == "structure":
        _tp, _sl = structure_levels(bars, ds["entry_idx"].to_numpy(int),
                                    ds["side"].to_numpy(int), a, rr=rr)
        ds = ds.assign(tp_struct=_tp, sl_struct=_sl)
    elif barrier_mode == "event":
        lvl = ev.drop_duplicates("entry_idx").set_index("entry_idx")
        ds = ds.assign(tp_struct=ds["entry_idx"].map(lvl["tp_level"]),
                       sl_struct=ds["entry_idx"].map(lvl["sl_level"]))

    X = ds[feature_subset]
    y = ds["meta_label"].to_numpy(int)
    w = ds["sample_weight"].to_numpy(float)
    t_entry = ds["t_entry"].to_numpy()
    t_touch = ds["t_touch"].to_numpy()

    cm = CostModel(costs_cfg, symbol_spec)
    bt = Backtester(bars, cm, contract_size=symbol_spec.contract_size)

    def _signals(sub: pd.DataFrame) -> pd.DataFrame:
        sig = []
        for r in sub.itertuples():
            ei, side, vol = int(r.entry_idx), int(r.side), av[int(r.entry_idx)]
            if not np.isfinite(vol) or vol <= 0:
                continue
            entry = bars["close"].iloc[ei]
            if barrier_mode in ("structure", "event"):
                tp, sl = getattr(r, "tp_struct", np.nan), getattr(r, "sl_struct", np.nan)
                if not (np.isfinite(tp) and np.isfinite(sl)):
                    continue
            else:
                tp = entry + bcfg.tp_atr_mult * vol * side
                sl = entry - bcfg.sl_atr_mult * vol * side
            sig.append({"entry_idx": ei, "side": side, "tp_level": tp, "sl_level": sl,
                        "max_hold_bars": bcfg.max_hold_bars, "lots": 1.0,
                        "breakeven_r": breakeven_r})
        return pd.DataFrame(sig)

    def _bt(sub: pd.DataFrame):
        sig = _signals(sub)
        if sig.empty:
            return None
        return bt.run(sig)

    blocks = np.array_split(np.arange(len(ds)), n_blocks)
    per_fold: list[dict] = []
    pooled_gated_idx: list[int] = []
    oos_p: list[np.ndarray] = []
    oos_y: list[np.ndarray] = []

    for k in range(min_train_blocks, n_blocks):
        tr_idx = np.concatenate(blocks[:k])
        te_idx = blocks[k]
        te_start = t_entry[te_idx].min()
        tr_idx = tr_idx[t_touch[tr_idx] < te_start]  # purge overlap at the boundary
        if len(np.unique(y[tr_idx])) < 2 or len(tr_idx) < 100:
            continue
        cut = int(len(tr_idx) * 0.8)
        core, calib = tr_idx[:cut], tr_idx[cut:]
        if len(calib) < 10 or len(np.unique(y[core])) < 2:
            continue
        est = clone(make_estimator(model))
        est.fit(X.iloc[core], y[core], sample_weight=w[core])
        cal = Calibrator(calib_method).fit(proba(est, X.iloc[calib]), y[calib])
        thr = float(np.quantile(cal.transform(proba(est, X.iloc[calib])), threshold_quantile))
        p_oos = cal.transform(proba(est, X.iloc[te_idx]))
        oos_p.append(p_oos)
        oos_y.append(y[te_idx])
        gated_mask = p_oos >= thr
        gated_idx = te_idx[gated_mask]
        res = _bt(ds.iloc[gated_idx]) if len(gated_idx) else None
        fold_net = float(res.stats.get("net_mean", 0.0)) if res is not None else 0.0
        per_fold.append({
            "fold": int(k), "n_train": int(len(tr_idx)), "n_oos": int(len(te_idx)),
            "threshold": thr, "n_gated": int(gated_mask.sum()),
            "gated_net_mean": fold_net,
        })
        pooled_gated_idx.extend(int(i) for i in gated_idx)

    if not per_fold:
        return empty

    # --- pooled gated performance ----------------------------------------- #
    pooled_res = _bt(ds.iloc[pooled_gated_idx]) if pooled_gated_idx else None
    if pooled_res is None or pooled_res.trades.empty:
        pooled_net_mean = pooled_net_total = 0.0
        n_gated = 0
        win_rate = cost_mean = float("nan")
        gated_net_series: list[float] = []
    else:
        st = pooled_res.stats
        pooled_net_mean = float(st["net_mean"])
        pooled_net_total = float(st["net_total"])
        n_gated = int(st["n_trades"])
        win_rate = float(st["win_rate"])
        cost_mean = float(st["cost_mean"])
        gated_net_series = pooled_res.trades.sort_values("t_exit")["net_cash"].astype(float).tolist()

    frac_pos = float(np.mean([f["gated_net_mean"] > 0 for f in per_fold])) if per_fold else 0.0

    # --- confidence informativeness over ALL pooled OOS events ------------- #
    quartile_monotonic = False
    oos_ece = float("nan")
    if oos_p:
        p_all = np.concatenate(oos_p)
        y_all = np.concatenate(oos_y)
        oos_ece = expected_calibration_error(y_all, p_all)
        # quartile by calibrated confidence; top quartile must beat the bottom on
        # both cost-aware net/trade and win rate (the real "is confidence useful?" test).
        idx_all = np.concatenate([blocks[k] for k in range(min_train_blocks, n_blocks)
                                  if any(f["fold"] == k for f in per_fold)])
        # align p_all/y_all order with idx_all (folds appended in order)
        try:
            qdf = pd.DataFrame({"idx": idx_all, "p": p_all})
            qlab = pd.qcut(qdf["p"].rank(method="first"), 4, labels=[1, 2, 3, 4])
            tops, bots = qdf[qlab == 4]["idx"].to_numpy(), qdf[qlab == 1]["idx"].to_numpy()
            rt, rb = _bt(ds.iloc[tops]), _bt(ds.iloc[bots])
            if rt is not None and rb is not None and not rt.trades.empty and not rb.trades.empty:
                quartile_monotonic = bool(
                    rt.stats["net_mean"] > rb.stats["net_mean"]
                    and rt.stats["win_rate"] > rb.stats["win_rate"]
                )
        except (ValueError, IndexError):
            pass

    return WalkForwardResult(
        spec_hash=sh, n_events=int(len(ds)), n_folds_used=len(per_fold),
        pooled_net_mean=pooled_net_mean, pooled_net_total=pooled_net_total,
        n_gated=n_gated, win_rate=win_rate, cost_mean=cost_mean,
        per_fold=per_fold, frac_folds_positive=frac_pos,
        gated_net_series=gated_net_series, quartile_monotonic=quartile_monotonic,
        oos_ece=oos_ece,
    )


def holdout_eval(
    research_bars: pd.DataFrame,
    holdout_bars: pd.DataFrame,
    symbol_spec,
    costs_cfg,
    *,
    timeframe: str,
    primary: str,
    feature_subset: list[str],
    barrier_cfg: BarrierConfig | None = None,
    threshold_quantile: float = 0.75,
    model: str = "gbm",
    calib_method: str = "isotonic",
    atr_lookback: int = 14,
    event_kwargs: dict | None = None,
    event_filter=None,
    barrier_mode: str = "atr",
    rr: float = 2.0,
    breakeven_r: float | None = None,
) -> dict:
    """The single, final out-of-sample confirmation against the lockbox slice.

    Fit the base + calibrator on ALL research data, learn the threshold on the research
    calibration tail (no look-ahead), then apply ONCE to the holdout and backtest the
    gated trades. Features are built on research+holdout concatenated so holdout bars
    have proper indicator history — strictly past data, no leakage. This is one
    train->test split (train = research, test = holdout), not a walk-forward.
    """
    bcfg = barrier_cfg or BarrierConfig()
    event_kwargs = event_kwargs or {}
    combined = pd.concat([research_bars, holdout_bars], ignore_index=True).reset_index(drop=True)
    R = len(research_bars)

    feats = build_features(combined, atr_lookback=atr_lookback, timeframe=timeframe)
    a = atr(combined, atr_lookback)
    av = a.to_numpy(float)
    ev = primary_events(combined, feats, primary, **event_kwargs)
    if event_filter is not None:
        ev = event_filter(ev, combined, feats)
    ds = (build_training_set(combined, feats, ev, bcfg, atr_lookback=atr_lookback,
                             barrier_mode=barrier_mode, rr=rr)
          .sort_values("t_entry").reset_index(drop=True))

    base = {"n_trades": 0, "net_mean": 0.0, "net_total": 0.0, "win_rate": float("nan"),
            "oos_ece": float("nan"), "threshold": float("nan"),
            "net_positive": False, "calibration_ok": False, "spec": f"{timeframe}/{primary}"}
    if ds.empty:
        return base

    entry_idx = ds["entry_idx"].to_numpy(int)
    t_touch = ds["t_touch"].to_numpy()
    y = ds["meta_label"].to_numpy(int)
    w = ds["sample_weight"].to_numpy(float)
    X = ds[feature_subset]

    train_mask = (entry_idx < R) & (t_touch < R)  # purge labels that resolve in holdout
    test_mask = entry_idx >= R
    tr = np.where(train_mask)[0]
    te = np.where(test_mask)[0]
    if len(tr) < 100 or len(te) == 0 or len(np.unique(y[tr])) < 2:
        return base

    cut = int(len(tr) * 0.8)
    core, calib = tr[:cut], tr[cut:]
    if len(calib) < 10 or len(np.unique(y[core])) < 2:
        return base

    est = clone(make_estimator(model))
    est.fit(X.iloc[core], y[core], sample_weight=w[core])
    cal = Calibrator(calib_method).fit(proba(est, X.iloc[calib]), y[calib])
    thr = float(np.quantile(cal.transform(proba(est, X.iloc[calib])), threshold_quantile))
    p_test = cal.transform(proba(est, X.iloc[te]))
    gated = te[p_test >= thr]

    if barrier_mode == "structure":
        _tp, _sl = structure_levels(combined, entry_idx, ds["side"].to_numpy(int), a, rr=rr)
        ds = ds.assign(tp_struct=_tp, sl_struct=_sl)
    elif barrier_mode == "event":
        lvl = ev.drop_duplicates("entry_idx").set_index("entry_idx")
        ds = ds.assign(tp_struct=ds["entry_idx"].map(lvl["tp_level"]),
                       sl_struct=ds["entry_idx"].map(lvl["sl_level"]))

    cm = CostModel(costs_cfg, symbol_spec)
    bt = Backtester(combined, cm, contract_size=symbol_spec.contract_size)
    sig = []
    for r in ds.iloc[gated].itertuples():
        ei, side, vol = int(r.entry_idx), int(r.side), av[int(r.entry_idx)]
        if not np.isfinite(vol) or vol <= 0:
            continue
        entry = combined["close"].iloc[ei]
        if barrier_mode in ("structure", "event"):
            tp, sl = getattr(r, "tp_struct", np.nan), getattr(r, "sl_struct", np.nan)
            if not (np.isfinite(tp) and np.isfinite(sl)):
                continue
        else:
            tp = entry + bcfg.tp_atr_mult * vol * side
            sl = entry - bcfg.sl_atr_mult * vol * side
        sig.append({"entry_idx": ei, "side": side, "tp_level": tp, "sl_level": sl,
                    "max_hold_bars": bcfg.max_hold_bars, "lots": 1.0,
                    "breakeven_r": breakeven_r})
    ece = float(expected_calibration_error(y[te], p_test))
    if not sig:
        return {**base, "oos_ece": ece, "threshold": thr}
    res = bt.run(pd.DataFrame(sig))
    st = res.stats
    net_mean = float(st.get("net_mean", 0.0))
    return {
        "n_trades": int(st.get("n_trades", 0)),
        "net_mean": net_mean,
        "net_total": float(st.get("net_total", 0.0)),
        "win_rate": float(st.get("win_rate", float("nan"))),
        "oos_ece": ece,
        "threshold": thr,
        "net_positive": net_mean > 0,
        "calibration_ok": np.isfinite(ece) and ece <= 0.05,
        "spec": f"{timeframe}/{primary}",
    }
