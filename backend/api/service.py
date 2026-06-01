"""Service layer for the API: candles for the chart, the latest causal signal, and
the calibration/performance payload. Caches the latest signal per timeframe."""

from __future__ import annotations

import numpy as np
import pandas as pd

from backend.backtest.engine import _resolve_breakeven
from backend.data.parquet_store import ParquetStore
from backend.engine.decide import _REGIME_NAME, _location_rejections, _structural_levels, decide
from backend.engine.factors import market_safety
from backend.engine.gating import GateConfig, gate
from backend.engine.honest import breakeven_win_rate, expected_r, session_of
from backend.engine.levels import build_levels
from backend.engine.models import Signal
from backend.features.build import build_features
from backend.labeling.primary import primary_events
from backend.labeling.triple_barrier import BarrierConfig, triple_barrier_labels
from backend.research.event_filters import (
    _PREENTRY_ATR_PERIOD,
    _PREENTRY_LOOKBACK,
    _RSI_LONG_MAX,
    _RSI_SHORT_MIN,
)
from backend.models.artifact import ModelBundle
from backend.utils.config import load_config
from backend.utils.indicators import atr
from backend.utils.settings import get_settings

from .store import SignalStore

# Gate threshold on the CALIBRATED probability (calibration-check Step 3). The latest
# validation still says NO DEPLOYABLE EDGE, so the live surface must be selective:
# show only unusually strong candidates and let geometry/safety gates reject the rest.
GATE_MIN_CONFIDENCE = 60

# Round-19 LLM-loss-review modifications, exposed as a DISPLAY variant ("llm_filtered") so the
# user can SEE which trades they drop and how breakeven changes outcomes. These were tested
# through the full gate (docs/reports/2026-05-31-round19-llm-mods-no-edge.md) and produced NO
# net OOS edge — this is a comparison view, NOT a profit claim. Thresholds match round 19.
_LLM_MAX_PREENTRY_MOVE_ATR = 2.0
_LLM_MAX_ATR_Z = 3.0
_LLM_BREAKEVEN_R = 0.8


def _llm_filter_reasons(row, ei: int, side: int, close_arr, a_pre) -> list[str]:
    """Stable machine codes for which round-19 LLM filters would DROP this trade (empty =
    kept). Causal: reads only the entry-bar features + the prior-10-bar price move. The
    frontend localizes the codes (ar/en)."""
    reasons: list[str] = []
    rsi = float(row.get("mom_rsi", float("nan")))
    if np.isfinite(rsi) and ((side > 0 and rsi >= _RSI_LONG_MAX) or (side < 0 and rsi <= _RSI_SHORT_MIN)):
        reasons.append("rsi_extreme")          # T1
    if ei >= _PREENTRY_LOOKBACK and np.isfinite(a_pre[ei]) and a_pre[ei] > 0:
        pre = (close_arr[ei] - close_arr[ei - _PREENTRY_LOOKBACK]) * side / a_pre[ei]
        if pre > _LLM_MAX_PREENTRY_MOVE_ATR:
            reasons.append("preentry_chase")    # T2
    z = float(row.get("regime_atr_z", float("nan")))
    if int(row.get("regime_code", 0)) == 0 and np.isfinite(z) and z < 0.0:
        reasons.append("dead_range")            # T3
    if np.isfinite(z) and z > _LLM_MAX_ATR_Z:
        reasons.append("high_atr_z")            # A2
    return reasons


def _breakeven_outcome(high, low, ei: int, side: int, tbr, n: int, max_hold: int, intrabar: str):
    """T5: resolve the trade with a stop ratcheted to entry after +0.8R favourable. Returns
    (outcome, exit_price, exit_idx) or (None, None, None) if it cannot be computed (caller
    keeps the baseline outcome). 'breakeven' is a distinct outcome (exit ~ entry)."""
    tp, sl, entry = float(tbr.tp_level), float(tbr.sl_level), float(tbr.entry_price)
    if not (np.isfinite(tp) and np.isfinite(sl)):
        return None, None, None
    scan_end = min(ei + max_hold, n - 1)
    res = _resolve_breakeven(high, low, ei + 1, scan_end, side, tp, sl, entry, _LLM_BREAKEVEN_R, intrabar)
    if res is None:
        return None, None, None  # no touch -> identical to the baseline timeout/vertical
    idx, oc, px, _straddle = res
    return oc, round(float(px), 2), idx


def _apply_variant(trades: list[dict], variant: str) -> list[dict]:
    """``baseline`` -> trades unchanged (each still carries filter_reasons for greying).
    ``llm_filtered`` -> keep only trades the LLM filters pass, and swap in the T5 breakeven
    outcome/exit so the table, chart and stats reflect the modified strategy."""
    if variant != "llm_filtered":
        return trades
    out = []
    for t in trades:
        if not t.get("filter_kept", True):
            continue
        out.append({**t, "outcome": t.get("be_outcome", t["outcome"]),
                    "exit_price": t.get("be_exit_price", t.get("exit_price")),
                    "t_exit": t.get("be_t_exit", t.get("t_exit"))})
    return out


class AnalysisService:
    def __init__(self, primary_kind: str = "confluence_ha"):
        self.cfg, self.syms = load_config()
        self.settings = get_settings()
        self.spec = self.syms.get()
        self.store = ParquetStore(self.cfg.storage.root)
        self.sig_store = SignalStore(self.cfg.storage.root)
        self.primary_kind = primary_kind
        self.bundle: ModelBundle | None = None
        try:
            self.bundle = ModelBundle.load(self.settings.model_dir)
        except Exception:
            self.bundle = None
        self._sig_cache: dict[str, Signal] = {}
        self._last_logged: dict[str, str] = {}
        # Historical-trades cache per timeframe, keyed by the latest bar time so it
        # recomputes only when a new bar closes (the scan is causal and immutable).
        self._trades_cache: dict[str, tuple[str, list[dict]]] = {}

    def _conf_gate(self) -> int:
        """The confidence threshold for 'taken'. Only enforce the calibrated-probability
        gate when a model with a PROVEN edge is loaded; with the current no-edge model the
        confidence is not actionable, so 'taken' falls back to the strategy's geometry/
        safety gates (R:R, regime, HTF, location) — otherwise the 'taken' view is empty."""
        if self.bundle is None:
            return 0
        if str(self.bundle.metadata.get("verdict", "")).upper().startswith("EDGE"):
            return GATE_MIN_CONFIDENCE
        return 0

    # -- candles ------------------------------------------------------------- #
    def candles(self, timeframe: str, limit: int = 500, before: int | None = None) -> list[dict]:
        """Return up to ``limit`` candles. When ``before`` (epoch seconds) is given,
        return the most recent ``limit`` bars STRICTLY OLDER than it — the cursor
        the chart uses to lazy-load history as the user pans into the past."""
        df = self.store.read(self.spec.name, timeframe)
        if before is not None:
            before_ts = pd.Timestamp(int(before), unit="s", tz="UTC")
            df = df[pd.to_datetime(df["time_utc"], utc=True) < before_ts]
        df = df.tail(limit)
        # Resolution-safe epoch seconds (frames may be ns or us internally).
        epoch = pd.Timestamp("1970-01-01", tz="UTC")
        t = (pd.to_datetime(df["time_utc"], utc=True) - epoch) // pd.Timedelta(seconds=1)
        return [
            {"time": int(ts), "open": float(o), "high": float(h), "low": float(low), "close": float(c)}
            for ts, o, h, low, c in zip(
                t, df["open"], df["high"], df["low"], df["close"], strict=True
            )
        ]

    # -- historical trades (chart overlay) ----------------------------------- #
    def trades(self, timeframe: str, limit: int = 10, mode: str = "all",
               variant: str = "baseline") -> list[dict]:
        """Last ``limit`` strategy trades for the chart overlay.

        ``mode='all'`` returns every primary setup; ``mode='taken'`` only those that
        passed the confidence gate (what the system would actually trade). ``variant``:
        'baseline' = the strategy as-is (each trade still carries ``filter_reasons`` so the
        UI can grey the ones the LLM filters would drop); 'llm_filtered' = apply the round-19
        LLM modifications (drop filtered trades + use the T5 breakeven outcome). Each trade
        is fully causal — the entry decision uses only bars up to its own close — and its
        win/loss outcome is the triple-barrier result, stamped at the touch bar (an
        unresolved trade at the data edge is reported as ``open``, never a win)."""
        bars = self.store.read(self.spec.name, timeframe).reset_index(drop=True)
        if len(bars) < 50:
            return []
        last_time = str(bars["time_utc"].iloc[-1])
        cached = self._trades_cache.get(timeframe)
        if cached and cached[0] == last_time:
            all_trades = cached[1]
        else:
            all_trades = self._compute_trades(bars, timeframe)
            self._trades_cache[timeframe] = (last_time, all_trades)
        sel = [t for t in all_trades if t["taken"]] if mode == "taken" else all_trades
        sel = _apply_variant(sel, variant)
        return sel[-max(1, limit):]

    def _compute_trades(self, bars: pd.DataFrame, timeframe: str) -> list[dict]:
        feats = build_features(bars, atr_lookback=self.cfg.labeling.vol.lookback, timeframe=timeframe)
        a = atr(bars, self.cfg.labeling.vol.lookback).to_numpy(float)
        # arrays for the LLM-filter annotation (T1/T2/T3/A2) + T5 breakeven outcome
        high = bars["high"].to_numpy(float)
        low = bars["low"].to_numpy(float)
        close_arr = bars["close"].to_numpy(float)
        a_pre = atr(bars, _PREENTRY_ATR_PERIOD).to_numpy(float)  # T2 normaliser (matches the gate)
        n_bars = len(bars)
        intrabar = self.cfg.backtest.intrabar_fill
        max_hold = self.cfg.labeling.barriers.max_hold_bars
        ev = primary_events(bars, feats, self.primary_kind)
        if ev.empty:
            return []
        idxs = ev["entry_idx"].to_numpy(int)
        sides = ev["side"].to_numpy(int)
        try:
            conf_all = (
                (self.bundle.predict_confidence(feats.iloc[idxs]) * 100).round().astype(int)
                if self.bundle is not None
                else np.zeros(len(idxs), dtype=int)
            )
        except Exception:
            conf_all = np.zeros(len(idxs), dtype=int)
        bcfg = BarrierConfig(
            tp_atr_mult=self.cfg.labeling.barriers.tp_atr_mult,
            sl_atr_mult=self.cfg.labeling.barriers.sl_atr_mult,
            max_hold_bars=self.cfg.labeling.barriers.max_hold_bars,
            intrabar=self.cfg.backtest.intrabar_fill,
        )
        tb = triple_barrier_labels(
            bars, idxs, sides, bcfg,
            atr_lookback=self.cfg.labeling.vol.lookback, atr_series=pd.Series(a),
        )
        tb_by_ei = {int(r.entry_idx): r for r in tb.itertuples()}
        # The engine gate is tuned for the model pipeline (it blocks high-vol, requires HTF
        # alignment, and imposes RSI-location zones — all of which a self-contained momentum
        # strategy like `synth` deliberately trades through). When no PROVEN-edge model is
        # loaded, relax those model-specific filters so "taken" reflects the strategy's own
        # trades, keeping only a sane R:R floor + hard market-safety. Location filters are
        # skipped in that mode too.
        has_edge = self._conf_gate() > 0
        gate_cfg = (GateConfig(min_confidence=GATE_MIN_CONFIDENCE) if has_edge
                    else GateConfig(min_confidence=0, block_high_vol_news=False,
                                    require_htf_align=False))
        epoch = pd.Timestamp("1970-01-01", tz="UTC")
        to_s = lambda ts: int((pd.Timestamp(ts) - epoch) // pd.Timedelta(seconds=1))  # noqa: E731

        out: list[dict] = []
        for k in range(len(idxs)):
            ei = int(idxs[k])
            side = int(sides[k])
            vol = a[ei]
            if not (vol and vol == vol and vol > 0):  # NaN/0 guard
                continue
            row = feats.iloc[ei]
            close = float(bars["close"].iloc[ei])
            targets, structural_stop = _structural_levels(row, close, vol, side)
            lv = build_levels(
                side=side, close=close, atr=vol,
                sl_atr_mult=self.cfg.labeling.barriers.sl_atr_mult,
                tp_atr_mult=self.cfg.labeling.barriers.tp_atr_mult,
                structural_targets=targets, structural_stop=structural_stop,
                min_rr_floor=gate_cfg.min_rr_tp1,
            )
            conf = int(conf_all[k])
            rejects = gate(
                confidence=conf, rr_tp1=lv.rr_safe_tp1, regime_code=int(row.get("regime_code", 0)),
                trend_dir=float(row.get("htf_trend_dir", 0)), side=side, cfg=gate_cfg,
                market_safety=market_safety(row),
            )
            if has_edge:
                stop_distance_atr = abs(lv.entry_safe - lv.sl) / vol
                rejects.extend(_location_rejections(row, side, stop_distance_atr, gate_cfg))
            tbr = tb_by_ei.get(ei)
            if tbr is None or bool(getattr(tbr, "right_censored", False)):
                outcome, t_exit, exit_price = "open", None, None
            else:
                outcome = tbr.outcome  # "tp" | "sl" | "vertical"
                t_exit, exit_price = to_s(tbr.t_touch), round(float(tbr.exit_price), 2)
            # LLM-loss-review annotation: which T1/T2/T3/A2 filters would DROP this trade,
            # and how a T5 breakeven (stop->entry at +0.8R) would change its outcome. Display
            # only — these failed the gate (no OOS edge); this just makes the impact visible.
            filter_reasons = _llm_filter_reasons(row, ei, side, close_arr, a_pre)
            be_outcome, be_exit_price, be_t_exit = outcome, exit_price, t_exit
            if outcome != "open":
                boc, bpx, bidx = _breakeven_outcome(high, low, ei, side, tbr, n_bars,
                                                    max_hold, intrabar)
                if boc is not None:
                    be_outcome, be_exit_price = boc, bpx
                    if bidx is not None:
                        be_t_exit = to_s(bars["time_utc"].iloc[bidx])
            out.append({
                "t_entry": to_s(bars["time_utc"].iloc[ei]),
                "t_exit": t_exit,
                "side": side,
                "direction": "LONG" if side > 0 else "SHORT",
                "entry": round(close, 2),
                "entry_zone": {"low": round(lv.entry_low, 2), "high": round(lv.entry_high, 2)},
                "entry_safe": round(lv.entry_safe, 2),
                "entry_aggressive": round(lv.entry_aggressive, 2),
                "sl": round(lv.sl, 2),
                "tp1": round(lv.tp1, 2),
                "tp2": round(lv.tp2, 2),
                "tp3": round(lv.tp3, 2),
                "rr_tp1": round(lv.rr_tp1, 2),
                "rr_tp2": round(lv.rr_tp2, 2),
                "rr_tp3": round(lv.rr_tp3, 2),
                "rr_tp1_safe": round(lv.rr_safe_tp1, 2),
                "confidence": conf,
                # Honest decision-support (display-only): the breakeven hurdle the R:R
                # requires, the model-implied E[R], the active session, and the machine
                # reason codes (incl. why a setup was NOT taken) the frontend localizes.
                "breakeven_win_rate": (round(bwr, 4) if (bwr := breakeven_win_rate(lv.rr_safe_tp1)) is not None else None),
                "expected_r": (round(er, 3) if (er := expected_r(conf, lv.rr_safe_tp1)) is not None else None),
                "session": session_of(row),
                "regime": _REGIME_NAME.get(int(row.get("regime_code", 0)), "ranging"),
                "reasons": rejects,
                "taken": not rejects,
                "outcome": outcome,
                "exit_price": exit_price,
                # LLM-filter / breakeven annotation (display variant)
                "filter_reasons": filter_reasons,
                "filter_kept": not filter_reasons,
                "be_outcome": be_outcome,
                "be_exit_price": be_exit_price,
                "be_t_exit": be_t_exit,
            })
        return out

    # -- backtest summary (Replay page) -------------------------------------- #
    def backtest_summary(self, timeframe: str, mode: str = "taken", limit: int = 5000,
                         variant: str = "baseline") -> dict:
        """Aggregate the causal historical trade scan into honest stats + an equity
        curve in R-multiples. R per trade = side*(exit-entry)/|entry-sl| from the
        triple-barrier outcome (GROSS of costs — the cost-aware OOS edge test lives on
        the Performance page). Open trades are excluded from realized stats. ``variant``
        'llm_filtered' applies the round-19 LLM modifications so the user can compare."""
        bars = self.store.read(self.spec.name, timeframe).reset_index(drop=True)
        if len(bars) < 50:
            return {"timeframe": timeframe, "mode": mode, "variant": variant, "n_trades": 0, "equity": []}
        last_time = str(bars["time_utc"].iloc[-1])
        cached = self._trades_cache.get(timeframe)
        all_trades = cached[1] if (cached and cached[0] == last_time) else self._compute_trades(bars, timeframe)
        self._trades_cache[timeframe] = (last_time, all_trades)

        sel = [t for t in all_trades if t["taken"]] if mode == "taken" else all_trades
        sel = _apply_variant(sel, variant)
        sel = sel[-limit:]
        wins = losses = opens = 0
        rr_sum = 0.0
        equity: list[dict] = []
        cum = 0.0
        rmults: list[float] = []
        for t in sel:
            if t["outcome"] == "open" or t.get("exit_price") is None:
                opens += 1
                continue
            risk = abs(t["entry"] - t["sl"])
            r = (t["side"] * (t["exit_price"] - t["entry"]) / risk) if risk > 0 else 0.0
            rmults.append(r)
            cum += r
            equity.append({"t": t["t_exit"] or t["t_entry"], "r": round(cum, 3)})
            if t["outcome"] == "tp":
                wins += 1
            elif t["outcome"] == "sl":
                losses += 1
            else:  # vertical/timeout: count by sign
                wins += 1 if r > 0 else 0
                losses += 1 if r <= 0 else 0
            rr_sum += t.get("rr_tp2", 0.0) or 0.0
        n_closed = len(rmults)
        return {
            "timeframe": timeframe, "mode": mode, "variant": variant,
            "n_trades": len(sel), "n_closed": n_closed,
            "wins": wins, "losses": losses, "open": opens,
            "win_rate": round(wins / n_closed, 4) if n_closed else None,
            "avg_rr": round(rr_sum / n_closed, 3) if n_closed else None,
            "expectancy_r": round(sum(rmults) / n_closed, 4) if n_closed else None,
            "net_total_r": round(sum(rmults), 3) if n_closed else 0.0,
            "equity": equity,
        }

    # -- latest signal ------------------------------------------------------- #
    def latest_signal(self, timeframe: str, *, refresh: bool = False) -> Signal:
        if not refresh and timeframe in self._sig_cache:
            return self._sig_cache[timeframe]
        bars = self.store.read(self.spec.name, timeframe)
        gate_cfg = GateConfig(min_confidence=self._conf_gate())
        sig = decide(
            bars, self.bundle, self.spec.name, timeframe=timeframe,
            primary_kind=self.primary_kind, gate_cfg=gate_cfg,
            atr_lookback=self.cfg.labeling.vol.lookback,
            sl_atr_mult=self.cfg.labeling.barriers.sl_atr_mult,
            tp_atr_mult=self.cfg.labeling.barriers.tp_atr_mult,
        )
        self._sig_cache[timeframe] = sig
        # Persist actionable signals once per bar (deduped by hash) so the
        # self-improvement loop has outcomes to resolve.
        if sig.direction != "NO_TRADE" and self._last_logged.get(timeframe) != sig.no_repaint_hash:
            self.sig_store.append_signal(sig)
            self._last_logged[timeframe] = sig.no_repaint_hash
        return sig

    @staticmethod
    def _verdict_key(verdict: str | None) -> str:
        """Map the engine's prose verdict to a STABLE key the frontend localizes."""
        v = (verdict or "").upper()
        if v.startswith("NO EDGE"):
            return "no_edge"
        if v.startswith("EDGE"):
            return "edge"
        if v.startswith("INCONCLUSIVE"):
            return "inconclusive"
        return "no_model"

    # -- performance / calibration ------------------------------------------ #
    def performance(self) -> dict:
        if self.bundle is None:
            # Stable keys only; the frontend localizes (no English prose on the wire).
            return {"model_present": False, "verdict_key": "no_model", "disclaimer_key": "no_model"}
        m = self.bundle.metadata
        return {
            "model_present": True,
            "verdict_key": self._verdict_key(m.get("verdict")),
            "verdict_detail": m.get("verdict"),  # raw, for debugging only
            "disclaimer_key": "no_proven_edge",
            "n_events": m.get("n_events"),
            "win_base_rate": m.get("win_base_rate"),
            "purged_cv": m.get("purged_cv"),
            "calibration": {
                "brier_raw": m.get("test_raw", {}).get("brier"),
                "brier_calibrated": m.get("test_calibrated", {}).get("brier"),
                "ece_raw": m.get("test_raw", {}).get("ece"),
                "ece_calibrated": m.get("test_calibrated", {}).get("ece"),
                "auc": m.get("test_calibrated", {}).get("auc"),
                "reliability": m.get("test_calibrated", {}).get("reliability", []),
            },
            "edge": m.get("edge"),
        }
