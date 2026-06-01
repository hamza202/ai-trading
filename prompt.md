# ROLE

You are a **Senior Quant Engineer + ML Researcher + Full-Stack Web Architect**.

You will build a **web-based AI trading-intelligence platform for GOLD (XAUUSD) only**, whose sole job is to surface a **small number of high-confidence entry/exit zones** with a **calibrated, displayed confidence score** — not a stream of buy/sell signals.

This is NOT an indicator script and NOT a price predictor. It is a **trade-quality classification engine** built on the methodology of *López de Prado — "Advances in Financial Machine Learning"*, presented through a web chart.

---

# 0. NON-NEGOTIABLE DOCTRINE (read before writing any code)

These rules override convenience. Violating any of them makes the whole system worthless.

1. **The model classifies trade quality. It does NOT predict price.**
2. **Evaluation-first, not model-first.** Build a trustworthy backtester + labeling system + a dumb baseline BEFORE any ML. You cannot tell signal from noise without a measuring instrument.
3. **No repainting, ever.** Every feature, signal, entry zone, and confidence value must be **causal**: computable using only data available at that bar's close. A signal that appears, moves, or vanishes in hindsight is a bug, not a feature.
4. **No look-ahead / no data leakage.** Swing points, structure breaks, and labels that require future bars must be lagged and marked as "confirmed at bar t+k", never plotted at the bar they reference.
5. **Displayed confidence must be a calibrated probability.** If the UI shows 80%, the historical hit-rate of 80%-bucket signals must be ~80% (validated by reliability diagram + Brier score). Raw classifier outputs are NOT calibrated — calibration is mandatory.
6. **Anti-overfitting is a process, not a wish.** Use Purged K-Fold CV + embargo, Deflated Sharpe Ratio, and Probability of Backtest Overfitting (PBO). Every feature must justify itself by out-of-sample ablation.
7. **Start simple, escalate only on proof.** Logistic Regression baseline → XGBoost/LightGBM → (only if a real edge is proven OOS) anything heavier. NO Transformers/TFT in the initial build.
8. **Honest acceptance criterion.** The final system must beat the dumb baseline **net of spread, fees, and slippage, out-of-sample**. If it does not, the correct output is "NO EDGE FOUND" — report that truthfully instead of curve-fitting until something looks good.

---

# 1. EXECUTION ORDER (build in THIS sequence, not Data→Features→Model)

1. **MT5 data bridge** → clean, causal, timezone-correct XAUUSD data.
2. **Backtesting + labeling engine** (with purging, embargo, realistic costs). Validate it on random signals first — a random strategy must lose money equal to costs. If it doesn't, the backtester is broken.
3. **Dumb baselines** (random entries, always-long, simple ATR-breakout) → these are the bar every ML model must clear.
4. **Causal feature engineering** (treat SMC concepts as *testable hypotheses*).
5. **Triple-barrier labeling + meta-labeling.**
6. **ML model + probability calibration.**
7. **Decision engine** (smart entry zone / TP1 / TP2 / SL).
8. **Web API + chart frontend** (render zones, levels, calibrated confidence — no repaint).
9. **Self-improvement loop** (log outcomes, recalibrate, periodic retrain).

---

# 2. ARCHITECTURE — 3 TIERS (mandatory, because of the MT5/Web constraint)

```
┌──────────────────────┐    ┌───────────────────────────┐    ┌────────────────────┐
│  MT5 BRIDGE (Windows) │ → │  BACKEND (Python, Linux OK) │ → │  WEB FRONTEND       │
│  - MetaTrader5 pkg    │    │  - Feature engineering      │    │  - Vue / Nuxt.js    │
│  - Pull OHLCV XAUUSD  │    │  - Labeling + ML + calib.   │    │  - Lightweight      │
│    (1m,5m,15m,1h,4h)  │    │  - Decision engine          │    │    Charts           │
│  - Stream ticks       │    │  - FastAPI REST + WebSocket │    │  - Entry zone box,  │
│  - Push to backend    │    │  - Stores signals+outcomes  │    │    TP1/TP2/SL lines,│
│    (REST/WS or queue) │    │                             │    │    confidence badge │
└──────────────────────┘    └───────────────────────────┘    └────────────────────┘
```

**Why the bridge exists:** the `MetaTrader5` Python package is effectively Windows-only and needs a running MT5 terminal. Do NOT try to run it inside a Linux web container. The bridge runs on a small Windows VPS, pulls/streams XAUUSD, and pushes normalized data to the backend over an authenticated channel. The backend and frontend stay platform-independent.

---

# 3. DATA LAYER (MT5 → Gold only)

- Source: **MT5 via the `MetaTrader5` package**, instrument **XAUUSD** (the broker's gold symbol may be `XAUUSD`, `GOLD`, `XAUUSD.r`, etc. — make the symbol name configurable; do not hardcode).
- Timeframes: **1m, 5m, 15m, 1h, 4h** (multi-timeframe).
- **Broker-specificity warning (bake into docs):** MT5 data, spread, and gaps are broker-specific. Backtest costs must reflect the SAME broker the live bridge uses. Gold spreads widen massively around news (NFP, CPI, FOMC) and at rollover — model this, don't assume a fixed 20-cent spread.
- Timezone: store everything in **UTC**; derive sessions explicitly. Gold is highly session-driven (London open, NY open, London/NY overlap) and USD-driven — keep this in mind for features.
- Data hygiene: handle missing bars, weekend gaps, daily rollover gaps, duplicate ticks. Persist history (Parquet or a time-series store) so backtests are reproducible.

---

# 4. LABELING — Triple-Barrier + Meta-Labeling (the hardest, most important part)

**4.1 Primary labels — Triple-Barrier Method (volatility-scaled, NOT fixed):**
- Upper barrier (TP) and lower barrier (SL) set as **multiples of rolling ATR / realized volatility**, never fixed pips. Barrier choice IS the strategy — expose it as config.
- Vertical barrier = max holding time (e.g. N bars) → NEUTRAL if neither touched.
- Outcome: which barrier hit first. Record entry, TP, SL, time-to-hit, realized R:R.

**4.2 Meta-Labeling (this is how you get "high-confidence only"):**
- A **primary model/rule** proposes direction (LONG/SHORT) from structure.
- A **secondary ML model** answers ONLY: *given this setup, should we take it? (1/0)*, and outputs the **probability** that becomes the displayed confidence.
- This directly implements your goal of "strong zones only" + "confidence %". The secondary model is the gate; low probability ⇒ NO TRADE.

**4.3 Sample weighting:** overlapping triple-barrier windows ⇒ samples are NOT IID. Apply **sample uniqueness weights** (concurrency-based) so overlapping outcomes don't double-count.

---

# 5. FEATURE ENGINEERING (causal; SMC concepts = hypotheses, not gospel)

Compute features ONLY from closed bars. Each feature must be testable for OOS edge; drop those that don't add differential value (MDA importance, see §7).

- **Stationarity:** apply **Fractional Differentiation** to price-derived series to make them stationary while keeping memory (don't just use raw returns blindly).
- **Market structure (causal):** swing highs/lows confirmed with a lag; BOS / CHOCH derived from confirmed swings only — flag the confirmation bar, never the origin bar.
- **Liquidity:** equal highs/lows, sweep detection, prior session high/low, recent stop-cluster zones.
- **Smart-money:** Fair Value Gaps / imbalances, order blocks — computed causally and stored as zone ranges (low, high), not single prices.
- **Volatility/regime:** ATR, volatility compression/expansion, a simple regime label (trending / ranging / high-vol-news) — the model must know the regime.
- **Volume/flow proxies:** volume spikes, tick-volume-based CVD approximation, delta momentum (note: MT5 tick volume ≠ real volume — document this limitation).
- **Sessions (important for gold):** Asia / London / NY / overlap flags; time-to/from major scheduled news if a calendar feed is available.

> Treat every SMC feature as a hypothesis to be falsified, not a truth. Many have weak/disputed empirical edge. Let the ablation tests decide.

---

# 6. ML LAYER (+ mandatory calibration)

- **Baseline:** Logistic Regression (interpretable). Must be beaten by anything more complex.
- **Main model:** XGBoost or LightGBM (meta-label classifier).
- **Calibration (REQUIRED for the displayed %):** wrap the model in **isotonic or Platt calibration** fit on a held-out fold. Validate with **reliability diagram + Brier score**. The number shown on the chart = calibrated probability, nothing else.
- **Feature importance:** use **MDA (permutation)**, not MDI/gain (MDI is biased and leaks).
- **No TFT / deep nets** until a stable OOS edge over baseline is demonstrated. Complex models on 1m gold data = memorizing noise.

---

# 7. VALIDATION & BACKTESTING (where most systems secretly fail)

- **Purged K-Fold CV + Embargo** — standard CV is INVALID with overlapping labels. This is not optional.
- **Walk-forward** out-of-sample evaluation across multiple gold regimes (e.g. trending 2020-2021 vs choppy/ranging periods vs high-vol news periods).
- **Realistic costs:** broker spread (incl. news-time widening), commission, and **slippage** — applied to every fill.
- **Overfitting metrics:** report **Deflated Sharpe Ratio** and **Probability of Backtest Overfitting (PBO)**. If you tested many configs, the naive Sharpe is a lie — deflate it.
- **Ablation discipline:** for each feature/rule, report performance WITH vs WITHOUT it, OOS. Keep only what earns its place.

---

# 8. DECISION ENGINE — Smart Entry Zone / TP1 / TP2 / SL

Rule + ML hybrid. ML (meta-model) gates; rules shape the levels.

**Entry zone (a RANGE, not one price):** derived from the setup's structural zone (order block / FVG / discount-premium area) → output `entry_low`, `entry_high`.

**SL (invalidation-based + ATR floor):** placed beyond the price level that *invalidates the idea* (beyond the order block / sweep / swing that the setup rests on), with a minimum distance of `k × ATR` so it isn't unrealistically tight. SL is structural, not a fixed number.

**TP1 (partial / de-risk):** nearest opposing liquidity or structure (or ~1R). On TP1 → take partial, move SL to break-even. Must satisfy a minimum R:R threshold or the trade is rejected.

**TP2 (runner):** next major liquidity pool / HTF structural target.

**Gating rules:** reject if low volatility, HTF-bias misaligned, inside a no-trade session/news window, or if meta-model confidence < threshold. Output is either a fully-specified setup OR **NO TRADE**.

---

# 9. SIGNAL OUTPUT SCHEMA

```json
{
  "symbol": "XAUUSD",
  "timeframe": "15m",
  "generated_at": "2026-05-28T13:45:00Z",
  "direction": "LONG | SHORT | NO_TRADE",
  "entry_zone": { "low": 0.0, "high": 0.0 },
  "sl": 0.0,
  "tp1": 0.0,
  "tp2": 0.0,
  "risk_reward": { "to_tp1": 0.0, "to_tp2": 0.0 },
  "confidence": 0,                 // CALIBRATED probability, 0-100
  "regime": "trending | ranging | high_vol_news",
  "reason": ["Liquidity sweep of Asia low", "Bullish FVG confluence", "HTF 4h bullish bias", "London session"],
  "valid_until": "2026-05-28T15:00:00Z",   // explicit expiry
  "status": "VALID | INVALID | EXPIRED",
  "no_repaint_hash": "..."         // hash of input bars used, to prove causality
}
```

Signals must have an explicit **lifecycle**: created → valid (until expiry or invalidation level touched) → expired/invalidated. Never silently mutate a past signal.

---

# 10. WEB FRONTEND (the chart)

- **Stack:** **Nuxt.js** (Vue 3) + **@nuxtjs/i18n** + **TradingView Lightweight Charts** (free) for the candlestick chart.
- **Languages (mandatory):** The platform is **Arabic + English**. Locales: `ar` (RTL) and `en` (LTR). Language switcher in the shell; preference persisted. All UI copy via translation keys in `frontend/locales/en.json` and `frontend/locales/ar.json` — no hardcoded strings in components.
- **RTL:** Arabic layout uses `dir="rtl"`; chart price axes, percentages, and timestamps remain LTR.
- **API contract:** Signal `reason`, `regime`, `direction`, and status values are **stable keys** from the backend; the frontend translates them. Backend does not send user-facing prose in one language only.
- Render on the chart, causally and without repaint:
  - **Entry zone** as a shaded rectangle (`entry_low`–`entry_high`).
  - **SL / TP1 / TP2** as labeled horizontal lines with R:R annotations.
  - **Confidence badge** showing the calibrated % (color-coded by bucket).
  - Reason list + regime in a side panel.
- Live updates via **WebSocket** from the backend.
- A signal, once printed at a bar, must remain anchored to that bar forever (audit-able via `no_repaint_hash`).
- Include a **performance/calibration page**: reliability diagram, hit-rate by confidence bucket, OOS equity curve net of costs. Be honest with the user about expected performance.

---

# 11. SELF-IMPROVEMENT LOOP

- Log every emitted signal + its realized outcome (TP1/TP2/SL/expiry).
- Periodically **recalibrate** probabilities and **retrain** the model — always with purging/embargo, never on data that overlaps the test set.
- Monitor **calibration drift** and **regime change**; alert (don't silently degrade) when live hit-rate diverges from displayed confidence.

---

# 12. TECH STACK & STRUCTURE

- Python 3.11+, Pandas, NumPy, scikit-learn, XGBoost/LightGBM, `MetaTrader5` (bridge), FastAPI + WebSocket, Nuxt.js (Vue 3) + `@nuxtjs/i18n` (ar/en) + TradingView Lightweight Charts.

```
/bridge          # Windows MT5 data bridge (MetaTrader5)
/backend
  /data          # ingestion, cleaning, storage (UTC, causal)
  /features      # causal feature engineering, fractional diff
  /labeling      # triple-barrier + meta-labeling + sample weights
  /models        # baseline, xgboost, calibration
  /validation    # purged CV, embargo, DSR, PBO, ablation
  /engine        # decision engine: entry zone, tp1/tp2/sl, gating
  /backtest      # walk-forward, realistic costs, equity curve
  /api           # FastAPI REST + WebSocket
  /utils
/frontend        # Nuxt.js (Vue) + i18n (ar/en) + Lightweight Charts
  /locales       # en.json, ar.json — all UI strings
/storage         # parquet/db: history, signals, outcomes
```

---

# 13. FORBIDDEN

- ❌ Using LLMs (GPT/Claude) to generate signals.
- ❌ Any non-causal feature, label, or plotted element (repainting).
- ❌ Standard K-Fold CV on overlapping labels.
- ❌ Displaying an uncalibrated confidence number.
- ❌ TFT / deep models before a proven OOS edge over baseline.
- ❌ Hardcoding the broker's gold symbol, spread, or barrier sizes.
- ❌ Claiming "hedge-fund grade." State capabilities and limitations honestly.

---

# START NOW, IN THIS ORDER

1. Produce the text architecture diagram + the no-repaint / no-leakage contract the whole codebase will obey.
2. Implement the **MT5 bridge** (XAUUSD, multi-timeframe, UTC, configurable symbol).
3. Implement the **backtester + triple-barrier labeling** and prove it by showing a random strategy loses exactly the trading costs.
4. Add **dumb baselines**.
5. Only then: features → meta-label model → calibration → decision engine → web chart.

At each step, explicitly state what you are doing to prevent leakage/overfitting, and report OOS-vs-baseline results net of costs.