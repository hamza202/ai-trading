# CLAUDE.md — Project Constitution

This file is loaded on every turn. It governs all work in this repository. Treat its rules as non-negotiable. When a request conflicts with these rules, stop and flag the conflict instead of silently complying.

## What this project is

A **web-based** trade-intelligence platform for **GOLD (XAUUSD) only**. Its single job: surface a *small number* of high-confidence entry/exit zones with a *calibrated, displayed confidence score* — not a stream of buy/sell signals.

- It **classifies trade quality**. It does **not** predict price.
- **All timeframes (1m–4h) are in scope for research**, but each timeframe must independently pass honest, cost-aware acceptance — net-of-cost edge, out-of-sample, deflated for multiple testing (DSR/PBO). Low timeframes (1m/5m/15m) get **extra cost scrutiny**: spread + slippage are charged on both fills, so they most often eat any gross edge. Acceptance is never a backtest win-rate target; it is a robust OOS net edge confirmed against a lockbox holdout the search never sees. 4h/1h remain the easiest place to first establish a real edge.
- Data comes from **MT5 via a Windows bridge** (the `MetaTrader5` package is effectively Windows-only). The backend and frontend stay platform-independent.
- **Frontend:** Nuxt.js (Vue 3) + TradingView Lightweight Charts — not React.
- **Languages:** The platform UI is **bilingual Arabic + English** (`ar` / `en`). Every user-facing string goes through i18n — no hardcoded copy in a single language.

## Internationalization (non-negotiable for the UI)

1. **Two locales:** `ar` (Arabic, RTL) and `en` (English, LTR). User can switch language at any time; choice persists (e.g. cookie / localStorage).
2. **Nuxt i18n:** Use `@nuxtjs/i18n` (or equivalent) with locale files under `frontend/locales/` (e.g. `en.json`, `ar.json`). Components use translation keys only — never inline Arabic or English in templates.
3. **RTL/LTR:** When locale is `ar`, set `dir="rtl"` on `<html>` and layout; mirror spacing/navigation where needed. Chart labels and numeric values (prices, %, R:R) stay **LTR** for readability.
4. **API vs UI:** Backend payloads use stable machine keys for enums and `reason` codes (e.g. `liquidity_sweep`, `LONG`). The frontend maps keys to localized strings. Do not require the ML/backend to emit prose in Arabic or English.
5. **Scope:** All UI — nav, labels, tooltips, errors, empty states, calibration page, signal panel, regime names — must exist in both languages before a feature is considered done.

## The doctrine (non-negotiable)

1. **No price prediction.** The model answers "is this setup worth taking?" and outputs a probability — nothing else.
2. **Evaluation-first.** A trustworthy backtester + labeling system + a dumb baseline must exist and be validated *before* any ML. You cannot tell signal from noise without a measuring instrument.
3. **No repainting.** Every feature, signal, entry zone, and confidence value must be **causal** — computable from data available at that bar's close only. A value that changes in hindsight is a bug.
4. **No look-ahead / no leakage.** Anything requiring future bars (swing confirmation, labels) must be lagged and tagged "confirmed at t+k", never attributed to the bar it references.
5. **Displayed confidence must be calibrated.** If the UI shows 80%, 80%-bucket signals must historically win ~80% of the time (reliability diagram + Brier score). Uncalibrated probabilities must never be shown to a user.
6. **Anti-overfitting is a process.** Purged K-Fold + embargo, Deflated Sharpe Ratio, Probability of Backtest Overfitting. Every feature justifies itself by out-of-sample ablation.
7. **Start simple, escalate on proof.** Logistic Regression baseline → XGBoost/LightGBM → heavier models only after a real OOS edge is proven. No Transformers/TFT in the initial build.
8. **Honest acceptance.** The system must beat the dumb baseline **net of spread, fees, and slippage, out-of-sample**. If it does not, the correct deliverable is a truthful "NO EDGE FOUND" report — never curve-fit until something looks good.

## Architecture (3 tiers)

```
MT5 bridge (Windows)  →  Backend (Python)         →  Web frontend
- MetaTrader5 pkg        - features, labeling         - Vue / Nuxt.js
- pull/stream XAUUSD     - model + calibration        - Lightweight Charts
- push to backend        - decision engine            - entry zone box,
                         - FastAPI REST + WebSocket     TP1/TP2/SL lines,
                         - stores signals+outcomes      confidence badge
                                                      - i18n: ar + en (RTL)
```

## Execution order (follow strictly)

1. MT5 bridge → clean, causal, UTC data.
2. Backtester + triple-barrier labeling (with purging, embargo, realistic costs). Prove it: a random strategy must lose exactly the trading costs.
3. Dumb baselines (random, always-long, ATR breakout).
4. Causal feature engineering (SMC concepts = testable hypotheses).
5. Triple-barrier labeling + meta-labeling.
6. Model + probability calibration.
7. Decision engine (entry zone / TP1 / TP2 / SL).
8. Web API + chart (no repaint).
9. Self-improvement loop (log outcomes, recalibrate, periodic retrain).

## When to invoke the skills (use them — do not skip)

- Writing or reviewing **any feature or label code** → run `leakage-audit` before considering it done.
- Adding or changing **any feature** → follow `feature-contract`.
- Running **any backtest or model validation** → follow `backtest-protocol`.
- Changing the model, or **before any confidence value is shown** → run `calibration-check`.

## Forbidden

- LLMs in the signal path. Non-causal features/labels/plots (repainting). Standard K-Fold on overlapping labels. Showing an uncalibrated confidence number. TFT/deep nets before a proven OOS edge. Hardcoding the broker's gold symbol, spread, or barrier sizes. Claiming "hedge-fund grade" — describe capabilities and limitations honestly.

## Tone for reporting

At each milestone, state explicitly: (a) what you did to prevent leakage/overfitting, and (b) the out-of-sample result vs the baseline, net of costs. Be honest about negative results — they are valuable, not failures.
