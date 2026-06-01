# Platform Complete — Build Summary & Honest Verdict

**Date:** 2026-05-29 · **Symbol:** `XAUUSD.s` (JustMarkets, live, read-only)

All nine doctrine phases are built, tested, and committed. This summarizes what
exists and the truthful bottom line.

## What was built

1. **Read-only MT5 bridge** → 14.5 years of XAUUSD.s (1h/4h/15m), server→UTC, validated, Parquet.
2. **Backtester + triple-barrier labeling** with realistic per-bar-spread costs; **proven**: a
   random strategy loses exactly the costs (gross t≈0), deliberate leak detected (harness has power).
3. **Dumb baselines**: random (multi-seed), buy&hold (+280k benchmark), ATR breakout (−16.6k net).
4. **28 causal features** (fractional diff, confirmed-swing structure/BOS/CHOCH, liquidity sweeps,
   FVG/order-block zones, regime, volume proxies, sessions) — registered, freeze-tested, scanner-clean.
5. **Meta-labeling**: primary rule proposes direction; triple-barrier says if it won; secondary
   model is the gate. Sample-uniqueness weights.
6. **Model + calibration**: logistic baseline + LightGBM; **Purged K-Fold + embargo**; **isotonic
   calibration** (ECE 0.22→0.02). Honest verdict: **NO EDGE FOUND** (OOS AUC ≈ 0.50).
7. **Decision engine**: range entry zone, structural SL + ATR floor, TP1/TP2, R:R + confidence +
   regime + HTF gating; **no-repaint hash**; output is a fully-specified setup or NO_TRADE.
8. **Web**: FastAPI REST + WebSocket; **Nuxt 3 bilingual (ar/en, RTL)** chart UI with Lightweight
   Charts (entry-zone/SL/TP lines, calibrated confidence badge, reason panel, regime) +
   performance/calibration page that shows the reliability table and the NO-EDGE verdict.
9. **Self-improvement loop**: log every emitted signal + realized outcome; live calibration-drift
   monitor that alerts (never silently degrades) and a retrain/recalibrate path with purging.

## The honest bottom line

- **The instrument is trustworthy.** Backtester proven; features causal (freeze tests pass);
  CV respects overlapping labels (purged + embargo); costs realistic.
- **The displayed confidence is honest.** Calibrated (ECE ≈ 0.02); reliability tracks the diagonal.
- **There is no proven edge yet.** With the current SMC/structure features and primaries, the
  meta-model does not discriminate winners out-of-sample (AUC ≈ 0.50). Per doctrine rule 8, the
  correct deliverable is this **NO EDGE FOUND** report — and the product surfaces it on the
  performance page rather than hiding it. The decision engine therefore returns mostly NO_TRADE.

## Quality gates run

- `leakage-audit` (scanner + manual + freeze test) on all feature/label code — PASS.
- `feature-contract` on all 28 features (registered, documented, ablation status pending→informed
  by the NO-EDGE result).
- `backtest-protocol` on every reported number (engine validation, realistic costs, baselines,
  purged CV). DSR/PBO not needed: no hyperparameter search was performed (no selection bias).
- `calibration-check` before any confidence is displayed — PASS (shippable), with the explicit
  caveat that calibrated ≠ profitable.

## Tests

72+ unit/integration tests green (data, labeling, backtester proof, features incl. freeze,
purged CV, calibration, decision engine incl. no-repaint, API via TestClient, self-improve).

## Where edge might be found next (each ablation-gated, none assumed)

4h swing horizon; regime-conditioned models; cross-asset/DXY context; real volume if available;
alternative primaries; stricter setup filters. Adopt only what beats the baseline OOS, net of costs.
