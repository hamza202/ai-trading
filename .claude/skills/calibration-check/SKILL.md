---
name: calibration-check
description: Verify and enforce probability calibration before any confidence number is computed, stored, or displayed to a user in this trading system. Use this skill WHENEVER the model is trained or retrained, the feature set or threshold changes, or you are about to surface a confidence score / probability on the chart, in the API response, or in any report. The displayed confidence is a promise to the user — an uncalibrated number is a lie. Trigger this before shipping any confidence value and as part of every retrain in the self-improvement loop.
---

# Calibration Check

This enforces `CLAUDE.md` rule 5. The platform's whole value proposition is an honest confidence number. A model can be accurate yet badly calibrated (says 90% when it wins 60%). Calibration is mandatory, not optional, and is re-checked on every model change.

## The promise

> If the UI shows 80%, then across history, signals in the 80% bucket must win close to 80% of the time.

Raw classifier outputs (especially boosted trees) are NOT calibrated probabilities. They must be transformed and validated before display.

## Step 1 — Calibrate on a held-out fold

- Fit the calibrator on data the base model did NOT train on (a dedicated calibration fold or CV-based calibration), never on the training data and never on the test set used for the final verdict.
- Use **isotonic regression** (more flexible, needs enough samples) or **Platt scaling / sigmoid** (smoother, better for small samples). Pick based on sample size and document the choice.
- The number shown anywhere = the calibrated probability from the meta-model. No other source of "confidence".

## Step 2 — Validate calibration quality (out-of-sample)

Compute on the held-out/OOS set and include in the report:
- **Reliability diagram** (predicted probability vs observed frequency, binned). It should track the diagonal.
- **Brier score** (lower is better) and, if useful, a Brier skill score vs the base rate.
- **Expected Calibration Error (ECE)** across buckets.
- **Per-bucket hit rate table**: for each confidence band (e.g. 50–60, 60–70, …), show predicted vs realized win rate and the sample count. Sparse buckets are not trustworthy.

If the reliability curve is far from the diagonal, the confidence is not shippable — recalibrate or widen buckets, and never display the raw number in the meantime.

## Step 3 — Derive the gating threshold from calibrated probabilities

- The "trade / no trade" threshold (e.g. only act on ≥70%) is chosen on calibrated probabilities, evaluated OOS via `backtest-protocol`, accounting for costs. Document why the threshold is where it is.
- Below threshold ⇒ NO TRADE, regardless of how nice the setup looks.

## Step 4 — Monitor drift in the self-improvement loop

- Log every emitted confidence and its realized outcome.
- Periodically recompute the reliability diagram on recent live signals. If live hit-rate diverges from displayed confidence (calibration drift / regime change), **alert** and recalibrate — never let it silently degrade.
- Recalibration and retraining always respect purging/embargo (`backtest-protocol`); never recalibrate on data overlapping the validation set.

## Gate

Do not store or display any confidence value, and do not enable the gating threshold, until Step 2 passes on out-of-sample data. Output a short calibration report: method used, Brier/ECE, the reliability diagram reference, the per-bucket table, and an explicit PASS / NOT-SHIPPABLE verdict.
