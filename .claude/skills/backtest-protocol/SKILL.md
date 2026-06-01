---
name: backtest-protocol
description: Enforce the mandatory validation protocol for any backtest or model evaluation in this trading system — purged cross-validation with embargo, walk-forward, realistic gold/MT5 costs, baseline comparison, and overfitting metrics (Deflated Sharpe, PBO). Use this skill WHENEVER running a backtest, evaluating or comparing models, tuning hyperparameters or thresholds, or reporting any performance number (win rate, Sharpe, returns, equity curve). Do not report a single performance figure without going through this protocol — naive backtests overstate performance and are the main way this project can fool itself. Trigger it before showing any result that could influence a go/no-go decision.
---

# Backtest Protocol

This enforces `CLAUDE.md` rules 2, 6, and 8. A backtest number that skips this protocol is misinformation. No performance figure leaves the lab without passing here.

## Step 0 — Validate the backtester itself FIRST

Before trusting any strategy result, prove the engine is honest:
- Run a **random-entry strategy** through the full pipeline (same costs, same execution model). It must lose money approximately equal to total trading costs. If a random strategy is profitable, the backtester has a leak or an optimistic fill model — fix that before anything else.
- Run an **always-long** and an **always-flat** strategy as reference points.

## Step 1 — Cross-validation that respects overlapping labels

Triple-barrier labels overlap in time, so samples are NOT IID. Standard K-Fold / `cross_val_score` / shuffled splits are INVALID here.

- Use **Purged K-Fold + embargo**: purge training samples whose label window overlaps any test sample, then embargo a buffer of bars after each test fold.
- Apply **sample-uniqueness weights** (concurrency-based) so overlapping outcomes don't double-count.
- Any scaler/encoder/selector is fit inside the fold (use a `Pipeline`), never on the full set.

## Step 2 — Walk-forward, out-of-sample, across regimes

- Evaluate walk-forward: train on past, test on the immediately following unseen window, roll forward.
- Report results **separately per market regime** (trending vs ranging vs high-vol/news). A model that only works in one regime must be reported as such, not averaged into a flattering single number.
- The final headline number is OUT-OF-SAMPLE only. In-sample numbers are for diagnostics, never for the verdict.

## Step 3 — Realistic costs (gold/MT5 specific)

Every simulated fill must subtract:
- **Spread** using the same broker the live bridge uses, including widening around scheduled news (NFP, CPI, FOMC) and at rollover. No fixed-spread assumption.
- **Commission** per the broker.
- **Slippage** model (not zero), worse in fast/illiquid conditions.
Entries/exits fill at realistic prices (e.g. next-bar open or modeled within the bar), never at the convenient close that the signal saw.

## Step 4 — Compare to the baseline (rule 8)

Report the strategy **against the dumb baselines** from Step 0, net of costs, out-of-sample. "Profitable" is not the bar; "beats the baseline after costs OOS" is. If it does not clear the baseline, the honest deliverable is a "NO EDGE FOUND" report.

## Step 5 — Overfitting metrics (rule 6)

If many configurations / features / thresholds were tried, the best naive Sharpe is selection bias. Report:
- **Deflated Sharpe Ratio (DSR)** — adjusts for the number of trials and non-normal returns.
- **Probability of Backtest Overfitting (PBO)** — via combinatorially-symmetric cross-validation, the chance the selected config is in-sample-best but out-of-sample-mediocre.
- **Ablation**: performance with vs without each feature/rule, OOS. Keep only what earns its place.

## Step 6 — Report template

Produce a report containing:
1. Backtester sanity result (random strategy ≈ −costs). 
2. CV method (purged k, embargo size, weighting) and why.
3. Cost assumptions (spread/commission/slippage), explicitly.
4. OOS metrics overall and per regime: trade count, win rate, avg R, profit factor, max drawdown, Sharpe.
5. Calibrated-confidence performance: hit rate per confidence bucket (ties to `calibration-check`).
6. DSR, PBO, ablation table.
7. Baseline comparison and an explicit verdict: EDGE / NO EDGE / INCONCLUSIVE.

Be honest. A clean "NO EDGE" is a successful, valuable result — it stopped you from trading noise.
