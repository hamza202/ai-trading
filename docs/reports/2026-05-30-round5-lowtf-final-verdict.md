# Round 5 (low-timeframe, deep data) — NO EDGE · final comprehensive verdict

**Date:** 2026-05-30 · **Tool:** `scripts/auto_research.py --rounds 5 --holdout-months 6 --root storage/research_lowtf`
**Total trials across the whole program:** 840 (4h/1h/15m) + 216 (low-tf) = **1056**.

## What changed for this round

- **Deep data pulled** via `scripts/pull_low_tf.py` (new `bridge.fetch_range`, paginated by date):
  15m → **4 years** (2022→2026, 100k bars); 5m → **17 months** (100k bars). 1m → only **3.5
  months** (JustMarkets caps 1m history at ~100k bars) — too little to research, period.
- **New strategy:** `rsi_revert` (mean-reversion on RSI extremes) added to the 5 existing primaries.
- **New features:** `lean+ctx` (cyclical clock, range position, round-number, HTF RSI).
- **Right-sized holdout:** 6 months (split 2025-11-29) on a separate lockbox, so 5m/15m are
  researchable; the pristine 4h/1h research lockbox is untouched.

## Result: NO EDGE FOUND (0 of 216 promoted)

- **196** rejected at Stage A (1m: "too few events" — its history is all post-split; 5m/15m:
  AUC ≈ 0.51–0.52 or ECE > 0.05).
- **20** reached walk-forward; all rejected. Dominant reason now: **net/trade ≤ 0 OOS (12)** —
  the gated trades are outright money-losing out of sample. Plus 4 edge < cost, 2 fold-fragile,
  1 quartiles-uninformative, 1 DSR.
- The low-tf lockbox was never reached.

## The win-rate point, demonstrated

Several Stage-B configs passed the cheap in-sample screen yet lost money out of sample. A high
in-sample hit rate did not survive costs OOS. This is the concrete proof of why a raw win-rate
target (75%, or "≤3 losses in 20") is the wrong objective: it is trivially gameable in-sample and
says nothing about net profitability. The gate measures the right thing (net-of-cost OOS edge) and
it says: there is none.

## Final verdict (1056 trials, every researchable timeframe, 6 strategies, 2 feature generations)

**There is no robust, net-of-cost, out-of-sample edge in classifying XAUUSD trade quality from
MT5 OHLCV data** — on 4h, 1h, 15m, or 5m. The discrimination ceiling is AUC ≈ 0.50–0.53
everywhere; whenever a config looked promising in-sample, costs and/or OOS instability killed it,
and PBO/DSR caught the rest. **The AI is used correctly** (meta-labeling + isotonic calibration, no
LLM in the signal path). The missing ingredient is signal in the data, not modelling.

This is the doctrine's honest deliverable. Trading these signals with real money is not justified.

## The only genuine path left: different DATA (not more loops)

OHLCV-derived features are exhausted. Edge, if it exists, needs inputs this data lacks — each still
passing feature-contract + leakage-audit, none in the signal path as an LLM:
- true tick/order-flow & depth, COT positioning, options-implied vol / risk-reversals,
  an economic-calendar news→feature extractor.
- a broker/data vendor that serves years of true 1m/5m for genuine fast-timeframe research.

Absent new data, the correct, honest outcome is: **NO EDGE FOUND** — and not trading on noise.
