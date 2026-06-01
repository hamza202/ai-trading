# Round 4 (new context features) — NO EDGE · comprehensive verdict

**Date:** 2026-05-30 · **Tool:** `scripts/auto_research.py --rounds 4`
**Cumulative trials (R1+R2+R4):** 840 · **Lockbox:** 2024-11-29, still untouched/pristine.

## Round 4: what was tested

180 configs on 4h/1h/15m testing **7 new causal features** (feature-contract + leakage-audit
+ freeze-tested): `ctx_tod_sin/cos` (intraday clock), `ctx_dow_sin/cos` (weekday),
`ctx_range_pos` (range position), `ctx_dist_round_atr` (round-number proximity),
`ctx_htf_rsi` (HTF momentum). Feature sets `lean+ctx` and `full`, raw and at full confluence,
asymmetric barriers, top-15% confidence.

**Hypothesis:** the new context lifts discrimination above the AUC ≈ 0.50 ceiling.

## Result: NO EDGE FOUND (0 of 180 promoted)

- Best purged-CV AUC in the whole round: **0.527** — still below the 0.53 screen, barely above
  random. The new features did **not** lift discrimination meaningfully.
- 8 reached walk-forward; all rejected — notably **4 on PBO ≈ 0.71** (> 0.20 bar). PBO firing
  this high is the overfitting detector working: the apparent in-research "best" config is a
  coin-flip out of sample. The rest: 3 OOS-quartiles-uninformative, 1 edge < cost.

## Comprehensive verdict across 840 trials / 4 rounds

| Round | What | Result |
|---|---|---|
| 1 | 480 configs, 5 strategies × features × barriers × thresholds (4h/1h/15m) | NO EDGE (AUC ≈ 0.50) |
| 2 | 180 causal-filtered hypotheses (regime/session/HTF/vol) | NO EDGE (fold-fragile) |
| 3 | low timeframes | **un-researchable** — 1m/5m have 0 pre-holdout bars (data limit) |
| 4 | 180 configs with 7 new context features | NO EDGE (AUC ≤ 0.527; PBO 0.71) |

**Honest conclusion:** with the available **MT5 OHLCV data** and the hypothesis families tried,
there is **no robust, net-of-cost, out-of-sample edge** in classifying XAUUSD swing-trade quality
on 4h/1h/15m. The discrimination ceiling sits at AUC ≈ 0.50–0.53 across everything tested; PBO ≈
0.71 confirms any in-research winner is overfit. This is the doctrine's honest deliverable — and
exactly why the original "loop until ≤3 losses in 20" target must be refused: forcing it would
manufacture precisely the overfit the PBO/DSR gates just caught.

**The AI is used correctly throughout** (meta-labeling + isotonic calibration, no LLM in the
signal path). The limitation is signal in the data/features, not the model.

## Genuinely remaining levers (none can promise the win-rate target)

1. **Deeper / different data**, not more loops: pull years of 1m/5m (`scripts/pull_low_tf.py`,
   broker-permitting) to make fast frames researchable; or add data the current set lacks
   (true order-flow/tick, COT positioning, options-implied vol, an economic-calendar
   news→feature extractor — allowed only as a feature, never in the signal path).
2. **Accept NO EDGE** on current data as the truthful result and ship the honest research
   tooling + reports rather than a curve-fit strategy on a live account.

Every lever stays inside the doctrine: causal features, calibrated confidence, deflated for
multiple testing, confirmed on a lockbox — or honestly reported as no edge.
