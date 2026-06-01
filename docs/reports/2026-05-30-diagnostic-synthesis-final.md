# Diagnostic synthesis + the synthesized strategy — the small-sample illusion (FINAL)

**Date:** 2026-05-30 · loss-attribution diagnostic + Rounds 9-11 · ~1750 cumulative trials.

## The diagnostic answered "why do trades lose?" — measured, not guessed

`backend/research/diagnostics.py` (per-trade MFE/MAE, cost/gross ratio, breakeven gap,
regime/session) run across ALL 14 strategies on 5m+15m research data shows:

- **Root cause = no GROSS edge in entries.** Most strategies have ~0 or negative gross
  expectancy *before* costs — a no-signal problem, not a tight-stop problem. Confirmed by
  Round 9: a diagnostic-driven "improvement" of the one marginal strategy (confluence) went
  net-negative OOS — its tiny research-gross was noise.

## Cross-strategy aggregation — where edge concentrates (research data)

| Regime | gross/trade | net/trade |   | Session | gross/trade | net/trade |
|---|---:|---:|---|---|---:|---:|
| high-vol | +33.1 | **+12.5** | | london | +24.7 | **+4.6** |
| ranging | +17.4 | -3.1 | | newyork | +17.0 | -4.0 |
| trending | +10.4 | -10.4 | | asia | +6.6 | -14.3 |

Momentum/breakout entries (wae_squeeze, ema_stoch, breakout, confluence) carry positive
gross; mean-reversion (bb_rsi, rsi_revert, vwap_revert) is negative everywhere.

## The synthesized strategy `synth` — and why it still fails honestly

Built from exactly those learnings: EARLY entry on a TTM-squeeze release confirmed by WAE
momentum, **London session only**, **live volatility only**, momentum-direction side,
mean-reversion excluded by construction.

- **Research data:** synth/15m = 47.5% win, gross +69.7, **net +50.1/trade** — the best
  number in the entire program.
- **Honest gate:** REJECTED — only **567 events** (< the 800 statistical floor). The very
  selectivity that produced the beautiful in-sample number made the sample too small to
  validate; the less-selective synth/5m was net **-28**.

**This is the mechanism behind "75-80% win rate" systems:** filter to the winning conditions
→ tiny sample → gorgeous in-sample stats with no statistical significance → collapses live.
DSR/PBO/min-trade gates exist precisely to refuse this. The system refused it.

## Definitive conclusion (12 rounds, ~1750 trials, 14 strategies, a diagnostic, a synthesis)

There is no robust, net-of-cost, out-of-sample edge in this MT5 OHLCV data — by any single
strategy, any composite, any exit, or the data-driven synthesis of all of them. The honest
deliverable is NO EDGE. The AI is used correctly throughout; the limitation is signal in the
data.

## Genuinely useful, honest takeaways (even without an automated edge)

1. **Discretionary bias (not an automated system):** if trading gold by hand, the data favors
   momentum/breakout entries during the **London session** in **elevated volatility**, and
   strongly disfavors mean-reversion and the **Asia** session. Modest, but real in-sample.
2. **The diagnostic tool** (`scripts/diagnose_strategy.py`, `scripts/diagnose_all.py`) is
   reusable on any future strategy/data to see *why* it wins or loses.
3. The only lever that can introduce new signal is **different data** (order-flow/depth, COT,
   options-implied vol, economic-calendar news→feature) — not more OHLCV indicators.
