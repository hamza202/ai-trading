# Round 6 — user scalping strategies + dynamic structure SL — NO EDGE (definitive)

**Date:** 2026-05-30 · `scripts/auto_research.py --rounds 6 --holdout-months 6 --root storage/research_lowtf`

## What was tested (exactly as requested)

Six scalping strategies, implemented causally and run through the honest gate on 15m/5m/1m:

| strategy | rule (causal) |
|---|---|
| `ema_stoch` | EMA200 trend + StochRSI crossing out of an extreme |
| `bb_rsi` | Bollinger-band touch + RSI extreme (range mean-reversion) |
| `liq_grab` | liquidity sweep + confirming micro break-of-structure |
| `ob_fvg` | break of structure + retest into an order block on a fair-value gap |
| `confluence` | weighted 5-condition score (Trend .25 / Liquidity .25 / BOS .20 / FVG .15 / Volume .15), fire ≥ 0.85 |
| `rsi_revert` | mean-reversion on RSI extremes |

**Dynamic structure stop (the explicit request):** SL placed behind the recent swing (lowest
low / highest high of the trailing window) minus an ATR buffer; target = RR × risk (RR ∈ {2, 3}).
It moves with structure and volatility per trade — not a fixed ATR multiple. Labels and the
backtest use the identical per-event levels, so the simulation is consistent. Raw and full-
confluence-filtered variants. 72 configs.

## Result: NO EDGE FOUND (0 of 72 promoted)

- 64 rejected at Stage A (AUC ≈ 0.51–0.52 / ECE / too few events on 1m).
- 8 reached walk-forward; all rejected: **4 net/trade ≤ 0 OOS**, 4 OOS-confidence-uninformative.
- Illustrative: `confluence` on 5m with a 2:1 structure stop ran at **41% win rate but
  net/trade = −52.6** (round-trip cost ≈ 24/trade). `bb_rsi` 15m: net −10 OOS. A respectable hit
  rate that still loses money — the precise reason a win-rate target is the wrong objective.

## Cumulative program total: ~1344 trials, every researchable timeframe, every strategy, both SL styles

| dimension | covered |
|---|---|
| strategies | breakout, trend, bos, sweep, pullback, ema_stoch, bb_rsi, liq_grab, ob_fvg, confluence, rsi_revert |
| exits | fixed ATR barriers (asymmetric RR) AND dynamic structure stops (RR 2/3) |
| timeframes | 4h, 1h, 15m, 5m (1m un-researchable: broker caps 1m at ~3.5 months) |
| features | original 54 + 7 new context features; multiple subsets |
| filters | regime / session / HTF-confluence / volatility |
| overfitting guards | purged CV, walk-forward, DSR ≥ 0.95, PBO ≤ 0.20, untouched lockbox |

**Definitive verdict:** there is **no robust, net-of-cost, out-of-sample edge** for XAUUSD
trade-quality classification on MT5 OHLCV data — not on any timeframe, strategy, exit style, or
feature set tried. Whenever a config showed a decent in-sample win rate, costs and OOS instability
turned it net-negative, and the deflation gates caught the rest. **The AI is used correctly**
(meta-labeling + isotonic calibration, no LLM in the signal path). The missing ingredient is
signal in the data — and the win-rate target (75%, ≤3 losses in 20) is not achievable honestly
from this data without manufacturing the exact overfit the system is built to refuse.

## The honest path forward (unchanged, now conclusive)

OHLCV-derived features and the standard SMC/oscillator strategy zoo are exhausted. The only
genuine levers are **different DATA** (true tick/order-flow & depth, COT positioning, options-
implied vol, an economic-calendar news→feature extractor) or a **data vendor** serving years of
true 1m/5m — each still passing feature-contract + leakage-audit, none as an LLM in the signal
path. Absent that, the correct deliverable is the honest one: **NO EDGE FOUND — do not trade these
signals with real money.**
