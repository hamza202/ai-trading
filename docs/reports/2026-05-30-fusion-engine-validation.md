# Fusion Engine — Honest Validation Report (2026-05-30)

Covers the Thaal-style fusion plan: Phase 0 (geometry), Phases 1–2 (20 fusion
features + true MTF), Phase 3 (retrain), Phase 5 (acceptance). Reported per the
constitution: (a) leakage/overfit safeguards, (b) OOS result vs baseline net of costs.

## Data provenance (honest)

The native MT5 bridge is Windows-only and the local store held only **15m** XAUUSD.s
(50,075 bars, 2024-04-16 → 2026-05-29). The swing horizons were derived by aggregating
15m → **1h** (12,532 bars) and **4h** (3,383 bars), standard `label/closed='left'`
(`time_utc` = bar open time). These are **not native broker 1h/4h pulls**; spread is the
mean recorded 15m spread per window. Conclusions below are conditioned on this.

## Leakage / overfit safeguards applied

- Heuristic scanner on `backend/features` → no patterns flagged.
- Freeze (no-repaint) test on every one of the 22 new feature columns + at the
  `build_features` level (truncated vs full series identical on overlapping bars).
- Confirmation lag enforced for all swing-derived features (HH/HL, RSI divergence,
  equal highs/lows, fake-breakout) and for MTF (right-closed resample + backward
  as-of merge → an HTF bar is invisible to LTF bars until it closes).
- `liq_fake_breakout` deliberately EXCLUDES forward "no follow-through" (non-causal).
- Model: purged K-Fold + embargo for OOS discrimination; time-split
  train/calibrate/test with embargo gaps; isotonic calibration fit on the calib fold
  only; edge measured on the held-out test window net of spread+slippage.

## Result — 1h (breakout primary, LightGBM + isotonic)

| metric | value | note |
|---|---|---|
| OOS test AUC | **0.566** | up from ~0.50 in the prior phase-6 NO-EDGE report |
| Brier raw → calibrated | 0.250 → **0.184** | calibration helps |
| ECE raw → calibrated | 0.241 → **0.080** | displayed confidence ~honest after isotonic |
| Confidence quartiles | **non-monotonic** | Q4 +467/trade but Q3 −410, Q1 −468 (n≈82) |
| **Verdict** | **NO EDGE FOUND** | gating does not beat baseline net of costs OOS |

**4h:** only 246 primary events (< 500 minimum) → insufficient to train honestly.
1h is the only validatable horizon with current data.

## Grouped OOS ablation (does each engine earn its place?)

Purged-CV AUC per configuration (1h). `full_minus_X` delta < 0 ⇒ dropping X *hurts*.

| config | #feat | CV AUC | Δ vs full |
|---|---|---|---|
| **legacy_only (28)** | 28 | **0.5319** | (best) |
| full (50) | 50 | 0.5207 | — |
| full_minus_price_action | 45 | 0.5337 | **+0.0130** (PA hurts) |
| full_minus_volatility | 48 | 0.5235 | +0.0028 (hurts) |
| full_minus_trend | 44 | 0.5230 | +0.0023 (hurts) |
| full_minus_mtf | 48 | 0.5199 | −0.0008 (~neutral) |
| full_minus_smc_extra | 47 | 0.5157 | −0.0050 (weak help) |
| full_minus_momentum | 46 | 0.5092 | −0.0115 (helps most) |

### Honest interpretation

1. **Adding all 22 fusion features REDUCED OOS discrimination** — `legacy_only` (28
   features, CV AUC 0.532) beat the full 50-feature set (0.521). This is textbook
   noise dilution / overfitting, exactly what the ablation exists to catch.
2. Only **momentum** shows a clear positive contribution; **smc_extra** and **mtf**
   are weakly positive/neutral; **price-action, volatility, trend** appear to *hurt*.
3. **All deltas are ≈0.01 AUC on a small test fold** — within noise. None justifies a
   confident "keep". No configuration produces a tradable edge net of costs.

## Decision (per feature-contract + doctrine)

- **No feature is promoted to `status: keep`.** The OOS evidence does not justify it.
  All 22 fusion features remain `pending`; price-action / volatility / trend are
  **drop-leaning** candidates; momentum is the only weakly-positive contributor.
- **The system has NO PROVEN EDGE.** The geometry fix (Phase 0) and the now-calibrated
  confidence are real, shippable improvements; the *predictive edge* is not.
- The displayed confidence may be surfaced ONLY with the existing
  `no_edge` / `no_proven_edge` disclaimer keys — never as a profit claim.

## Systematic edge search (2026-05-30, follow-up)

To answer "can we improve win rate by changing entries/exits/SL?", we swept a grid of
{4 feature-sets} × {4 primaries: breakout/trend/bos/sweep} × {1h, 15m} = 28 combos,
each through the full protocol. Honest finding (all combos reported, multiple-testing
visible):

- **Best purged-CV AUC = 0.5526** (1h / full / trend) — barely above 0.5, non-monotonic
  quartiles, gated net strongly negative.
- **0 / 28 combos** clear the full edge bar (AUC>0.5 AND monotonic quartiles AND
  model-gated net > take-all AND EDGE verdict). All AUCs cluster in 0.49–0.55 (noise).

**Conclusion:** the lack of edge is not a level-placement problem. Win rate is a
function of the TP/SL ratio (3:1 ⇒ 25% breakeven), so a "75% win rate" could only be
manufactured by inverting to ~1:3 — which breaks even at best and loses net of costs.
No SL/entry tweak creates edge. The real levers are below.

## Native-data update (2026-05-30) — a weak but REAL lead on 4h

Pulled native MT5 history (read-only): 1h = 43,287 bars (~7y), 4h = 12,772 bars (~5y),
replacing the resampled series. Re-ran the 48-combo search. Best: **4h / lean
(legacy+momentum+mtf+smc_extra) / breakout**.

Confirmed on the FULL 926-event pooled out-of-fold sample (not the 86-bar holdout):
- **OOS AUC ≈ 0.576** — weak but real discrimination (consistent across 6 purged folds).
- Win rate rises monotonically with confidence: bottom decile ~16%, **top decile ~35%**,
  top 9% ~35.5%. (The 68% seen in a single 86-bar fold was small-sample luck — the
  full sample corrects it.)
- Gross expectancy (3:1 barrier) is positive in the top deciles: top decile **+0.39R**,
  top 9% **+0.42R** — GROSS of costs.

Honest reading: this is the project's first above-noise signal, and it is exploitable
by **selectivity** (trade only top-confidence 4h breakout setups), NOT by moving SL. A
75% win rate is not real (the natural ceiling at 3:1 is ~35%); but ~35% win at 3:1 is
+EV gross. UNCONFIRMED net of costs and out-of-period — needs the cost-aware test +
walk-forward before any deployment claim. Do not promote yet.

## Walk-forward, cost-aware confirmation of the 4h lead (2026-05-30) — FRAGILE

Expanding-window walk-forward on 4h/lean/breakout (train past → test next block, ×4),
top-25% confidence gate learned on train only, real Backtester (spread + slippage):

| OOS fold | gated win | net/trade (acct ccy) |
|---|---|---|
| 2 | 18.4% | **−101.6** |
| 3 | 14.7% | **−206.6** |
| 4 | 27.5% | +53.1 |
| 5 | 50.0% | +1603.4 |
| **pooled** | **25.9%** | +211.2 |

**Verdict: NOT a deployable edge.** The pooled net is positive but **2 of 4 forward
windows lose money**, and the pooled profit is carried almost entirely by the single
most-recent window (fold 5) — most likely recent-regime luck, not a stable edge.
Pooled win rate 25.9% ≈ the 3:1 breakeven; profitability rests on catching a few
large 3:1 wins, not on consistent discrimination. The top-25% threshold count is also
unstable across folds (76→116→142→68). Per "honest acceptance", this is NOT promoted;
curve-fitting to fold 5 would be the exact failure mode the protocol guards against.

Honest path forward: keep 4h/lean/breakout as a MONITORED candidate (the existing
self-improvement loop logs live outcomes). Revisit only if the recent-window
performance persists on genuinely new forward data over months — not by re-tuning on
this sample.

## Strategy search + the "75% win rate" question, settled (2026-05-30)

Trader's observation (correct): breakout entries fire AFTER a large move (chasing
extension), worst on 5m. Added a causal trend-pullback entry rule and swept
{entry × TP/SL profile × tf} for win rate AND net/trade (cost-aware).

Findings:
- A **≥75% win rate IS achievable and temporally stable**: `4h / breakout / 1:3`
  (TP 0.5·ATR, SL 1.5·ATR) wins ~75.5% (3/5 historical segments ≥75%).
- **But it is NOT profitable**: at 1:3 the breakeven is 75%, so after costs it loses
  in **3 of 5 segments** (−99, −116, −39 / trade); the positive mean is carried
  entirely by the 2024+ gold bull window. High win rate ≠ profit — proven on our data.
- Best expectancy was `4h / breakout / 1.5:1` (win 42%, net +159/trade mean) — also
  net-positive in only 2/5 segments. Neither config is robust out-of-period.
- The pullback rule did NOT beat breakout here; "late entries" is a 5m artifact, not a
  4h problem. The real issue is timeframe/costs + absence of a durable edge.

**Settled conclusion:** the system can hit any win rate by moving TP/SL, but no
configuration is a robust, net-positive edge out-of-period. Chasing 75% win rate is
the wrong objective; expectancy net of costs is, and it is not durably positive here.

## Tha'al HA-ATR strategy validation (2026-05-30)

Implemented and tested the "Tha'al Classic" (ثعل الكلاسيكي) style entry rule using Heikin
Ashi candles + ATR-based volatility bands. This was proposed as a potential improvement
to the existing primary rules.

### Implementation details

Added to `backend/utils/indicators.py`:
- `heikin_ashi(bars)` — causal HA OHLC computation (recursive from bar 0)
- `ha_atr_bands(bars, atr_period=10, multiplier=3.0)` — SuperTrend-style ATR bands on HA
- `ha_no_shadow(bars)` — momentum candle detection (green with no lower shadow = bullish)

Added to `backend/labeling/primary.py`:
- `thaal_ha_atr` primary rule:
  - BUY: previous HA close above upper band AND current HA green with no lower shadow
  - SELL: previous HA close below lower band AND current HA red with no upper shadow
  - Entry at standard OHLC close (not HA close)
  - Cooldown to avoid overlapping signals

### Leakage / causality safeguards

- Heuristic scanner on `backend/utils` and `backend/labeling` → no patterns flagged
- Freeze (no-repaint) test: all HA columns + thaal_ha_atr signals pass
- All 16 unit tests pass including freeze tests for HA, bands, momentum, and signals
- HA recursion starts from bar 0; bands use carry-forward from prior bar only

### Results — thaal_ha_atr vs baselines

Compared thaal_ha_atr against breakout, pullback, and trend primaries on 4h and 1h,
across multiple R:R profiles. All results are net of spread + slippage (cost-aware).

**4h timeframe (n=400 thaal signals):**

| profile | thaal win | thaal net/t | breakout net/t | verdict |
|---------|-----------|-------------|----------------|---------|
| 3.0:1   | 25.8%     | −16.5       | +86.3          | breakout wins |
| 1.5:1   | 41.7%     | +83.9       | **+176.8**     | breakout wins |
| 1.0:1   | **52.5%** | +89.5       | +89.3          | tie |
| 1:3.0   | **76.5%** | +10.7       | +66.8          | breakout wins |

**1h timeframe (n=1308 thaal signals):**

| profile | thaal win | thaal net/t | breakout net/t | verdict |
|---------|-----------|-------------|----------------|---------|
| 3.0:1   | 25.9%     | −1.8        | −17.8          | both lose |
| 1.5:1   | 40.3%     | −14.1       | −21.2          | both lose |
| 1.0:1   | 50.5%     | −30.0       | −45.8          | both lose |
| 1:3.0   | 75.5%     | −26.0       | −54.9          | both lose |

### Temporal robustness (4h/thaal/1.0:1 — best thaal config)

| segment    | n   | win rate | net/trade |
|------------|-----|----------|-----------|
| 2011-11-01 | 71  | 47.9%    | −189.3    |
| 2019-10-20 | 83  | 51.8%    | +7.0      |
| 2021-06-16 | 71  | 46.5%    | −115.5    |
| 2023-02-09 | 84  | 54.8%    | +27.5     |
| 2024-10-02 | 91  | 59.3%    | +599.3    |

Segments net-positive: **3/5** — majority positive, but not stable. The profit is
concentrated in the most recent segment (2024+), similar to the breakout findings above.

### High win rate observation

The 1:3.0 profile (TP 0.5·ATR, SL 1.5·ATR) achieves **76.5% win rate** on 4h — but only
+10.7 net/trade because the breakeven at 1:3 is 75%. This confirms the doctrine: **win
rate alone is meaningless**. A 75% win rate can be manufactured by moving TP/SL, but it
does not create profit.

### Verdict: NO EDGE for thaal_ha_atr

1. **Does NOT beat the best baseline.** The breakout primary at 1.5:1 on 4h nets +176.8
   per trade; thaal_ha_atr's best (1.0:1 at +89.5) is roughly half.
2. **Temporal robustness is weak.** Only 3/5 segments are net-positive, and the profit
   is concentrated in the recent gold bull window (2024+).
3. **1h is not viable.** All thaal_ha_atr configurations on 1h are net-negative.
4. **Fewer signals.** thaal_ha_atr generates 400 signals vs 947 for breakout on 4h — the
   stricter filter does not translate to higher quality.

Per the doctrine ("honest acceptance"), thaal_ha_atr is NOT promoted as an improvement.
The code is retained for completeness but will not be used in the decision engine without
future OOS evidence from genuinely new data.

## What would change the verdict (not done here, to avoid curve-fitting)

- Native 1h/4h MT5 history (more events, especially 4h where n<500).
- A denser/better primary rule on 4h, validated the same way.
- Feature reduction guided by this ablation (drop the hurting engines), then re-test —
  but only on fresh data, to avoid selection bias on this fold.
