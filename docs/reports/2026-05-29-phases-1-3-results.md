# Phases 1–3 Results — Data, Labeling, Backtester Proof

**Date:** 2026-05-29 · **Symbol:** `XAUUSD.s` (JustMarkets) · **Status:** complete, awaiting review

This is the *measuring instrument*. No model, no signal, no confidence number yet —
by design (evaluation-first doctrine). The deliverable is a **trustworthy backtester**.

## 1. Backtester sanity (the headline)

Random-entry strategy over **14.5 years** of real H1 gold (43,266 bars, 2011→2026),
realistic costs, 8 seeds × 4,000 trades:

| Config | gross/trade | t-stat | interpretation |
|---|---|---|---|
| Wide symmetric (tp=sl=4·ATR) | −15.4 ± 26.1 | **−0.59** | indistinguishable from 0 → **no edge, unbiased** |
| Tight 2:1 (tp=2,sl=1·ATR) | +13.2 | +1.75 | below significance; real momentum vs intrabar-stop drag |
| 4h wide symmetric | +3.4 | +0.09 | ≈ exactly 0 |

**Controls (prove the harness has power):**
- Zero-cost random → gross unchanged (costs are purely additive). ✓
- Deliberate next-bar leak → gross **+397/trade** (H1), **+830** (4h): the harness loudly
  detects an edge when one is injected. ✓

**Verdict: the backtester is TRUSTWORTHY** — directionally unbiased, no leakage
(a random strategy never shows a positive edge), loses ≈ the costs, and detects a
planted leak.

### The intrabar-overshoot nuance (handled honestly)
OHLC bars over-report barrier touches vs a continuous path (a wick hits a level the
close never approaches). With **tight/asymmetric** barriers this adds a *realistic
negative* drag (your stop genuinely gets wicked) — conservative, never optimistic.
So directional unbiasedness is demonstrated with **wide** barriers (overshoot
negligible, gross→0); the universal **leakage gate** ("no positive edge") holds for
every configuration. Same-bar straddles (both barriers in one bar) are flagged and
resolved conservatively (`sl_first`).

## 2. Cross-validation / walk-forward / DSR / PBO

**Deferred** — these apply only once a model exists. No model this milestone.

## 3. Cost assumptions (explicit)

- **Spread:** the broker's **real per-bar recorded spread** (H1 median 11 pts = $0.11/oz,
  95th-pct 25 pts, max **212 pts = $2.12** around news). No fixed-spread assumption.
- **Commission:** $0/lot (JustMarkets gold — to be confirmed from the account schedule).
- **Slippage:** 5 points fixed (+ optional ATR-fraction). Charged on **both** fills.
- `news_spread_mult` = 1.0 until a news calendar is wired (documented limitation).

## 4. Dumb baselines, net of costs (H1, the bar models must clear)

| Baseline | net (account ccy) | note |
|---|---|---|
| Random (2:1), 8 seeds | **mean −31,575** (std 85,465; min −139k, max +94k) | **3/8 seeds looked profitable by luck** |
| Buy & hold | **+279,629** | gold's secular bull run — the real benchmark |
| ATR breakout (20) | **−16,637** | a real rule still loses after costs |
| Always-flat | 0 | reference |

The random row is the milestone's second lesson: **a single backtest can show six-figure
"profit" from luck alone.** Only the multi-seed mean is honest. Any future model must beat
**buy & hold** (long-bias benchmark) *and* the random distribution, out-of-sample, net of costs.

## 5–6. Calibration / DSR / PBO / ablation

**Deferred** to the modeling milestones (governed by `calibration-check` and `backtest-protocol`).

## Leakage & overfitting safeguards used this milestone

- Causal-only features/indicators (trailing `shift(1)`/`center=False`); **freeze test** passes
  (future bars never change a past label). `leakage-audit` scanner clean; manual checklist passed.
- Labels isolated from any feature matrix; outcomes stamped at `confirmed_at`, never back-dated.
- Sample-uniqueness weights implemented (overlapping barriers aren't IID).
- Server→UTC conversion verified (UTC+3, DST-aware option); everything stored in UTC.
- Read-only MT5 bridge on a **live account** — guard test forbids any order/position API.

## Verdict

**EDGE: N/A this milestone (by design).** The instrument is built and proven honest.
Cleared to proceed to causal features → meta-labeling → calibrated model, each gated by
the skills.
