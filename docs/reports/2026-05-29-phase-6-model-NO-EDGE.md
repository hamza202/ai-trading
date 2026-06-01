# Phase 5–6 Results — Meta-Model: NO EDGE FOUND (honest negative result)

**Date:** 2026-05-29 · **Symbol:** `XAUUSD.s` H1 (14.5y) · **Status:** complete

Per the doctrine (rule 8): when the system does not beat the baseline out-of-sample
net of costs, the correct deliverable is a **truthful "NO EDGE FOUND"** — not a
curve-fit until something looks good. This is that report. It is a *successful*
outcome: it stopped us from trading noise.

## What was built and proven correct

- **Meta-labeling**: a primary rule proposes direction; triple-barrier says if it
  won; the secondary LightGBM model predicts P(win); the calibrated probability is
  the confidence. Logistic baseline available for comparison.
- **Purged K-Fold + embargo** CV (overlapping labels are not IID) — implemented and
  used for the OOS discrimination number.
- **Isotonic calibration** fit on a held-out fold, evaluated on a later untouched
  test fold (time-split train 60% / calib 20% / test 20%, with embargo gaps).

## The calibration machinery works (this is the win)

Isotonic calibration substantially improves honesty of the probabilities:

| primary | ECE raw → calibrated | Brier raw → calibrated |
|---|---|---|
| breakout | 0.224 → **0.020** | 0.281 → 0.228 |
| trend | 0.289 → **0.053** | 0.323 → 0.243 |
| bos | 0.284 → **0.055** | 0.291 → 0.201 |

Calibrated reliability bins track the empirical win rate closely (e.g. breakout
0.36 predicted → 0.37 realized over n=455). **If we display a confidence, it is honest.**

## But there is no discriminative edge

Out-of-sample **AUC ≈ 0.50** — the features do not separate winning from losing
setups beyond chance:

| primary | purged-CV AUC | test AUC | confidence quartiles monotone? |
|---|---|---|---|
| breakout | 0.498 | 0.515 | no (Q3 negative) |
| trend | 0.518 | 0.506 | no (Q1 highest win rate) |
| bos | 0.506 | 0.547 | partial; CV ≈ 0.5 says it's noise |

A model with AUC ≈ 0.5 has nothing to be confident *about*. Higher predicted
confidence does **not** reliably select better trades. Verdict for every primary:
**NO EDGE FOUND.**

> Note: a take-all breakout on the test window shows positive net — but that is the
> period's directional drift (gold bull run), not meta-model skill (AUC ≈ 0.5). We
> do not claim it as edge.

## Anti-leakage / anti-overfitting safeguards used

- Features causal + freeze-tested; labels isolated from X; `leakage-audit` clean.
- **Purged K-Fold + embargo** (not standard K-Fold) for the OOS AUC.
- Sample-uniqueness weights so overlapping outcomes don't double-count.
- Calibration fit on a fold the test never saw; test fold never used for fitting.
- No hyperparameter search → no selection bias to deflate (DSR/PBO would be relevant
  only once configs are searched; we did not search, by design).

## Honest verdict & what it means for the product

**NO EDGE FOUND** with the current SMC/structure feature set and primaries. The
platform is built correctly and will **display calibrated confidence honestly** and
**show this NO-EDGE finding on the performance page** rather than hide it. The
decision engine therefore returns mostly **NO_TRADE** — the correct behavior when no
edge is proven.

### Reasonable next experiments (future, each ablation-gated)
- Different barriers / horizons (4h swing), regime-conditioned models.
- New causal features (cross-asset/DXY context, COT, real volume if available).
- Different primaries; meta-label only the highest-structure setups.
- Only adopt a feature/primary if it earns its place by OOS ablation.
