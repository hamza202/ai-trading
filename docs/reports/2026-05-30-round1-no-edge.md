# Round 1 Edge-Research — NO EDGE FOUND (honest baseline)

**Date:** 2026-05-30
**Tool:** `scripts/auto_research.py` (the automated, lockbox-disciplined research loop)
**Symbol:** XAUUSD.s · **Lockbox split:** 2024-11-29 (last ~18 months reserved, embargo 4 days)

## What was run

A bounded, multi-criteria search over **480 configurations** — `{timeframe (4h/1h/15m) × primary
(breakout/trend/bos/sweep/pullback) × feature-set (full/legacy/legacy+mom/lean) × barrier
(2/1/24, 1.5/1/24, 3/1.5/24, 2/1/12) × threshold-quantile (0.75/0.85)}` — each evaluated through:

- **Stage A** (cheap screen): purged-CV AUC ≥ 0.53, ≥ 800 events, test ECE ≤ 0.05, monotonic confidence quartiles.
- **Stage B** (walk-forward + overfitting deflation): pooled OOS net > 0 and ≥ 0.25× cost, ≥ 66% of folds net-positive, ≥ 50 trades, monotonic OOS quartiles, OOS ECE ≤ 0.05, **DSR ≥ 0.95**, **PBO ≤ 0.20**.

Anti-overfitting was structural: a **cumulative trial counter** (480) lifted the DSR benchmark as the
search widened, and a **lockbox** holdout the search could not read was reserved for one-shot confirmation.

## Result

**NO EDGE FOUND. 0 of 480 configurations were promoted; the lockbox was never touched (it stays pristine).**

| Stage | Rejected | Why (representative) |
|---|---:|---|
| Stage A (no discrimination) | **442** | AUC median **0.504**, max 0.530 (random ≈ 0.50). Features do not separate winners from losers. |
| Stage B — fold-fragile | 26 | edge concentrated in one lucky period (≤ 0.50 of folds net-positive) |
| Stage B — **edge < cost** | 4 | gross edge **1.9–4.1** per trade vs **~20** round-trip cost — costs eat it |
| Stage B — net ≤ 0 OOS | 2 | negative out-of-sample |
| Stage B — OOS ECE > 0.05 | 2 | confidence not calibrated out-of-sample |
| Stage B — quartiles uninformative | 2 | higher confidence ≠ better trade |
| Stage B — **DSR 0.945 < 0.95** | 2 | a near-miss killed purely by multiple-testing deflation over 205 trials |

## Interpretation (honest)

1. **The AI is used correctly** — meta-labeling + isotonic calibration, no LLM in the signal path. The
   bottleneck is not the model; it is that the 54 current features carry almost no discriminative signal
   (AUC ≈ 0.50). No amount of looping over the same features can manufacture an edge.
2. **The root cause of "losses > wins" is now quantified:** on 1h the gross per-trade edge (~2–4) is a
   fraction of the round-trip cost (~20). Trading frequently with a gross edge smaller than the spread is a
   structural loss, independent of win rate.
3. **The DSR 0.945 near-miss is the system working as designed:** a config that would look significant in
   isolation is correctly rejected once we account for the 205 things we tried before it.

This negative result is the valuable deliverable: it rules out the current hypothesis space cheaply and
honestly, and leaves the holdout unspent for a genuine future candidate.

## Next (Round 2 — requires new, falsifiable hypotheses)

Edge must come from **new hypotheses**, each passing `feature-contract` + `leakage-audit` before entering a
trial: regime/session pre-filters (trade far less, only in favorable conditions to lift gross edge above
cost), per-timeframe asymmetric barriers, and multi-timeframe confluence gates. Each can be rejected; on low
timeframes rejection-by-cost remains the most likely outcome.
