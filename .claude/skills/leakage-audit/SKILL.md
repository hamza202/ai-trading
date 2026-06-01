---
name: leakage-audit
description: Audit feature-engineering and labeling code for look-ahead bias and data leakage in this trading system. Use this skill WHENEVER writing, editing, or reviewing any code that computes features, builds labels, detects swing points / market structure, normalizes or scales data, or splits data for training — even if the user does not say the word "leakage". Always run it before treating any feature/label code as done, and before any backtest, because a single leak makes every downstream metric a lie. If you are about to add a feature, a label, an indicator, a rolling computation, or a train/test split, trigger this skill first.
---

# Leakage Audit

Look-ahead bias is the #1 reason quant systems look brilliant in backtest and die live. This skill enforces the causality contract from `CLAUDE.md` rules 3 and 4. Treat it as a gate: feature/label code is not "done" until it passes.

## The causality contract

> A value at bar `t` may depend ONLY on information available at the close of bar `t` (or earlier). Nothing computed for bar `t` may read bar `t+1` or later.

Two legitimate exceptions, both of which must be explicitly tagged:
- **Labels** are *allowed* to look forward (that is their job) — but they must live in a separate column/array, must never be used as a feature, and the bars they consumed must be respected by purging (see `backtest-protocol`).
- **Confirmed structure** (e.g. a swing high confirmed N bars later) may exist, but it must be timestamped at the *confirmation* bar `t+N`, never back-dated to the origin bar.

## Step 1 — Run the heuristic scanner

```bash
python .claude/skills/leakage-audit/scripts/scan_leakage.py <path-to-code-dir>
```

It flags suspicious patterns (negative shifts, centered windows, backfill, forward indexing, whole-series aggregates, naive CV/splits, scalers fit outside a fold). It is a *heuristic aid, not a proof* — it has false positives and cannot catch every leak. Read each finding and decide. Exit code is non-zero if anything is flagged, so it can run as a pre-commit hook.

## Step 2 — Manual review checklist (the scanner cannot catch these)

For every feature and label, confirm:

- **Trailing only.** Rolling/EWMA windows use past bars (`center=False`). No `shift(-k)`, no `bfill`, no `t+` indexing inside feature code.
- **Swing/structure lag.** A swing high needing N future bars to confirm is emitted at `t+N`, and any BOS/CHOCH derived from it inherits that lag. Plotting it at the origin bar = repaint.
- **No target in the inputs.** The label (and anything derived from it, including barrier outcomes, future returns, MFE/MAE) is not present in the feature matrix.
- **Normalization is fold-local.** Any scaler/encoder/imputer that learns parameters (mean, std, quantiles, vocab) is fit on the *training fold only* and applied to validation/test — ideally inside an sklearn `Pipeline` so CV handles it. Never `.fit()` on the full dataset.
- **No global statistics as features.** Z-scores, percentile ranks, min/max scaling against the *entire series* leak the future. Use `rolling()` / `expanding()`.
- **Resampling is right-closed / right-labeled** so a higher-timeframe bar isn't "known" before it closes. Multi-timeframe features must align an HTF value to the LTF bar only after the HTF bar has closed.
- **No survivorship / no future universe.** (Single instrument here, but: don't filter the dataset using information that wasn't known then.)
- **Time-ordered splits.** Train always precedes validation in time; samples are not shuffled across the boundary; overlapping-label samples near the split are purged + embargoed (see `backtest-protocol`).

## Step 3 — The "freeze test" (definitive check for repainting)

Recompute the feature/signal twice: once on data up to bar `t`, and once on the full series, then compare the value AT bar `t`. **They must be identical.** If appending future bars changes a past value, the feature repaints — fix it before proceeding. Automate this as a unit test for every feature.

## Common gold/MT5-specific traps

- Weekend and rollover gaps create artificial "swings" — handle gaps before structure detection.
- MT5 tick volume is not real volume; volume features are approximations — document, don't trust blindly.
- Spread widens around news; a fill price that ignores it is optimistic leakage of liquidity that wasn't there.

## Output of this skill

A short audit report: what was scanned, scanner findings (kept vs dismissed with reason), checklist results, and whether the freeze test passed. State clearly: PASS or specific fixes required.
