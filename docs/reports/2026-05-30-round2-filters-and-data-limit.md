# Round 2 (causal filters) — NO EDGE · plus a hard low-timeframe DATA limit

**Date:** 2026-05-30 · **Tool:** `scripts/auto_research.py --rounds 2`
**Cumulative trials (R1+R2):** 660 · **Lockbox split:** 2024-11-29 (untouched, still pristine)

## Round 2: what was tested

180 curated, causal-**filtered** hypotheses on 4h/1h/15m — primaries × asymmetric barriers
(2:1, 3:1, 3:1.5) × `lean` features × top-15% confidence × event filters that trade far less:
`exclude_high_vol`, `london_overlap`, `htf-align` (HTF confluence), and full confluence
(all combined). Each filter is causal and passed `leakage-audit` + a freeze test.

**Hypothesis:** Round 1 showed gross edge (~2-4) < round-trip cost (~20) with too-frequent
trading. Filtering should trade less and lift gross edge above cost.

## Round 2 result: NO EDGE FOUND (0 of 180 promoted)

- **173** rejected at Stage A — mostly *too few events* (filters starve 4h) or AUC < 0.53.
- **7** reached walk-forward; all rejected: 4 **fold-fragile** (≤0.50 folds net-positive),
  2 net ≤ 0 OOS, 1 OOS-quartiles uninformative.
- The lockbox was never reached. DSR deflation now runs against **660** cumulative trials.

**Conclusion:** selective regime/session/confluence filtering on the current 54 features does
**not** produce a period-robust, net-of-cost edge on 4h/1h/15m. Filtering changes *which* noise
we trade, not whether there is signal.

## A hard, separate finding: 5m/1m cannot be researched yet (DATA)

Research-side (pre-lockbox) bar counts:

| TF | research bars | span |
|----|--------------:|------|
| 4h | 10,445 | 2011 → 2024 |
| 1h | 34,400 | 2011 → 2024 |
| 15m | 14,576 | 2024-04 → 2024-11 |
| **5m** | **0** | only 2025-09 → 2026-05 exists (all inside holdout) |
| **1m** | **0** | only 2026-04 → 2026-05 exists (all inside holdout) |

The stored low-timeframe history is tiny (1m ≈ 7 weeks, 5m ≈ 8 months) and falls **entirely
inside the reserved 18-month holdout**. There is effectively **no pre-holdout 1m/5m data to
research or validate on**. This is not a cost finding — it is a data-availability blocker.
Honest 1m/5m research requires first pulling **years** of 1m/5m bars from MT5 (broker
history-depth permitting), then recomputing the lockbox.

## Where this leaves us (honest)

Across **660 trials on every timeframe that has data**, no configuration earns the right to
the lockbox. Looping further over the *same* features is overfitting-bait, not research — the
ceiling is AUC ≈ 0.50. The only genuine levers left are:

1. **New causal feature families** (the real lever): e.g. time-of-day / day-of-week cyclical
   encodings, volatility-normalized momentum, range-position, distance-to-round-number, HTF
   momentum (not just direction). Each must pass `feature-contract` + `leakage-audit` + freeze,
   then prove itself by OOS ablation. This can lift AUC above the 0.50 ceiling — or honestly fail.
2. **More low-timeframe data**: pull years of 1m/5m from MT5 so 5m/1m can be researched at all.

Neither can be promised to hit the user's "≤3 losses in 20" target — and forcing that target
would be the exact overfitting this system is built to prevent.
