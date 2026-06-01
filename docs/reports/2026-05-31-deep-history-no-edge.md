# Deep 22-Year Low-Timeframe Data — Honest NO-EDGE Report (2026-05-31)

## What was tested

The user supplied deep XAUUSD OHLCV history (bid, epoch-ms, no spread):

| TF | bars | span |
|----|------|------|
| 15m | 379,438 | 2004-01-01 → 2026-05-15 |
| 5m | 1,119,116 | 2004 → 2026 |
| 1m | 5,752,499 | 2004 → 2026 |

Ingested in **full isolation** from the live read-only XAUUSD.s store:
`scripts/ingest_csv_history.py` → `storage_hist/XAUUSD_HIST/`, driven by `config_hist/`
(spread not recorded → fixed 20-point gold spread + 5-point slippage charged on both fills).
Lockbox split = 2024-11-15 (last 18 months held out, never seen by the search).

This deep history made **1m/5m researchable for the first time** (previously their entire
short history sat inside the holdout). It is gold OHLCV — **not** the FRED fundamentals the
new-data pipeline is waiting for.

## Result: NO EDGE (28 configs, lockbox never spent)

Two structurally different strategy families were run through the full gate
(purged-CV AUC → walk-forward net + fold-robustness → DSR/PBO → one-shot lockbox):

- **Round 9** — `confluence` with **lower targets** (RR 1.0/1.5) + **harder gate** (top
  10%/5%), 5m+15m, ±high-vol filter. All 16 rejected. 5m −28..−35 net/trade OOS; 15m
  least-bad −23/trade. Lockbox never reached.
- **Round 18** — measured-level **event-barrier** strategies (orb / crt / synth2 with their
  own SL/TP, + vwap_revert), 15m/5m/1m, HTF-aligned on fast frames. All 12 rejected.

Cumulative DSR benchmark = 28 trials. **No configuration cleared even the in-research gate**,
so the lockbox holdout was never touched in either round.

## The seductive 0.70 AUC — caught and explained (NOT an edge)

The 15m screen showed purged-CV **AUC ≈ 0.70** (confluence 0.707, confluence_ha 0.697),
vs ≈0.50 on the old 4-year MT5 data. Investigated (`scripts/investigate_auc.py`,
`docs/reports/auc-investigation-15m.txt`) and found it is **not tradeable and not leakage**:

- The structure-RR2 meta-label base rate is only **12.6%** (breakeven ≈ 33%). A high AUC on
  a 12.6%-positive label just means the model ranks the **87% losers** well — it cannot lift
  any subset above breakeven. The calibrated gate therefore selects **0 trades**
  (`model_gated_net = 0.0`); take-all = −24/trade.
- **Walk-forward net is negative and regime-fragile**: per-fold [−70, +4, −54, +10].
  Leakage would inflate the walk-forward too; it doesn't → not leakage.
- AUC stays ≈0.70 on recent 2021–2024 data → not an old-era artifact. Data is clean
  (flat bars ~0%, zero-volume 0%).
- Event-barrier strategies (round 18) show genuine **AUC ≈ 0.50–0.53** — the 0.70 was an
  artifact of the low-base-rate structure label, not signal.

**The framework worked exactly as designed: it refused a 0.70-AUC mirage because it is not
net-positive out-of-sample.**

## Conclusion

Twenty-two years of deep 1m/5m/15m gold OHLCV does **not** break the cost wall. The
least-bad config (15m, RR1) loses ≈ the round-trip cost per trade → gross edge ≈ 0. This is
the strongest evidence to date that the missing ingredient is **signal** (fundamentals /
order-flow / news), not data depth, timeframe, strategy, or exit design.

The per-timeframe gate hardening (Phase 1) is confirmed working in production: 5m configs
required AUC ≥ 0.535, 1m ≥ 0.54, and a 15m synth2 config was rejected at 545 events < the
1000 floor — exactly the extra low-TF scrutiny the constitution mandates.

## The one untested lever

Ingest the FRED fundamentals the pipeline already supports (`scripts/fetch_fundamentals.py`:
DFII10 real yield, DTWEXBGS dollar — both inert until fetched). Gold is driven far more by
real yields and the dollar than by its own candles. This is the only hypothesis with a real
chance of moving AUC off 0.50 — and it must still pass the same gate, honestly.
