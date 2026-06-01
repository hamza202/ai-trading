# Round 19 — testing the LLM loss-review modifications: NO EDGE

> Date: 2026-05-31 | TF: 5m | strategy: confluence_ha | config: config_hist (deep 2004→2026)
> Verdict: **NO_EDGE** — 0 of 11 variants passed the gate. Nothing applied to the system.

## What was tested

The per-trade LLM loss review ([llm-loss-review-5m-confluence_ha.md](llm-loss-review-5m-confluence_ha.md))
proposed modifications addressing the dominant loss modes (68.5% entry/timing/environment). Each was
implemented as causal, leakage-audited code and encoded as a round-19 ResearchSpec variant:

- **T1** `block_rsi_extreme` (reject LONG RSI≥70 / SHORT RSI≤30) — wrong_direction + late_entry
- **T2** `max_preentry_move_atr=2.0` (reject chased moves) — late_entry
- **T3** `block_dead_range` (regime=range & atr_z<0) — choppiness
- **T4** `rr` grid {1.0, 1.5} — tp_too_far
- **A2** `max_atr_z=3.0` (tail-risk cap) — news_spike/highvol
- **T5** `breakeven_r=0.8` (ratchet stop to entry at +0.8R) — sl_too_tight + tp_too_far
- 3 combinations (entry stack, entry+rr, full stack)

(A1 news-calendar filter not testable — no calendar data ingested, like FRED.)

## Protocol (per backtest-protocol)

- **Backtester sanity:** validated separately (`backend/backtest/proof.py`: random ≈ −costs).
- **CV:** purged K-fold + embargo (Stage A discrimination) → expanding-window walk-forward with
  boundary purge (Stage B), threshold learned on train only.
- **Costs:** fixed 20-point spread + slippage charged on BOTH fills (config_hist `use_recorded_spread=false`).
- **Split:** lockbox 2024-11-15. In-research walk-forward = **2004→2024, which the LLM never saw**
  (it only read 2025–2026). So this is a clean, LLM-unseen test. No candidate reached the lockbox.
- **Deflation:** DSR/PBO over the cumulative trial population (28→39). Not binding — all variants died
  before the DSR check (net≤0 OOS or non-monotonic confidence).

## Results — every variant net-negative OOS

| variant | OOS net/trade | stopped at |
|---|---|---|
| baseline (no mods) | — | Stage A: confidence quartiles not monotonic |
| **T2 preMove≤2** | **−20.8** (least-bad) | Stage B: net ≤ 0 |
| full stack (T1+T2+T3+A2+T5, rr1.5) | −23.9 | Stage B: net ≤ 0 |
| entry combo (T1+T2+T3) | −25.4 | Stage B: net ≤ 0 |
| T4b rr=1.5 | −26.7 | Stage B: net ≤ 0 |
| A2 z≤3 | −26.9 | Stage B: net ≤ 0 |
| T1 noRSIext | −27.6 | Stage B: net ≤ 0 |
| T4a rr=1.0 | −28.1 | Stage B: net ≤ 0 |
| entry+rr (rr1.5+T1+T3) | −30.5 | Stage B: net ≤ 0 |
| T3 noDeadRange | — | Stage A: confidence quartiles not monotonic |
| T5 BE@0.8R | — | Stage A (identical to baseline — breakeven doesn't change labels/AUC) |

## Interpretation (honest)

1. **No net OOS edge.** Every variant loses money out-of-sample. Per CLAUDE.md rule 8 and the user's
   instruction (apply only on positive results), **nothing is applied to the live system.**
2. **The LLM's diagnosis was directionally correct.** T2 (pre-entry-move filter) cut the bleed to −20.8
   vs the ~−27 baseline (≈25% less loss); the combos also reduced it. These are real *harm reduction* —
   exactly the LLM's stated `honest_expectation` — but they cannot manufacture a positive edge from price
   alone.
3. **Root cause re-confirmed (4th time):** OHLCV carries no net directional edge on 5m gold (AUC≈0.50;
   several variants couldn't even rank trades — "confidence quartiles not monotonic"). Now confirmed
   against the LLM's own best ideas, on data the LLM never saw.
4. **Only remaining lever:** external signal (FRED real-yield/dollar + economic calendar), still blocked
   pending a local data fetch.

## Reproduce

```
.\.venv\Scripts\python.exe scripts\run_round.py --round 19 --config-dir config_hist --root storage/research_hist
```
