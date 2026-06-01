# Round 20 — external signal (real yield + dollar) via Alpha Vantage: NO EDGE

> Date: 2026-05-31 | TF: 5m + 15m | strategy: confluence_ha | features: lean+ctx+vwap+**fund**
> Verdict: **NO_EDGE** — 0 of 5 passed. The fundamental directional bias did NOT break the wall.

## What was tested (the project's central hypothesis)

For the whole project the conclusion has been: OHLCV carries no net edge; the only real lever is
**external signal**. This round finally tested it with real data. FRED is unreachable from this
environment (timeout/reset), so the gold-driver fundamentals came from **Alpha Vantage** (key in
.env), ingested via `scripts/fetch_alphavantage.py` into the external store, activating the
already-built causal `fund_*` features:

- `fund_real_yield` ← AV **nominal 10Y Treasury yield** (full history 1962→2026). Documented PROXY
  for the TIPS real yield (AV has no DFII10); the "yields up → gold down" direction holds for nominal.
- `fund_real_yield_chg5`, `fund_dollar_chg5` ← 5-day changes; dollar = 1/(EUR/USD), 2007→2026.

Verified live on the bars: `fund_real_yield` std 0.196 (range 3.63–4.79), `fund_dollar_chg5` std 0.88
— real variance, not sentinels. (`macro_*` event-timing features remain inert — no calendar yet.)

## Result (full gate on config_hist: 2004→2024 research + 2025–2026 lockbox)

| spec (+fund) | OOS net/trade | stopped at |
|---|---|---|
| 5m confluence_ha RR2 q0.85 | — | Stage A: confidence quartiles not monotonic |
| 5m confluence_ha RR1.5 q0.85 | — | Stage A: confidence quartiles not monotonic |
| 5m +fund +noRSIext+noDeadRange | −32.7 | Stage B: net ≤ 0 |
| 15m confluence_ha RR2 q0.85 | −26.3 | Stage B: net ≤ 0 |
| 15m confluence_ha RR2 q0.90 | −21.9 | Stage B: net ≤ 0 |

Lockbox never reached (all rejected in-research). Cumulative trials 39→44.

## Why it failed — the timescale mismatch (the key insight)

At 5m the model with `fund_*` STILL can't rank trades ("quartiles not monotonic") — the same failure
as without fund. The reason is structural, not a data bug:

- The fundamentals are **daily** (one value per day, 1-day release lag). Merged onto 5m/15m bars they
  are a **slow-moving daily bias** that does not vary intraday.
- A daily macro bias cannot **time** an individual 5m entry. Knowing "real yield rose 0.1% over 5 days"
  does not tell you whether THIS 5m breakout hits TP before SL. The signal and the decision are at
  **mismatched timescales** — the gold/yields relationship is real at the daily/weekly horizon, not at
  the 5-minute entry-timing horizon.

So the gold-driver hypothesis isn't refuted — it's just the wrong *shape* of external signal for a 5m
scalp. The external signal that CAN condition intraday behavior is **event timing** (e.g. "FOMC in 20
minutes"), which is what `macro_mins_to_high` captures — and that is still **untested** (needs an
economic calendar, not ingested yet).

## Honest verdict + what remains genuinely open

- **Daily fundamental directional bias (yield + dollar): NO net OOS edge on 5m/15m.** 4th confirmation
  of the wall, now WITH a real external macro signal. Nothing applied to the system.
- **Still untested (the real intraday levers):**
  1. **Economic calendar → `macro_mins_to_high`** (minutes to scheduled high-impact events). This is
     intraday-relevant and is what the "news" question actually points at. Needs a calendar source
     (MQL5 `CalendarValueHistory` export / Trading Economics / etc.).
  2. **News sentiment** (AV `NEWS_SENTIMENT`, ~2022→now): a different signal, testable on recent data only.
  3. (Lower priority) fund on a higher TF (4h swing) where a daily bias aligns with the decision horizon.

## Reproduce
```
.\.venv\Scripts\python.exe scripts\fetch_alphavantage.py
.\.venv\Scripts\python.exe scripts\run_round.py --round 20 --config-dir config_hist --root storage/research_hist
```
