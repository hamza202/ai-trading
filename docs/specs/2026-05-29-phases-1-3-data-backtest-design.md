# Phases 1–3 Design — Data Bridge, Triple-Barrier Labeling, Backtester + Proof

**Date:** 2026-05-29
**Status:** Implemented & verified — see `docs/reports/2026-05-29-phases-1-3-results.md`
**Scope:** Execution-order steps 1–3 of `prompt.md` / `CLAUDE.md`. Builds the *measuring instrument* before any ML.
**Out of scope (later milestones):** causal features, meta-labeling model, calibration, decision engine, FastAPI/WebSocket, Nuxt frontend, self-improvement loop.

---

## 1. Why this milestone exists

The doctrine is **evaluation-first**: a trustworthy backtester + labeling system + a dumb baseline must exist and be *validated* before any model. The single headline deliverable of this milestone is a **proof**: a random strategy, backtested over real `XAUUSD.s` history, must lose **exactly the trading costs** (gross PnL ≈ 0, net PnL ≈ −costs) within a Monte-Carlo confidence band. If it shows a positive edge, the backtester is leaking and is worthless — we fail loudly rather than build ML on a broken instrument.

This milestone produces **no tradeable signal and no model**. It produces the ruler.

## 2. Environment facts (probed live on 2026-05-29)

| Fact | Value | Consequence for design |
|---|---|---|
| Python | 3.13.2 | Target 3.11+; OK |
| MetaTrader5 pkg | 5.0.5735, importable | Bridge runs on this Windows host |
| Terminal | connected, company MetaQuotes, server `JustMarkets-Live3` | **Live, real-money account** |
| `trade_allowed` | True | **Hard rule: bridge is READ-ONLY, never imports/exposes any order/trade function** |
| Gold symbol | `XAUUSD.s` (broker `.s` suffix) | Symbol is **config-only**, never hardcoded; auto-discovery fallback |
| Tick economics | digits 2, point `0.01`, contract `100 oz`, tick_value `$1.00/point/lot`, min lot `0.01`, step `0.01` | PnL = price_move/point × $1 × lots; lot sizing in `utils/lot_sizing` |
| Spread | bars carry a per-bar `spread` column (currently 20 pts = `$0.20`) | Use **real recorded broker spread per bar** for cost realism + news multiplier |
| Server time | **UTC+3 currently**, DST-dependent (not constant) | Auto-detect offset + DST-aware mapping; **canonical store is UTC**; sessions derived in UTC |

## 3. Architecture (this milestone)

Subset of `prompt.md` §12; deferred tiers stubbed with READMEs only.

```
ai-trading/
  bridge/
    mt5_bridge.py          # read-only: connect, resolve symbol, copy_rates -> raw DataFrame
  backend/
    data/
      schema.py            # canonical OHLCV schema + validation
      timeutils.py         # server<->UTC offset (auto+config, DST-aware); UTC session tags
      validator.py         # monotonic, dedupe, gap detection (weekend/rollover aware), report
      parquet_store.py     # write/read per (symbol,timeframe); reproducible, partitioned
      ingest.py            # orchestrate: pull -> validate -> store
    labeling/
      triple_barrier.py    # vol-scaled TP/SL + vertical barrier; causal; confirmed_at lag
      uniqueness.py        # concurrency-based sample-uniqueness weights (LdP)
    backtest/
      costs.py             # per-fill cost model: spread(real)+commission+slippage
      engine.py            # event-driven simulator -> equity curve + trade ledger + stats
      proof.py             # random-strategy proof harness + negative controls
    baselines/
      random_entry.py      # random long/short signals
      always_long.py       # always-long
      atr_breakout.py      # simple ATR breakout
    utils/
      config.py            # load + validate config.yaml / symbols.yaml (pydantic)
      logging.py           # structured logging
      lot_sizing.py        # risk-based lot sizing from SL distance + tick value
  config/
    config.yaml            # costs, barriers, sessions, validation thresholds
    symbols.yaml           # symbol map (XAUUSD.s), per-symbol overrides
  storage/                 # parquet history (gitignored)
  tests/                   # pytest: unit + causality + proof
  docs/specs/              # this doc
  pyproject.toml
```

**Module boundaries (each unit: what it does / how to use / what it depends on):**

- **`bridge/mt5_bridge.py`** — *Does:* connect read-only to MT5, resolve configured symbol (with gold auto-discovery fallback), copy OHLCV for requested timeframes, return raw server-time DataFrame. *Uses:* `Mt5Bridge(cfg).fetch(symbol, timeframe, start, end|count)`. *Depends on:* `MetaTrader5`, config. *Invariant:* imports **no** order/trade/position symbols from the MT5 API — enforced by a unit test that greps the module.
- **`backend/data/timeutils.py`** — *Does:* compute server↔UTC offset (auto-probe current offset; DST mapping per config), convert server bar times → tz-aware UTC; tag trading sessions (Asia/London/NY/overlap) in UTC. *Uses:* `to_utc(df, server_tz_cfg)`, `tag_sessions(df_utc)`. *Depends on:* stdlib `zoneinfo`, config.
- **`backend/data/schema.py`** — *Does:* define + enforce canonical schema: `time_utc` (UTC, tz-aware), `open/high/low/close` (float), `tick_volume` (int), `spread_points` (int), `real_volume` (int, may be 0 on FX/CFD). *Uses:* `validate_schema(df)`. *Invariant:* sorted ascending, unique index, no NaN in OHLC.
- **`backend/data/validator.py`** — *Does:* detect non-monotonic/duplicate timestamps, classify gaps (expected weekend/rollover vs anomalous), produce a `ValidationReport`. *Uses:* `validate(df, timeframe)`.
- **`backend/data/parquet_store.py`** — *Does:* persist/load canonical bars per `(symbol, timeframe)` deterministically. *Uses:* `store.write(symbol, tf, df)`, `store.read(symbol, tf, start, end)`.
- **`backend/data/ingest.py`** + `scripts/pull_history.py` — *Does:* end-to-end pull→to_utc→validate→store, idempotent (re-pull merges, never duplicates).
- **`backend/labeling/triple_barrier.py`** — *Does:* given bars + events (entry time, side) + a volatility estimate + barrier multiples + max-hold bars, scan forward to find which barrier is touched first; return per-event `{label∈{-1,0,1}, barrier∈{tp,sl,vertical}, t_entry, t_touch, confirmed_at, ret, realized_R}`. *Causal:* barrier levels fixed from info available at the entry bar's **close**; forward scan resolves outcome but the result is stamped `confirmed_at = t_touch`, never back-dated to `t_entry`. *Runs `leakage-audit` before "done".*
- **`backend/labeling/uniqueness.py`** — *Does:* compute per-label concurrency and average uniqueness weights so overlapping barrier windows don't double-count. *Uses:* `uniqueness_weights(events, t_touch)`.
- **`backend/backtest/costs.py`** — *Does:* compute per-fill cost in price + cash terms from: real per-bar `spread_points × point` (× news multiplier when flagged), commission per lot, slippage (configurable: fixed pts and/or ATR-fraction). *Uses:* `CostModel(cfg).apply(fill)`.
- **`backend/backtest/engine.py`** — *Does:* event-driven simulation of a list of trades (entry time, side, entry/SL/TP or barrier spec) over bars; applies costs to every fill; outputs equity curve, trade ledger, summary stats. Intrabar fill rule documented (conservative: SL checked before TP within a bar). *Uses:* `Backtester(bars, cost_model).run(signals)`.
- **`backend/backtest/proof.py`** — *Does:* the milestone proof (see §6) + negative controls.
- **`backend/baselines/*`** — *Does:* generate signals for the backtester; report net-of-cost performance as the bar future models must clear.

## 4. The no-repaint / no-leakage contract (enforced, not aspirational)

1. **Causality:** any feature/label value at bar *t* is a function of bars `≤ t` only. Forward scans are permitted **solely** for outcome resolution (labels) and must output a `confirmed_at ≥ t_event` timestamp; the value is attributed to `confirmed_at`, never to the bar it references.
2. **Lagging:** swing points / structure (future milestone) are confirmed with a lag `k` and tagged "confirmed at t+k". Never plotted/attributed at the origin bar.
3. **No future in splits/scaling:** any normalization or train/test split (future) fits on past only; purged K-Fold + embargo when models arrive.
4. **Causality tests (this milestone):** for label code, truncating or mutating bars *after* `t` must not change any value attributed at/before `t`. A deliberate-leak **negative control** must produce a fake edge — proving the guard has power.
5. **Skill gates:** `leakage-audit` on all labeling/feature code before "done"; `backtest-protocol` before reporting any performance number; `calibration-check` before any confidence value (future).

## 5. Cost model (locked)

Net cost charged on **every** fill (entry and exit):

```
cost_price_per_unit = (spread_points_at_fill_bar * point) * news_mult / 2   # half-spread each side
                    + slippage_points * point
cash_cost           = cost_price_per_unit * lots * contract_size  +  commission_per_lot * lots
```

- **Spread:** taken from the bar's **real recorded `spread_points`** (not a fixed assumption). `news_mult ≥ 1` (config) inflates spread inside flagged news windows/rollover; defaults to 1 until a calendar feed exists (documented limitation).
- **Commission:** `commission_per_lot` (round-turn split per side) from config; default 0 unless the JustMarkets account schedule says otherwise.
- **Slippage:** `slippage_points` fixed and/or `slippage_atr_frac × ATR`; config.
- All three are **per-symbol overridable** in `symbols.yaml`. Nothing hardcoded.

## 6. Proof methodology (headline deliverable)

**Primary proof — random strategy loses exactly the costs:**
1. Generate N random entries (random side, random entry bar, exit by fixed time/barrier) over real `XAUUSD.s` history.
2. Run through the backtester with the cost model.
3. **Assert:** mean **gross** PnL ≈ 0 (no edge from randomness) and mean **net** PnL ≈ −(total costs paid), within a Monte-Carlo confidence interval over many random seeds.
4. Report: gross mean & CI, net mean & CI, total costs, costs/trade.

**Negative controls (prove the test has power):**
- *Zero-cost run:* random with costs disabled → net ≈ gross ≈ 0.
- *Deliberate leak:* a strategy that peeks at the next bar's close → must show large fake edge. Confirms our causal path would catch leakage. This control is quarantined in tests, never in the live path.

All proof numbers go through the `backtest-protocol` skill.

## 7. Testing strategy

- **Unit tests** per module on **synthetic deterministic fixtures** (hand-built bar series with known answers): schema, timeutils (offset+DST+sessions), validator (gap classification), triple_barrier (each barrier-hit case + causality), uniqueness, costs, engine fills.
- **Causality tests:** truncate-future invariance for labeling; the deliberate-leak negative control.
- **Read-only guard test:** assert `bridge/mt5_bridge.py` references no order/position API.
- **Real-data smoke test:** pull a small recent `XAUUSD.s` slice, validate schema + UTC monotonicity (skipped automatically when no terminal is present, so CI on non-Windows still runs).

## 8. Config design (zero hardcoding)

- `config/symbols.yaml`: `symbol: XAUUSD.s`, `point`, `contract_size`, `tick_value`, per-symbol cost overrides, gold auto-discovery patterns (`XAU*USD*`).
- `config/config.yaml`: timeframes list, server-tz/DST policy, validation thresholds, barrier defaults (TP/SL ATR multiples, max-hold, vol lookback), cost defaults (commission, slippage, news_mult), session definitions (UTC).
- Loaded + validated via pydantic in `utils/config.py`; invalid/missing config fails fast.

## 9. Risks & how they're handled

| Risk | Handling |
|---|---|
| Server-time/DST error → silent time leakage | Auto-detect offset, DST-aware map, UTC canonical, monotonicity tests |
| Unrealistic costs flatter results | Real per-bar spread + news multiplier + slippage; proof anchors net≈−costs |
| Overlapping labels treated as IID | Uniqueness weights from the start |
| Look-ahead in labels | `confirmed_at` lag + truncate-future tests + deliberate-leak control + `leakage-audit` |
| Accidental order on a live account | Read-only bridge + grep guard test; no order API imported anywhere |

## 10. Implementation task breakdown (this doubles as the plan)

1. **Scaffold**: dirs, `pyproject.toml`, venv, deps (pandas, numpy, pyarrow, pydantic, pyyaml, scikit-learn, pytest, MetaTrader5), `utils/config.py` + `utils/logging.py`, config files, deferred-tier READMEs.
2. **Data layer**: `timeutils` → `schema` → `validator` → `parquet_store` → `bridge/mt5_bridge` → `ingest` + `scripts/pull_history.py`. Tests each. Pull a real history slice.
3. **Labeling**: `triple_barrier` + `uniqueness` + tests + `leakage-audit`.
4. **Backtester**: `costs` → `engine` + tests.
5. **Proof**: `proof.py` + tests; run primary proof + negative controls on real data; report via `backtest-protocol`.
6. **Baselines**: random / always-long / ATR-breakout; report net-of-cost performance.
7. **STOP** — report (a) leakage/overfitting safeguards used and (b) OOS-style results vs cost baseline; await review before features/ML.

## 11. Acceptance criteria for the milestone

- Read-only MT5 bridge pulls real `XAUUSD.s` multi-timeframe data, normalized to UTC, validated, stored as Parquet — reproducibly.
- Triple-barrier labeling is causal and passes truncate-future + barrier-case tests.
- Backtester applies realistic costs; the **random-strategy proof passes** (net ≈ −costs, gross ≈ 0) and negative controls behave as predicted.
- Dumb baselines reported net of costs.
- All tests green; no order API anywhere near the live account.
