# XAU Trade-Intelligence Platform

Web-based trade-intelligence platform for **GOLD (XAUUSD) only**. It classifies
trade *quality* and surfaces a small number of high-confidence entry/exit zones
with a **calibrated, displayed confidence score** — it does **not** predict price.

See `CLAUDE.md` / `prompt.md` for the doctrine, and `docs/` for designs and reports.

## Status — all phases built

| Phase | What | Result |
|---|---|---|
| 1 | Read-only MT5 bridge → UTC Parquet (14.5y XAUUSD.s) | ✅ verified |
| 2 | Triple-barrier labeling + event-driven backtester | ✅ **random loses exactly costs** |
| 3 | Dumb baselines (random / buy&hold / ATR breakout) | ✅ |
| 4 | 28 causal features (frac-diff, structure, SMC, regime…) | ✅ freeze-tested |
| 5 | Meta-labeling (primary rule → secondary gate) | ✅ |
| 6 | Purged-CV + LightGBM + **isotonic calibration** | ✅ calibration honest; **NO EDGE FOUND** |
| 7 | Decision engine (entry zone / SL / TP1 / TP2 / gating) | ✅ no-repaint signals |
| 8 | FastAPI REST+WS API + **Nuxt bilingual (ar/en) chart UI** | ✅ |
| 9 | Self-improvement loop (outcome log + calibration-drift alert) | ✅ |

**Honest headline:** the backtester is proven trustworthy and the confidence numbers
are calibrated (ECE ≈ 0.02), but the current SMC/structure feature set shows **no
out-of-sample edge** (AUC ≈ 0.50). The platform reports this truthfully rather than
curve-fitting. See `docs/reports/2026-05-29-phase-6-model-NO-EDGE.md`.

## Layout

```
bridge/      read-only MT5 data bridge (Windows)
backend/
  data/ features/ labeling/ models/ validation/ engine/ backtest/ baselines/ api/ selfimprove/ utils/
config/      config.yaml, symbols.yaml  (symbol/costs/barriers — zero hardcoding)
frontend/    Nuxt 3 + @nuxtjs/i18n (ar/en, RTL) + Lightweight Charts
storage/     parquet history + signal/outcome logs (gitignored)
artifacts/   trained model bundles (gitignored)
docs/        specs and reports
scripts/     pull_history, run_proof, train_model, run_api, self_improve
```

## Setup & run (Windows, MT5 terminal running)

```powershell
# 1) Python backend
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[bridge,model,api,dev]"
.\.venv\Scripts\python.exe -m pytest                                   # all tests

# 2) Pull real history (read-only) and prove the backtester
.\.venv\Scripts\python.exe scripts\pull_history.py --count 50000 --timeframes 1h 4h 15m
.\.venv\Scripts\python.exe scripts\run_proof.py --timeframe 1h          # random loses == costs

# 3) Train + calibrate the meta-model (honest NO-EDGE report) and save it
.\.venv\Scripts\python.exe scripts\train_model.py --timeframe 1h --primary breakout --save

# 4) Serve the API
.\.venv\Scripts\python.exe scripts\run_api.py                           # http://127.0.0.1:8000

# 5) Frontend (separate shell)
cd frontend
npm install
npm run dev                                                             # http://localhost:3000
```

> **Safety:** the bridge is **read-only** — it never places, modifies, or closes an
> order, even though the connected account allows trading (enforced by a guard test).
>
> **No LLM in the signal path** — by doctrine. The only env "key" placeholder is an
> optional future news-calendar feed (never used to decide trades).
