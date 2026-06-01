"""Fetch the historical ECONOMIC CALENDAR from Financial Modeling Prep (FMP) -> external
store, activating the causal macro_* event-timing features (the intraday external lever).

Why FMP: the historical economic calendar (with impact + timestamps) is NOT reachable from
this environment via FRED/TradingEconomics-guest, and Alpha Vantage has no calendar. FMP's
free tier exposes /v3/economic_calendar with history + impact. Key lives in .env as
FMP_API_KEY (gitignored — never hardcode).

What it does: pulls year-by-year, keeps HIGH-impact USD/US events (gold's main scheduled
drivers: FOMC/CPI/NFP/PCE...), maps to the CSV schema ingest_macro.py/macro_features expect
(time_utc, impact, event, country), and merges into the 'calendar' external store. macro_*
uses event TIMING only (scheduled time is known ahead = causal); outcome values are ignored.

    .\\.venv\\Scripts\\python.exe scripts\\fetch_fmp_calendar.py            # US high-impact, 2004->2026
    .\\.venv\\Scripts\\python.exe scripts\\fetch_fmp_calendar.py --all      # all countries, high-impact

TIMEZONE: FMP calendar timestamps are treated as UTC here. VERIFY after fetch that US
Non-Farm Payrolls lands at 13:30 UTC (12:30 in US summer); if shifted, tell me and I'll
adjust the offset. Then test:
    .\\.venv\\Scripts\\python.exe scripts\\run_round.py --round 21 --config-dir config_hist --root storage/research_hist
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from backend.data.external_store import ExternalStore  # noqa: E402

_FMP = "https://financialmodelingprep.com/api/v3/economic_calendar"
_IMPACT_MAP = {"high": "high", "medium": "medium", "low": "low"}


def _api_key() -> str:
    key = os.environ.get("FMP_API_KEY")
    if not key:
        try:
            from dotenv import load_dotenv
            load_dotenv(Path(__file__).resolve().parents[1] / ".env")
            key = os.environ.get("FMP_API_KEY")
        except Exception:  # noqa: BLE001
            pass
    if not key:
        raise RuntimeError("FMP_API_KEY not found — add it to .env (FMP_API_KEY=...)")
    return key


def _get(params: dict, key: str, timeout: float = 60.0):
    url = _FMP + "?" + urllib.parse.urlencode({**params, "apikey": key})
    raw = urllib.request.urlopen(
        urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=timeout
    ).read().decode()
    d = json.loads(raw)
    if isinstance(d, dict):  # FMP error/limit envelope
        msg = d.get("Error Message") or d.get("message") or str(d)[:200]
        raise RuntimeError(f"FMP: {msg}")
    return d


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start-year", type=int, default=2004)
    ap.add_argument("--end-year", type=int, default=2026)
    ap.add_argument("--all", action="store_true", help="keep all countries (default: US/USD only)")
    ap.add_argument("--impact", default="high", choices=["high", "medium", "low"],
                    help="minimum impact to keep (default high)")
    args = ap.parse_args()
    key = _api_key()
    order = ["low", "medium", "high"]
    min_rank = order.index(args.impact)

    rows = []
    for yr in range(args.start_year, args.end_year + 1):
        try:
            data = _get({"from": f"{yr}-01-01", "to": f"{yr}-12-31"}, key)
        except Exception as e:  # noqa: BLE001
            print(f"{yr}: FAILED {e}")
            if "limit" in str(e).lower() or "premium" in str(e).lower():
                break
            continue
        kept = 0
        for ev in data:
            imp = _IMPACT_MAP.get(str(ev.get("impact", "")).lower())
            if imp is None or order.index(imp) < min_rank:
                continue
            if not args.all:
                cur = str(ev.get("currency", "")).upper()
                ctry = str(ev.get("country", "")).upper()
                if cur != "USD" and ctry not in ("US", "USA", "UNITED STATES"):
                    continue
            rows.append({"time_utc": ev.get("date"), "impact": imp,
                         "event": ev.get("event", ""), "country": ev.get("country", "")})
            kept += 1
        print(f"{yr}: {len(data)} events, kept {kept}")
        time.sleep(0.3)

    if not rows:
        print("no calendar rows fetched (check key / free-tier history limits).")
        return 1
    df = pd.DataFrame(rows)
    df["time_utc"] = pd.to_datetime(df["time_utc"], utc=True, errors="coerce")
    df = df.dropna(subset=["time_utc"]).sort_values("time_utc").reset_index(drop=True)
    path = ExternalStore().merge("calendar", df)
    print(f"\ningested {len(df)} calendar rows -> {path}")
    print(f"range {df['time_utc'].min()} -> {df['time_utc'].max()}")
    print("by impact:", df["impact"].value_counts().to_dict())
    # sanity: show a few NFP-like events to verify the timezone (should be ~13:30 UTC)
    nfp = df[df["event"].str.contains("Nonfarm|Non-Farm|Payroll", case=False, na=False)].head(3)
    if not nfp.empty:
        print("NFP timestamp check (expect ~13:30 UTC):")
        for _, r in nfp.iterrows():
            print("  ", r["time_utc"], "|", r["event"])
    print("\nNow test event-timing:\n  .\\.venv\\Scripts\\python.exe scripts\\run_round.py --round 21 --config-dir config_hist --root storage/research_hist")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
