"""Fetch gold-driver fundamentals from Alpha Vantage -> external store (activates fund_* features).

FRED (the original source in fetch_fundamentals.py) is UNREACHABLE from this environment
(connection times out/resets), so we use Alpha Vantage instead. The key lives in .env as
ALPHAVANTAGE_API_KEY (gitignored — never hardcode it).

HONEST PROXY NOTE: Alpha Vantage has neither the TIPS real yield (FRED DFII10) nor a broad
dollar index (FRED DTWEXBGS). We use documented proxies with full history:
  * real_yield  <- NOMINAL 10Y Treasury yield (TREASURY_YIELD daily). The "yields up -> gold
                   down" relationship holds for nominal too; this is a proxy for the true real
                   yield. (Refinement: real ~= nominal - CPI YoY; AV has CPI if we want it.)
  * dollar      <- USD strength = 1 / (EUR/USD close) from FX_DAILY (EUR is ~57% of the USD
                   index, so its inverse is a reasonable broad-dollar proxy).
The fundamental_features() builder is causal (1-business-day release lag, backward as-of).

Free tier is a few requests/min — this makes 2 calls, well under the cap.

    .\\.venv\\Scripts\\python.exe scripts\\fetch_alphavantage.py

Then the fund_* features go live; test via:
    .\\.venv\\Scripts\\python.exe scripts\\run_round.py --round 20 --config-dir config_hist --root storage/research_hist
"""

from __future__ import annotations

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

_AV = "https://www.alphavantage.co/query"


def _api_key() -> str:
    key = os.environ.get("ALPHAVANTAGE_API_KEY")
    if not key:
        try:
            from dotenv import load_dotenv
            load_dotenv(Path(__file__).resolve().parents[1] / ".env")
            key = os.environ.get("ALPHAVANTAGE_API_KEY")
        except Exception:  # noqa: BLE001
            pass
    if not key:
        raise RuntimeError("ALPHAVANTAGE_API_KEY not found — set it in .env")
    return key


def _get(params: dict, key: str, timeout: float = 60.0) -> dict:
    url = _AV + "?" + urllib.parse.urlencode({**params, "apikey": key})
    raw = urllib.request.urlopen(
        urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=timeout
    ).read().decode()
    d = json.loads(raw)
    for k in ("Note", "Information", "Error Message"):  # AV rate-limit / error envelope
        if k in d:
            raise RuntimeError(f"Alpha Vantage {k}: {str(d[k])[:200]}")
    return d


def fetch_treasury_yield(key: str) -> pd.DataFrame:
    """NOMINAL 10Y Treasury yield (daily, full history) -> real_yield proxy."""
    d = _get({"function": "TREASURY_YIELD", "interval": "daily", "maturity": "10year"}, key)
    df = pd.DataFrame(d.get("data", []))
    if df.empty:
        raise RuntimeError("TREASURY_YIELD returned no data")
    df["time_utc"] = pd.to_datetime(df["date"], utc=True)
    df["real_yield"] = pd.to_numeric(df["value"], errors="coerce")
    return df[["time_utc", "real_yield"]].dropna().sort_values("time_utc").reset_index(drop=True)


def fetch_dollar(key: str) -> pd.DataFrame:
    """Broad-dollar proxy = 1 / (EUR/USD close), full daily history."""
    d = _get({"function": "FX_DAILY", "from_symbol": "EUR", "to_symbol": "USD",
              "outputsize": "full"}, key)
    ts = d.get("Time Series FX (Daily)", {})
    if not ts:
        raise RuntimeError("FX_DAILY returned no series")
    rows = [{"time_utc": pd.to_datetime(dt, utc=True), "eurusd": float(v["4. close"])}
            for dt, v in ts.items()]
    df = pd.DataFrame(rows).dropna().sort_values("time_utc").reset_index(drop=True)
    df["dollar"] = 1.0 / df["eurusd"]
    return df[["time_utc", "dollar"]]


def main() -> int:
    key = _api_key()
    parts = []
    try:
        ty = fetch_treasury_yield(key)
        print(f"real_yield (nominal 10Y proxy): {len(ty)} rows  "
              f"{ty['time_utc'].min().date()} -> {ty['time_utc'].max().date()}  latest={ty['real_yield'].iloc[-1]}")
        parts.append(ty.set_index("time_utc"))
    except Exception as e:  # noqa: BLE001
        print(f"treasury yield FAILED (required): {e}")
        return 1
    time.sleep(1.0)
    try:
        do = fetch_dollar(key)
        print(f"dollar (1/EURUSD proxy): {len(do)} rows  "
              f"{do['time_utc'].min().date()} -> {do['time_utc'].max().date()}  latest={do['dollar'].iloc[-1]:.4f}")
        parts.append(do.set_index("time_utc"))
    except Exception as e:  # noqa: BLE001
        print(f"dollar FAILED (continuing without it — fund_dollar_chg5 will be 0): {e}")

    merged = pd.concat(parts, axis=1).reset_index().sort_values("time_utc").ffill()
    merged = merged.dropna(subset=["real_yield"]).reset_index(drop=True)
    path = ExternalStore().merge("fundamentals", merged)
    cols = [c for c in merged.columns if c != "time_utc"]
    print(f"\ningested {len(merged)} daily rows -> {path}")
    print(f"columns: {cols}  | range {merged['time_utc'].min().date()} -> {merged['time_utc'].max().date()}")
    print("\nfund_* features are now live. Test through the gate:")
    print("  .\\.venv\\Scripts\\python.exe scripts\\run_round.py --round 20 --config-dir config_hist --root storage/research_hist")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
