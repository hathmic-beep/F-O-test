import os
from datetime import datetime, timedelta
import pandas as pd
import requests


def get_auth_headers() -> dict:
    token = os.environ.get("UPSTOX_ACCESS_TOKEN", "").strip()
    if not token:
        raise RuntimeError("Missing UPSTOX_ACCESS_TOKEN environment variable.")
    return {
        "Authorization": f"Bearer {token}",
        "Accept": "application/json",
    }


def fetch_nifty_daily_candles(days_back: int = 90) -> pd.DataFrame:
    """Fetches daily OHLC candles for Nifty 50 from Upstox v2 historical API."""
    to_date = datetime.now().strftime("%Y-%m-%d")
    from_date = (datetime.now() - timedelta(days=days_back)).strftime("%Y-%m-%d")
    url = f"https://api.upstox.com/v2/historical-candle/NSE_INDEX%7CNifty%2050/day/{to_date}/{from_date}"
    resp = requests.get(url, headers=get_auth_headers(), timeout=20)
    resp.raise_for_status()

    candles = resp.json().get("data", {}).get("candles", [])
    if not candles:
        raise RuntimeError("No historical candles returned from Upstox.")

    df = pd.DataFrame(candles, columns=["timestamp", "open", "high", "low", "close", "volume", "oi"])
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    for col in ["open", "high", "low", "close"]:
        df[col] = df[col].astype(float)
    return df


def fetch_option_chain(expiry_date: str, underlying_key: str = "NSE_INDEX|Nifty 50") -> list[dict]:
    """Fetches option chain contracts for a given expiry ('YYYY-MM-DD')."""
    url = "https://api.upstox.com/v2/option/chain"
    params = {"instrument_key": underlying_key, "expiry_date": expiry_date}
    resp = requests.get(url, headers=get_auth_headers(), params=params, timeout=20)
    resp.raise_for_status()
    return resp.json().get("data", [])


def extract_atm_iv(chain_rows: list[dict], spot: float) -> float:
    """Finds ATM option IV from chain rows, falling back to 14.0% if unavailable."""
    best_iv = None
    best_diff = float("inf")
    for row in chain_rows:
        strike = row.get("strike_price")
        if strike is None:
            continue
        diff = abs(float(strike) - spot)
        for key in ("call_options", "put_options"):
            iv = ((row.get(key) or {}).get("option_greeks") or {}).get("iv")
            if iv and float(iv) > 0 and diff < best_diff:
                best_diff = diff
                best_iv = float(iv)
    return best_iv if best_iv is not None else 14.0
