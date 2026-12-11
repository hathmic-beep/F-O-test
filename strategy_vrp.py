import numpy as np
import pandas as pd
from scipy.stats import norm


def compute_realized_volatility(close_series: pd.Series, window: int = 20) -> float:
    """Annualized realized volatility (%) from daily spot closes."""
    returns = np.log(close_series / close_series.shift(1)).dropna()
    if len(returns) < window:
        return 0.0
    return float(returns.tail(window).std() * np.sqrt(252) * 100.0)


def bs_delta(spot: float, strike: float, dte: int, r: float, iv_pct: float, option_type: str) -> float:
    """Black-Scholes option delta for strike selection."""
    t_years = max(dte, 1) / 365.0
    sigma = max(iv_pct, 1.0) / 100.0
    d1 = (np.log(spot / strike) + (r + 0.5 * sigma ** 2) * t_years) / (sigma * np.sqrt(t_years))
    if option_type == "CE":
        return float(norm.cdf(d1))
    return float(norm.cdf(d1) - 1.0)


def compute_adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> float:
    """14-period Average Directional Index (ADX) to filter out strong trends."""
    if len(close) < period + 2:
        return 50.0
    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr = pd.Series(tr).rolling(period).mean()
    plus_di = 100.0 * pd.Series(plus_dm).rolling(period).mean() / atr
    minus_di = 100.0 * pd.Series(minus_dm).rolling(period).mean() / atr
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    adx = dx.rolling(period).mean().dropna()
    return float(adx.iloc[-1]) if not adx.empty else 50.0


def evaluate_vrp_signal(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    atm_iv: float,
    iv_history: list[float],
) -> dict:
    """Evaluates whether Nifty options have a positive Volatility Risk Premium (IV > RV)."""
    spot = float(close.iloc[-1])
    rv_20 = compute_realized_volatility(close, window=20)
    vrp_spread = atm_iv - rv_20

    hist_clean = [x for x in iv_history if x and x > 0] + [atm_iv]
    iv_min, iv_max = min(hist_clean), max(hist_clean)
    iv_rank = ((atm_iv - iv_min) / (iv_max - iv_min) * 100.0) if iv_max > iv_min else 50.0

    ema_20 = float(close.ewm(span=20, adjust=False).mean().iloc[-1])
    dist_from_ema_pct = abs(spot - ema_20) / ema_20 * 100.0
    adx_14 = compute_adx(high, low, close, period=14)

    signal = (
        vrp_spread >= 3.5
        and iv_rank >= 50.0
        and adx_14 < 25.0
        and dist_from_ema_pct <= 1.5
    )

    return {
        "deploy_condor": signal,
        "spot": round(spot, 2),
        "atm_iv": round(atm_iv, 2),
        "realized_vol_20d": round(rv_20, 2),
        "vrp_spread": round(vrp_spread, 2),
        "iv_rank": round(iv_rank, 1),
        "adx_14": round(adx_14, 2),
        "dist_from_ema_pct": round(dist_from_ema_pct, 2),
    }


def select_condor_from_chain(chain_rows: list[dict], spot: float, dte: int, fallback_iv: float) -> dict | None:
    """Picks ~16-delta short strikes and ~5-delta protective wings from Upstox option chain rows."""
    candidates = []
    for row in chain_rows:
        strike = row.get("strike_price")
        if strike is None:
            continue
        for opt_type, key_name in [("CE", "call_options"), ("PE", "put_options")]:
            leg = row.get(key_name) or {}
            mkt = leg.get("market_data") or {}
            greeks = leg.get("option_greeks") or {}
            ltp = mkt.get("ltp")
            inst_key = leg.get("instrument_key")
            iv = greeks.get("iv") or fallback_iv
            delta = greeks.get("delta")
            if delta is None and inst_key:
                delta = bs_delta(spot, float(strike), dte, 0.065, float(iv), opt_type)
            if inst_key and ltp is not None and delta is not None:
                candidates.append({
                    "option_type": opt_type,
                    "strike": float(strike),
                    "instrument_key": inst_key,
                    "ltp": float(ltp),
                    "iv": float(iv),
                    "delta": abs(float(delta)),
                })

    calls = sorted([c for c in candidates if c["option_type"] == "CE" and c["strike"] > spot], key=lambda x: x["strike"])
    puts = sorted([c for c in candidates if c["option_type"] == "PE" and c["strike"] < spot], key=lambda x: x["strike"])
    if len(calls) < 2 or len(puts) < 2:
        return None

    short_ce = min(calls, key=lambda x: abs(x["delta"] - 0.16))
    higher_calls = [c for c in calls if c["strike"] > short_ce["strike"]]
    if not higher_calls:
        return None
    long_ce = min(higher_calls, key=lambda x: abs(x["delta"] - 0.05))

    short_pe = min(puts, key=lambda x: abs(x["delta"] - 0.16))
    lower_puts = [p for p in puts if p["strike"] < short_pe["strike"]]
    if not lower_puts:
        return None
    long_pe = min(lower_puts, key=lambda x: abs(x["delta"] - 0.05))

    net_credit_per_unit = (short_ce["ltp"] + short_pe["ltp"]) - (long_ce["ltp"] + long_pe["ltp"])
    max_wing_width = max(long_ce["strike"] - short_ce["strike"], short_pe["strike"] - long_pe["strike"])

    return {
        "sell_ce": short_ce,
        "buy_ce": long_ce,
        "sell_pe": short_pe,
        "buy_pe": long_pe,
        "net_credit_per_unit": round(net_credit_per_unit, 2),
        "max_wing_width": round(max_wing_width, 2),
    }
