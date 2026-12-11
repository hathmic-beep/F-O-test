import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from strategy_vrp import evaluate_vrp_signal, select_condor_from_chain
from upstox_helpers import extract_atm_iv, fetch_nifty_daily_candles, fetch_option_chain

IST = timezone(timedelta(hours=5, minutes=30))
STATE_PATH = Path("data/paper_state.json")
LOT_SIZE = 75  # Adjust to current NSE Nifty lot size if exchange revises it


def load_state() -> dict:
    if STATE_PATH.exists():
        return json.loads(STATE_PATH.read_text(encoding="utf-8"))
    return {
        "capital": 1000000.0,
        "open_positions": [],
        "closed_trades": [],
        "last_run_ist": None,
    }


def save_state(state: dict) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, indent=2), encoding="utf-8")


def build_ltp_map(chain_rows: list[dict]) -> dict[str, float]:
    """Maps Upstox option instrument_key -> latest LTP from chain."""
    ltp_map: dict[str, float] = {}
    for row in chain_rows:
        for key_name in ("call_options", "put_options"):
            leg = row.get(key_name) or {}
            inst_key = leg.get("instrument_key")
            ltp = (leg.get("market_data") or {}).get("ltp")
            if inst_key and ltp is not None:
                ltp_map[inst_key] = float(ltp)
    return ltp_map


def current_condor_pnl_per_unit(pos: dict, ltp_map: dict[str, float]) -> float | None:
    """Calculates current Iron Condor P&L per option unit (positive = profit)."""
    condor = pos["condor"]
    s_ce = condor["sell_ce"]
    b_ce = condor["buy_ce"]
    s_pe = condor["sell_pe"]
    b_pe = condor["buy_pe"]

    required_keys = [
        s_ce["instrument_key"],
        b_ce["instrument_key"],
        s_pe["instrument_key"],
        b_pe["instrument_key"],
    ]
    if not all(k in ltp_map for k in required_keys):
        return None

    # Short legs: entry_ltp - current_ltp; Long legs: current_ltp - entry_ltp
    pnl_short_ce = s_ce["ltp"] - ltp_map[s_ce["instrument_key"]]
    pnl_short_pe = s_pe["ltp"] - ltp_map[s_pe["instrument_key"]]
    pnl_long_ce = ltp_map[b_ce["instrument_key"]] - b_ce["ltp"]
    pnl_long_pe = ltp_map[b_pe["instrument_key"]] - b_pe["ltp"]
    return pnl_short_ce + pnl_short_pe + pnl_long_ce + pnl_long_pe


def manage_open_positions(state: dict, chain_rows: list[dict], now_ist: str) -> None:
    """Closes open condors at 50% of credit received (profit) or 2.0x credit (stop-loss)."""
    open_pos = state.get("open_positions", [])
    if not open_pos:
        return

    ltp_map = build_ltp_map(chain_rows)
    still_open = []

    for pos in open_pos:
        credit = float(pos["condor"].get("net_credit_per_unit", 0.0))
        pnl_unit = current_condor_pnl_per_unit(pos, ltp_map)

        if pnl_unit is None or credit <= 0:
            still_open.append(pos)
            continue

        target_unit = 0.50 * credit
        stop_loss_unit = -2.00 * credit

        exit_reason = None
        if pnl_unit >= target_unit:
            exit_reason = "TARGET_50_PCT_CREDIT"
        elif pnl_unit <= stop_loss_unit:
            exit_reason = "STOPLOSS_2X_CREDIT"

        if exit_reason:
            lots = int(pos.get("lots", 1))
            realized_pnl_inr = round(pnl_unit * LOT_SIZE * lots, 2)
            state["capital"] = round(float(state.get("capital", 1000000.0)) + realized_pnl_inr, 2)
            closed_record = {
                **pos,
                "closed_at_ist": now_ist,
                "exit_reason": exit_reason,
                "pnl_per_unit": round(pnl_unit, 2),
                "realized_pnl_inr": realized_pnl_inr,
            }
            state.setdefault("closed_trades", []).append(closed_record)
            print(f"Closed position ({exit_reason}): P&L = Rs {realized_pnl_inr}")
        else:
            pos["unrealized_pnl_per_unit"] = round(pnl_unit, 2)
            pos["last_marked_ist"] = now_ist
            still_open.append(pos)

    state["open_positions"] = still_open


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--expiry", required=True, help="Option expiry date in YYYY-MM-DD format")
    parser.add_argument("--dte", type=int, default=7, help="Days to expiry")
    parser.add_argument("--lots", type=int, default=1, help="Number of Nifty lots")
    args = parser.parse_args()

    state = load_state()
    now_ist = datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST")

    df = fetch_nifty_daily_candles(days_back=90)
    spot = float(df["close"].iloc[-1])

    chain = fetch_option_chain(expiry_date=args.expiry)
    atm_iv = extract_atm_iv(chain, spot)

    # 1. Manage any existing open Iron Condor first
    manage_open_positions(state, chain, now_ist)

    # 2. Evaluate VRP value signal
    iv_hist = state.get("iv_history", [])
    signal_info = evaluate_vrp_signal(
        high=df["high"],
        low=df["low"],
        close=df["close"],
        atm_iv=atm_iv,
        iv_history=iv_hist,
    )

    iv_hist.append(signal_info["atm_iv"])
    state["iv_history"] = iv_hist[-252:]
    state["last_run_ist"] = now_ist
    state["last_signal"] = signal_info

    print("Signal Check:", json.dumps(signal_info, indent=2))

    # 3. Open new condor only if signal is true and no position is currently open
    if signal_info["deploy_condor"] and not state.get("open_positions"):
        condor = select_condor_from_chain(chain, spot=spot, dte=args.dte, fallback_iv=atm_iv)
        if condor and condor["net_credit_per_unit"] > 0:
            trade = {
                "opened_at_ist": now_ist,
                "expiry": args.expiry,
                "lots": args.lots,
                "spot_at_entry": spot,
                "condor": condor,
            }
            state["open_positions"].append(trade)
            print("Opened Paper Iron Condor:", json.dumps(trade, indent=2))
        else:
            print("Signal true, but no positive-credit condor found in chain.")
    else:
        print("No new trade opened.")

    save_state(state)


if __name__ == "__main__":
    main()
