from src.settings import BASE_DIR, CONFIGS_DIR
from copy import deepcopy
import logging
from src.logger_config import setup_logging


import plotly.io as pio
pio.renderers.default = "browser"

setup_logging()
logger = logging.getLogger(__name__)

def create_account(initial_deposit=100.0):
    return {
        "initial_deposit": float(initial_deposit),

        "current_cash": float(initial_deposit),
        "current_shares": 0.0,
        "avg_entry_price": 0.0,

        "realized_pnl": 0.0,
        "realized_pnl_pct": 0.0,

        "unrealized_pnl": 0.0,
        "unrealized_pnl_pct": 0.0,

        "total_pnl": 0.0,
        "total_pnl_pct": 0.0,

        "equity": float(initial_deposit),
        "max_equity": float(initial_deposit),

        "fees_paid": 0.0,

        "trade_log": [],

        "in_position": False,
        "days_since_buy": 0,
    }


def update_avg_price(account, shares_bought, price):
    if shares_bought <= 0:
        return

    if account["current_shares"] <= 1e-12:
        account["avg_entry_price"] = price
        return

    total_cost = account["avg_entry_price"] * account["current_shares"]
    new_cost = shares_bought * price
    total_shares = account["current_shares"] + shares_bought

    if total_shares > 0:
        account["avg_entry_price"] = (total_cost + new_cost) / total_shares


def revalue_account(account, market_price):
    if market_price <= 0:
        return account

    position_value = account["current_shares"] * market_price
    account["equity"] = account["current_cash"] + position_value
    account["max_equity"] = max(account["max_equity"], account["equity"])

    if account["current_shares"] > 1e-12 and account["avg_entry_price"] > 0:
        account["unrealized_pnl"] = (
            (market_price - account["avg_entry_price"]) * account["current_shares"]
        )

        invested_amount = account["avg_entry_price"] * account["current_shares"]
        account["unrealized_pnl_pct"] = (
            account["unrealized_pnl"] / invested_amount * 100
            if invested_amount > 0 else 0.0
        )
    else:
        account["unrealized_pnl"] = 0.0
        account["unrealized_pnl_pct"] = 0.0

    initial_deposit = account["initial_deposit"]

    account["realized_pnl_pct"] = (
        account["realized_pnl"] / initial_deposit * 100
        if initial_deposit > 0 else 0.0
    )

    account["total_pnl"] = account["equity"] - initial_deposit
    account["total_pnl_pct"] = (
        account["total_pnl"] / initial_deposit * 100
        if initial_deposit > 0 else 0.0
    )

    return account


def manage_account(account, action, price,  action_date, fee_rate=0.001, fraction = 1):
    account = deepcopy(account)

    if price <= 0:
        return account

    action = action.lower().strip()
    fraction = max(0.0, min(float(fraction), 1.0))
    fee_rate = max(0.0, float(fee_rate))

    if action == "buy":
        cash_to_use_gross = account["current_cash"] * fraction
        fee = cash_to_use_gross * fee_rate
        cash_to_use_net = cash_to_use_gross - fee

        if cash_to_use_net > 0:
            shares_to_buy = cash_to_use_net / price

            update_avg_price(account, shares_to_buy, price)

            account["current_cash"] -= cash_to_use_gross
            account["current_shares"] += shares_to_buy
            account["fees_paid"] += fee

            account["trade_log"].append({
                "action": "buy",
                "date": action_date,
                "price": price,
                "fraction": fraction,
                "shares": shares_to_buy,
                "gross_cash": cash_to_use_gross,
                "fee": fee,
            })

    elif action == "sell":
        shares_to_sell = account["current_shares"] * fraction

        if shares_to_sell > 0:
            gross_cash_received = shares_to_sell * price
            fee = gross_cash_received * fee_rate
            net_cash_received = gross_cash_received - fee

            pnl = (price - account["avg_entry_price"]) * shares_to_sell - fee
            account["realized_pnl"] += pnl

            account["current_shares"] -= shares_to_sell
            account["current_cash"] += net_cash_received
            account["fees_paid"] += fee

            account["trade_log"].append({
                "action": "sell",
                "date": action_date,
                "price": price,
                "fraction": fraction,
                "shares": shares_to_sell,
                "gross_cash": gross_cash_received,
                "net_cash": net_cash_received,
                "fee": fee,
                "realized_pnl": pnl,
            })

            if account["current_shares"] < 1e-8:
                account["current_shares"] = 0.0
                account["avg_entry_price"] = 0.0

    revalue_account(account, price)
    return account

if __name__ == "__main__":
    account = create_account(1000.0)

    account = manage_account(account, "buy", 100.0, action_date=None, fee_rate=0.001)
    print(account)

    account = revalue_account(account, 110.0)
    print(account)

    account = manage_account(account, "sell", 110.0, action_date=None, fee_rate=0.001)
    print(account)