import yaml
import logging

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots

from src.settings import BASE_DIR, CONFIGS_DIR
from src.logger_config import setup_logging
from src.trade.model_account import create_account, manage_account, revalue_account

pio.renderers.default = "browser"

setup_logging()
logger = logging.getLogger(__name__)


def manage_single_ticker_account(ticker, account, prediction, asset_features_config_path):
    prediction = prediction.copy()
    prediction["score"] = prediction["class_2"] - prediction["class_0"]

    with open(asset_features_config_path) as f:
        assets_config = yaml.safe_load(f)

    entry_thr = assets_config[ticker]["ml_pred_score_threshold"]
    exit_thr = assets_config[ticker].get("ml_pred_exit_score_threshold", 0.0)
    min_hold_days = assets_config[ticker]["target_period"]

    if "in_position" not in account:
        account["in_position"] = account["current_shares"] > 0

    if "days_since_buy" not in account:
        account["days_since_buy"] = 0

    for _, row in prediction.iterrows():
        date = row["Date"]
        score = row["score"]
        price = row["Close"]

        if not account["in_position"]:
            if score >= entry_thr:
                account = manage_account(account, action="buy", price=price, action_date=date)
                account["in_position"] = True
                account["days_since_buy"] = 0
            else:
                account = revalue_account(account, price)

        else:
            account["days_since_buy"] += 1

            if account["days_since_buy"] >= min_hold_days and score <= exit_thr:
                account = manage_account(account, action="sell", price=price, action_date=date)
                account["in_position"] = False
                account["days_since_buy"] = 0
            else:
                account = revalue_account(account, price)

    return account


def _plot_ticker_backtest(ticker, account_history, prediction, trade_log):
    buys = trade_log[trade_log.action == 'buy'] if not trade_log.empty else trade_log
    sells = trade_log[trade_log.action == 'sell'] if not trade_log.empty else trade_log

    fig = make_subplots(specs=[[{"secondary_y": True}]])

    fig.add_trace(go.Scatter(
        x=account_history['Date'], y=account_history['equity'],
        mode='lines', name="Strategy PnL",
    ))
    fig.add_trace(go.Scatter(
        x=account_history['Date'], y=account_history['hold_pnl'],
        mode='lines', name="Hold PnL",
    ))
    fig.add_trace(go.Scatter(
        x=prediction['Date'], y=prediction['Close'],
        mode="lines", name="Price",
    ), secondary_y=True)

    if not buys.empty:
        fig.add_trace(go.Scatter(
            x=buys["date"], y=buys["price"],
            mode="markers", name="Buy",
            marker=dict(color="green", symbol="triangle-up", size=10),
        ), secondary_y=True)
    if not sells.empty:
        fig.add_trace(go.Scatter(
            x=sells["date"], y=sells["price"],
            mode="markers", name="Sell",
            marker=dict(color="red", symbol="triangle-down", size=10),
        ), secondary_y=True)

    fig.update_layout(
        width=1000, height=500,
        legend_title='Ticker',
        title_text=f"Diagnostics dashboard: {ticker}",
    )
    fig.update_yaxes(title_text="Price", secondary_y=True)
    fig.show()


def _plot_total_backtest(all_tickers_account_history):
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(
        x=all_tickers_account_history["Date"],
        y=all_tickers_account_history["equity"],
        mode="lines", name="Strategy PnL",
    ), secondary_y=False)
    fig.add_trace(go.Scatter(
        x=all_tickers_account_history["Date"],
        y=all_tickers_account_history["hold_pnl"],
        mode="lines", name="Hold PnL",
    ), secondary_y=False)
    fig.update_yaxes(title_text="Equity / Hold PnL", secondary_y=False)
    fig.update_layout(
        width=1000, height=500,
        legend_title="Ticker",
        title_text="Diagnostics dashboard: TOTAL",
    )
    fig.show()


def run_backtest(start_date, end_date, tickers=None, initial_deposit=100, plot=True):
    predictions_path = BASE_DIR / 'predictions'
    asset_features_config_path = CONFIGS_DIR / "asset_features.yaml"
    config_path = CONFIGS_DIR / "assets.yaml"

    with open(config_path) as f:
        assets_config = yaml.safe_load(f)

    if tickers is None:
        tickers = assets_config["tickers"]

    dates_range = pd.date_range(start_date, end_date)
    all_tickers_account_history = pd.DataFrame()
    total_equity = 0

    for ticker in tickers:
        account = create_account(initial_deposit=initial_deposit)
        prediction = pd.read_csv(predictions_path / f'predictions_{ticker}.csv', parse_dates=['Date'])
        ini_price = None

        account_history = []
        for current_date in dates_range:
            if current_date in prediction.Date.unique().tolist():
                account = manage_single_ticker_account(
                    ticker, account,
                    prediction[prediction.Date == current_date],
                    asset_features_config_path,
                )
                if not account["trade_log"]:
                    continue
                if ini_price is None:
                    ini_price = account["trade_log"][0]["price"]
                current_price = prediction[prediction.Date == current_date].Close.values[0]
                hold_pnl_tick = current_price / ini_price * initial_deposit
                account_history.append({'Date': current_date, 'hold_pnl': hold_pnl_tick, **account})

        total_equity += account['equity']
        account_history = pd.DataFrame(account_history)
        trade_log = pd.DataFrame(account['trade_log'])
        logger.info(f"{ticker} trade log:\n{trade_log}")

        all_tickers_account_history = pd.concat([all_tickers_account_history, account_history])

        if plot:
            _plot_ticker_backtest(ticker, account_history, prediction, trade_log)

    all_tickers_account_history = (
        all_tickers_account_history
        .groupby('Date')[['equity', 'hold_pnl']].sum()
        .reset_index()
    )

    if plot:
        _plot_total_backtest(all_tickers_account_history)

    return total_equity, all_tickers_account_history


def main():
    tickers = ['AAPL', 'ADBE', 'UNH', 'MSFT', 'GOOGL', 'AMZN', 'TSLA', 'INTC', 'META', 'NVDA', 'AMD']
    run_backtest(start_date='2025-04-06', end_date='2026-04-18', tickers=tickers)


if __name__ == "__main__":
    main()