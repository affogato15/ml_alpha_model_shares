from src.settings import BASE_DIR, CONFIGS_DIR
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pyarrow
import yaml
import logging
from src.logger_config import setup_logging
from src.trade.model_account import create_account, manage_account, revalue_account

import plotly.io as pio
pio.renderers.default = "browser"

setup_logging()
logger = logging.getLogger(__name__)



def manage_single_ticker_account(ticker, account, prediction, asset_features_config_path):
    prediction = prediction.copy()
    prediction["score"] = prediction["class_2"] - prediction["class_0"]

    with open(asset_features_config_path) as f:
        assets_config = yaml.safe_load(f)

    thr = assets_config[ticker]["ml_pred_score_threshold"]
    target_period = assets_config[ticker]["target_period"]

    if "in_position" not in account:
        account["in_position"] = account["current_shares"] > 0

    if "days_since_buy" not in account:
        account["days_since_buy"] = 0

    for _, row in prediction.iterrows():
        date = row["Date"]
        score = row["score"]
        price = row["Close"]

        if not account["in_position"]:
            if score >= thr:
                account = manage_account(account, action="buy", price=price, action_date=date)
                account["in_position"] = True
                account["days_since_buy"] = 0
            else:
                account = revalue_account(account, price)

        else:
            account["days_since_buy"] += 1

            if account["days_since_buy"] >= target_period:
                account = manage_account(account, action="sell", price=price, action_date=date)
                account["in_position"] = False
                account["days_since_buy"] = 0
            else:
                account = revalue_account(account, price)

    return account

if __name__ == "__main__":
    raw_data_path = BASE_DIR / 'data'
    asset_features_config_path = CONFIGS_DIR / "asset_features.yaml"
    macro_features_path = BASE_DIR / "features"
    features_path = macro_features_path
    model_save_path = BASE_DIR / 'models'
    ml_config_path = CONFIGS_DIR / "ml.yaml"
    predictions_path = BASE_DIR / 'predictions'
    config_path = CONFIGS_DIR / "assets.yaml"
    with open(config_path) as f:
        assets_config = yaml.safe_load(f)
    tickers = assets_config["tickers"]


    end_date = '2026-04-18'
    start_date = '2024-01-01'
    dates_range = pd.date_range('2025-04-06', end_date)


    all_tickers_account_history = pd.DataFrame()
    hold_pnl = 0
    predictions = pd.DataFrame()

    eq = 0
    tickers = ['AAPL', 'ADBE', 'UNH', 'MSFT', 'GOOGL', 'AMZN', 'TSLA', 'INTC', 'META', 'NVDA', 'AMD']
    for ticker in tickers:
        account = create_account(initial_deposit=100)
        prediction = pd.read_csv(predictions_path / f'predictions_{ticker}.csv', parse_dates=['Date'])

        ini_price = prediction.Close.values[0]
        account_history = []

        for n, date in enumerate(dates_range):

            if date in prediction.Date.unique().tolist():

                account = manage_single_ticker_account(ticker, account, prediction[prediction.Date==date], asset_features_config_path)
                hold_pnl_tick = prediction[prediction.Date == date].Close.values[0] / ini_price * 100
                account_history.append({'Date': date, 'hold_pnl': hold_pnl_tick, **account})


        eq += account['equity']

        account_history = pd.DataFrame(account_history)

        trade_log = pd.DataFrame(account['trade_log'])
        print(trade_log)
        buys, sells = trade_log[trade_log.action == 'buy'], trade_log[trade_log.action == 'sell']
        all_tickers_account_history = pd.concat([all_tickers_account_history, account_history])

        fig = make_subplots(specs=[[{"secondary_y": True}]])

        fig.add_trace(go.Scatter(
            x=account_history['Date'],
            y=account_history['equity'],
            mode='lines',
            name="Strategy PnL",

        ))

        fig.add_trace(go.Scatter(
            x=account_history['Date'],
            y=account_history['hold_pnl'] ,
            mode='lines',
            name="Hold PnL",

        ))

        fig.add_trace(
            go.Scatter(
                x=prediction['Date'],
                y=prediction['Close'],
                mode="lines",
                name="Price",
                ),
            secondary_y=True
            )



        fig.add_trace(
            go.Scatter(
                x=buys["date"],
                y=buys["price"],
                mode="markers",
                name="Buy",
                marker=dict(
                    color="green",
                    symbol="triangle-up",
                    size=10
                ),
            ),
            secondary_y=True
        )
        fig.add_trace(
            go.Scatter(
                x=sells["date"],
                y=sells["price"],
                mode="markers",
                name="Sell",
                marker=dict(
                    color="red",
                    symbol="triangle-down",
                    size=10
                ),
            ),
            secondary_y=True
        )

        fig.update_layout(
            width=1000,
            height=500,
            legend_title='Ticker',
            title_text=f"Diagnostics dashboard: {ticker}"
        )
        fig.update_yaxes(title_text="Price", secondary_y=True)
        fig.show()

    all_tickers_account_history = pd.DataFrame(all_tickers_account_history.groupby('Date')[['equity', 'hold_pnl']].sum()).reset_index()



    fig = make_subplots(specs=[[{"secondary_y": True}]])

    fig.add_trace(
        go.Scatter(
            x=all_tickers_account_history["Date"],
            y=all_tickers_account_history["equity"],
            mode="lines",
            name="Strategy PnL",
        ),
        secondary_y=False
    )

    fig.add_trace(
        go.Scatter(
            x=all_tickers_account_history["Date"],
            y=all_tickers_account_history["hold_pnl"],
            mode="lines",
            name="Hold PnL",
        ),
        secondary_y=False
    )

    fig.update_yaxes(title_text="Equity / Hold PnL", secondary_y=False)


    fig.update_layout(
        width=1000,
        height=500,
        legend_title="Ticker",
        title_text=f"Diagnostics dashboard: {ticker}"
    )

    fig.show()


