from src.data.features_pipeline import build_macro_features, add_all_tickers_features
from src.settings import BASE_DIR, CONFIGS_DIR
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pyarrow
from dash import Dash, dcc, html, Input, Output
import yaml
import json
from datetime import date, timedelta
from src.data.load_data import load_all_data
from src.ml.model import xgb_predict
import logging
from src.logger_config import setup_logging
from src.trade.model_account import create_account
from src.trade.evaluate_strategy import manage_single_ticker_account

import plotly.io as pio
pio.renderers.default = "browser"

setup_logging()
logger = logging.getLogger(__name__)



if __name__ == "__main__":
    raw_data_path = BASE_DIR / 'data'
    asset_features_config_path = CONFIGS_DIR / "asset_features.yaml"
    macro_features_path = BASE_DIR / "features"
    features_path = macro_features_path
    model_save_path = BASE_DIR / 'models'
    ml_config_path = CONFIGS_DIR / "ml.yaml"
    predictions_path = BASE_DIR / 'predictions'
    config_path = CONFIGS_DIR / "assets.yaml"
    account_path = BASE_DIR / 'accounts'
    with open(config_path) as f:
        assets_config = yaml.safe_load(f)
    with open(asset_features_config_path) as f:
        asset_features_config = yaml.safe_load(f)
    tickers = assets_config["tickers"]

    end_date = date.today()
    start_date = '2026-04-24'
    dates_range = pd.date_range(start_date, end_date)

    accounts = {
        ticker: create_account(initial_deposit=10)
        for ticker in tickers
    }

    account_history = {ticker: [] for ticker in tickers}
    initial_prices = {}

    for date in dates_range:
        load_all_data(config_path, date - timedelta(days=300), date + timedelta(days=1))
        build_macro_features(raw_data_path)
        add_all_tickers_features(config_path, asset_features_config_path, raw_data_path, macro_features_path)

        for ticker in tickers:
            print(ticker, date)
            pred_df = pd.read_csv(features_path / f"features_{ticker}.csv", parse_dates=['Date'])
            pred_df = pred_df[pred_df.Date == date]
            if pred_df.empty:
                continue
            y_pred = xgb_predict(pred_df, ticker, model_save_path)
            tick_pred = pred_df[['Date', 'Close']].copy()
            tick_pred[['class_0', 'class_1', 'class_2']] = y_pred
            accounts[ticker] = manage_single_ticker_account(ticker, accounts[ticker], tick_pred,
                                                            asset_features_config_path)


            score_value = (tick_pred["class_2"] - tick_pred["class_0"]).iloc[0]
            thr = asset_features_config[ticker]['ml_pred_score_threshold']
            print(f'score: {score_value}, thr: {thr}')

            current_price = tick_pred["Close"].values[0]
            if ticker not in initial_prices and score_value >= thr:
                initial_prices[ticker] = current_price

            if ticker not in initial_prices:
                hold_equity = 10
            else:
                hold_equity = current_price / initial_prices[ticker] * 10

            account_history[ticker].append({
                                                "Date": date,
                                                "equity": accounts[ticker]["equity"],
                                                "hold_equity": hold_equity,
                                            })

            with open(account_path / f"account_{ticker}.json", "w") as f:
                json.dump(accounts[ticker], f, indent=4, default=str)

            with open(account_path / "account_history.json", "w") as f:
                json.dump(account_history, f, indent=4, default=str)


