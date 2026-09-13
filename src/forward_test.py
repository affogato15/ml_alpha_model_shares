import json
import yaml
import logging
from datetime import date, timedelta

import pandas as pd
import plotly.io as pio

from src.settings import BASE_DIR, CONFIGS_DIR
from src.logger_config import setup_logging
from src.data.load_data import load_all_data
from src.data.features_pipeline import build_macro_features, add_all_tickers_features
from src.ml.model import xgb_predict
from src.trade.model_account import create_account
from src.trade.evaluate_strategy import manage_single_ticker_account

pio.renderers.default = "browser"

setup_logging()
logger = logging.getLogger(__name__)


def run_forward_test(start_date, end_date=None, initial_deposit=10):
    raw_data_path = BASE_DIR / 'data'
    features_path = BASE_DIR / 'features'
    model_save_path = BASE_DIR / 'models'
    account_path = BASE_DIR / 'accounts'

    config_path = CONFIGS_DIR / "assets.yaml"
    asset_features_config_path = CONFIGS_DIR / "asset_features.yaml"

    with open(config_path) as f:
        assets_config = yaml.safe_load(f)
    with open(asset_features_config_path) as f:
        asset_features_config = yaml.safe_load(f)

    tickers = assets_config["tickers"]

    if end_date is None:
        end_date = date.today()
    dates_range = pd.date_range(start_date, end_date)

    load_start = pd.Timestamp(assets_config["start_date"])
    load_end = pd.Timestamp(end_date) + timedelta(days=1)
    load_all_data(config_path, load_start, load_end)
    build_macro_features(raw_data_path)
    add_all_tickers_features(config_path, asset_features_config_path, raw_data_path, features_path)

    accounts = {ticker: create_account(initial_deposit=initial_deposit) for ticker in tickers}
    account_history = {ticker: [] for ticker in tickers}
    initial_prices = {}
    market_initial_prices = {}

    for current_date in dates_range:
        for ticker in tickers:
            logger.info(f"{ticker} {current_date}")
            pred_df = pd.read_csv(features_path / f"features_{ticker}.csv", parse_dates=['Date'])
            pred_df = pred_df[pred_df.Date == current_date]
            if pred_df.empty:
                continue

            y_pred = xgb_predict(pred_df, ticker, model_save_path)
            tick_pred = pred_df[['Date', 'Close']].copy()
            tick_pred[['class_0', 'class_1', 'class_2']] = y_pred

            accounts[ticker] = manage_single_ticker_account(
                ticker, accounts[ticker], tick_pred, asset_features_config_path
            )

            score_value = (tick_pred["class_2"] - tick_pred["class_0"]).iloc[0]
            thr = asset_features_config[ticker]['ml_pred_score_threshold']
            logger.info(f'score: {score_value}, thr: {thr}')

            current_price = tick_pred["Close"].values[0]
            if ticker not in initial_prices and score_value >= thr:
                initial_prices[ticker] = current_price

            if ticker not in initial_prices:
                signal_hold_equity = initial_deposit
            else:
                signal_hold_equity = current_price / initial_prices[ticker] * initial_deposit

            if ticker not in market_initial_prices:
                market_initial_prices[ticker] = current_price
            market_hold_equity = current_price / market_initial_prices[ticker] * initial_deposit

            account_history[ticker].append({
                "Date": current_date,
                "equity": accounts[ticker]["equity"],
                "signal_hold_equity": signal_hold_equity,
                "market_hold_equity": market_hold_equity,
            })

            with open(account_path / f"account_{ticker}.json", "w") as f:
                json.dump(accounts[ticker], f, indent=4, default=str)

            with open(account_path / "account_history.json", "w") as f:
                json.dump(account_history, f, indent=4, default=str)

    return accounts, account_history


def main():
    run_forward_test(start_date='2026-04-24')


if __name__ == "__main__":
    main()