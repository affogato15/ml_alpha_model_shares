import pandas as pd
import json
import numpy as np
from src.settings import BASE_DIR, CONFIGS_DIR
import yaml
import logging
from src.logger_config import setup_logging
from src.ml.model import train_test_split, xgb_train, xgb_predict
from src.data.features_pipeline import add_asset_features
from src.ml.evaluate_classifier import evaluate_signal_quality, plot_signal_quality
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots
pio.renderers.default = "browser"

setup_logging()
logger = logging.getLogger(__name__)

if __name__ == "__main__":
    model_save_path = BASE_DIR / 'models'
    features_path = BASE_DIR / 'features'
    assets_config_path = CONFIGS_DIR / "assets.yaml"
    ml_config_path = CONFIGS_DIR / "ml.yaml"
    raw_data_path = BASE_DIR / "data"
    feature_config_path = CONFIGS_DIR / "asset_features.yaml"
    predictions_path = BASE_DIR / "predictions"

    with open(ml_config_path) as f:
        ml_config = yaml.safe_load(f)
    with open(assets_config_path) as f:
        assets_config = yaml.safe_load(f)
    with open(feature_config_path) as f:
        feature_config = yaml.safe_load(f)

    spx_df = pd.read_csv(f"{features_path}/features_^GSPC.csv", skiprows=[1], parse_dates=["Date"])
    ndx_df = pd.read_csv(f"{features_path}/features_^IXIC.csv", skiprows=[1], parse_dates=["Date"])

    train_date, valid_date = ml_config['train_date'], ml_config['valid_date']
    tickers = assets_config['tickers']

    for ticker in tickers:

        raw_df = pd.read_csv(f"{raw_data_path}/raw_data_{ticker}.csv", skiprows=[1], parse_dates=["Date"])

        ticker_feature_config = feature_config.get(ticker, feature_config["default"])
        logger.info(f"Parameters for {ticker} features:\n {ticker_feature_config}")

        features_df = add_asset_features(raw_df, spx_df, ndx_df,
                                         target_period=ticker_feature_config['target_period'],
                                         vol_norm_target=ticker_feature_config['vol_norm_target'],
                                         tail_quant=ticker_feature_config['tail_quant'],
                                         class_threshold=ticker_feature_config['class_threshold'],
                                         add_target=True
                                         )
        X_train, y_train, X_valid, y_valid, X_test, y_test = train_test_split(features_df, train_date, valid_date)
        X_test = X_test.sort_values("Date").reset_index(drop=True)
        model, feature_columns = xgb_train(X_train, y_train, X_valid, y_valid, model_save_path, ticker)
        tick_prediction = xgb_predict(X_test, ticker, model_save_path)

        tick_pred = X_test[['Date', 'Close']]
        tick_pred[['class_0', 'class_1', 'class_2']] = tick_prediction
        tick_pred.to_csv(f"{predictions_path}/predictions_{ticker}.csv", index=False)

        summary_df, trades_by_threshold, hold_pnl = evaluate_signal_quality(X_test, tick_prediction, ticker_feature_config['target_period'])
        max_score_thr = summary_df[summary_df.total_equity == summary_df.total_equity.max()]["threshold"].round(2).values[0]

        plot_signal_quality(summary_df, X_test, trades_by_threshold, ticker, hold_pnl, max_score_thr)