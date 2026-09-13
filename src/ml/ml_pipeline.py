import pandas as pd
import yaml
import logging

from src.settings import BASE_DIR, CONFIGS_DIR
from src.logger_config import setup_logging
from src.ml.model import train_test_split, xgb_train, xgb_predict
from src.data.features import add_asset_features
from src.ml.evaluate_classifier import evaluate_signal_quality, plot_signal_quality

import plotly.io as pio
pio.renderers.default = "browser"

setup_logging()
logger = logging.getLogger(__name__)


def train_and_evaluate_ticker(
    ticker,
    spx_df,
    ndx_df,
    ticker_feature_config,
    ml_config,
    raw_data_path,
    model_save_path,
    predictions_path,
    train=True,
    plot=True,
):
    raw_df = pd.read_csv(f"{raw_data_path}/raw_data_{ticker}.csv", skiprows=[1], parse_dates=["Date"])

    logger.info(f"Parameters for {ticker} features:\n {ticker_feature_config}")

    features_df = add_asset_features(
        raw_df, spx_df, ndx_df,
        target_period=ticker_feature_config['target_period'],
        vol_norm_target=ticker_feature_config['vol_norm_target'],
        tail_quant=ticker_feature_config['tail_quant'],
        class_threshold=ticker_feature_config['class_threshold'],
        add_target=True,
    )

    X_train, y_train, X_valid, y_valid, X_test, y_test = train_test_split(
        features_df, ml_config['train_date'], ml_config['valid_date']
    )
    X_test = X_test.sort_values("Date").reset_index(drop=True)
    X_valid = X_valid.sort_values("Date").reset_index(drop=True)

    if train:
        xgb_train(X_train, y_train, X_valid, y_valid, model_save_path, ticker)

    test_prediction = xgb_predict(X_test, ticker, model_save_path)
    tick_pred = X_test[['Date', 'Close']].copy()
    tick_pred[['class_0', 'class_1', 'class_2']] = test_prediction
    tick_pred.to_csv(f"{predictions_path}/predictions_{ticker}.csv", index=False)

    valid_prediction = xgb_predict(X_valid, ticker, model_save_path)
    summary_df, trades_by_threshold, hold_pnl = evaluate_signal_quality(
        X_valid, valid_prediction, ticker_feature_config['target_period']
    )
    max_score_thr = summary_df[
        summary_df.total_equity == summary_df.total_equity.max()
    ]["threshold"].round(2).values[0]

    if plot:
        plot_signal_quality(summary_df, X_valid, trades_by_threshold, ticker, hold_pnl, max_score_thr)

    return summary_df, trades_by_threshold, hold_pnl, max_score_thr


def run_full_pipeline(train=True, plot=True):
    model_save_path = BASE_DIR / 'models'
    features_path = BASE_DIR / 'features'
    raw_data_path = BASE_DIR / 'data'
    predictions_path = BASE_DIR / 'predictions'

    assets_config_path = CONFIGS_DIR / "assets.yaml"
    ml_config_path = CONFIGS_DIR / "ml.yaml"
    feature_config_path = CONFIGS_DIR / "asset_features.yaml"

    with open(ml_config_path) as f:
        ml_config = yaml.safe_load(f)
    with open(assets_config_path) as f:
        assets_config = yaml.safe_load(f)
    with open(feature_config_path) as f:
        feature_config = yaml.safe_load(f)

    spx_df = pd.read_csv(f"{features_path}/features_^GSPC.csv", skiprows=[1], parse_dates=["Date"])
    ndx_df = pd.read_csv(f"{features_path}/features_^IXIC.csv", skiprows=[1], parse_dates=["Date"])

    for ticker in assets_config['tickers']:
        ticker_feature_config = feature_config.get(ticker, feature_config["default"])
        train_and_evaluate_ticker(
            ticker=ticker,
            spx_df=spx_df,
            ndx_df=ndx_df,
            ticker_feature_config=ticker_feature_config,
            ml_config=ml_config,
            raw_data_path=raw_data_path,
            model_save_path=model_save_path,
            predictions_path=predictions_path,
            train=train,
            plot=plot,
        )


def main():
    run_full_pipeline(train=True, plot=True)


if __name__ == "__main__":
    main()