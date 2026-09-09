from src.settings import BASE_DIR, CONFIGS_DIR
import yaml
from src.data.features import add_asset_features, add_macro_features
import pandas as pd
import logging
from src.logger_config import setup_logging
setup_logging()
logger = logging.getLogger(__name__)


def build_macro_features(raw_data_path):

    spx_raw_df = pd.read_csv(f"{raw_data_path}/raw_data_^GSPC.csv", skiprows=[1], parse_dates=["Date"])
    ndx_raw_df = pd.read_csv(f"{raw_data_path}/raw_data_^IXIC.csv", skiprows=[1], parse_dates=["Date"])
    spx_df = add_macro_features(spx_raw_df, ticker = '^GSPC')
    ndx_df = add_macro_features(ndx_raw_df, ticker = '^IXIC')
    spx_df.to_csv(f"{BASE_DIR}/features/features_{'^GSPC'}.csv")
    ndx_df.to_csv(f"{BASE_DIR}/features/features_{'^IXIC'}.csv")
    logger.info(f"Features for macro has been saved to {BASE_DIR}/data/")
    return spx_df, ndx_df



def add_single_ticker_features(ticker, raw_data_path, macro_features_path, feature_config_path, add_target=True):

    spx_df = pd.read_csv(f"{macro_features_path}/features_^GSPC.csv", skiprows=[1], parse_dates=["Date"])
    ndx_df = pd.read_csv(f"{macro_features_path}/features_^IXIC.csv", skiprows=[1], parse_dates=["Date"])
    raw_df = pd.read_csv(f"{raw_data_path}/raw_data_{ticker}.csv", skiprows=[1], parse_dates=["Date"])

    with open(feature_config_path) as f:
        feature_config = yaml.safe_load(f)

    ticker_feature_config = feature_config.get(ticker, feature_config["default"])
    logger.info(f"Parameters for {ticker} features:\n {ticker_feature_config}")
    feat_df = add_asset_features(raw_df, spx_df, ndx_df,
                                 target_period=ticker_feature_config['target_period'],
                                 vol_norm_target=ticker_feature_config['vol_norm_target'],
                                 tail_quant=ticker_feature_config['tail_quant'],
                                 class_threshold=ticker_feature_config['class_threshold'],
                                 add_target=add_target
                                 )
    save_path = BASE_DIR / "features"
    feat_df.to_csv(f"{save_path}/features_{ticker}.csv", index=False)
    logger.info(f"Features for {ticker} has been saved to {save_path}/features_{ticker}.csv")
    return feat_df

def add_all_tickers_features(config_path, feature_config_path, raw_data_path, macro_features_path):

    with open(config_path) as f:
        config = yaml.safe_load(f)

    tickers = config["tickers"]
    all_ticker_df = pd.DataFrame()
    for ticker in tickers:
        df = add_single_ticker_features(ticker, raw_data_path, macro_features_path, feature_config_path)
        all_ticker_df = pd.concat([all_ticker_df, df])

    return all_ticker_df




def main():
    config_path = CONFIGS_DIR / "assets.yaml"
    feature_config_path = CONFIGS_DIR / "asset_features.yaml"
    raw_data_path = BASE_DIR / "data"
    macro_features_path = BASE_DIR / "features"
    build_macro_features(raw_data_path)
    add_all_tickers_features(config_path, feature_config_path, raw_data_path, macro_features_path)


if __name__ == "__main__":
    main()

