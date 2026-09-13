from src.settings import BASE_DIR, CONFIGS_DIR
import yaml
import pandas as pd
import yfinance as yf
import logging
from src.logger_config import setup_logging
setup_logging()
logger = logging.getLogger(__name__)


def load_ticker(ticker, start, end, interval = '1d'):

    data = yf.download(ticker,  start=start, end=end, interval=interval)
    df = pd.DataFrame(data).reset_index()
    df["Date"] = df["Date"].dt.strftime("%Y-%m-%d")
    df["Date"] = pd.to_datetime(df["Date"])
    df["Ticker"] = ticker

    logger.info(f"Raw data for {ticker} has been loaded")

    return df

def load_all_data(config_path, start_date, end_date):

    with open(config_path) as f:
        config = yaml.safe_load(f)

    tickers = config["tickers"] + config["macro_tickers"]
    interval = config["timeframe"]
    logger.info(f"Loading data from {start_date} till {end_date} with interval {interval}\n")
    for ticker in tickers:
        ticker_raw_data = load_ticker(ticker, start_date, end_date, interval)
        ticker_raw_data.to_csv(f"{BASE_DIR}/data/raw_data_{ticker}.csv", index=False)
        logger.info(f"Data for {ticker} has been saved to {BASE_DIR}/data/raw_data_{ticker}.csv")




def main():
    config_path = CONFIGS_DIR / "assets.yaml"
    with open(config_path) as f:
        config = yaml.safe_load(f)
    load_all_data(config_path, config["start_date"], config["end_date"])


if __name__ == "__main__":
    main()

