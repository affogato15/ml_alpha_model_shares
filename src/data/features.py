import pandas as pd
import numpy as np
import logging
from src.logger_config import setup_logging
setup_logging()
logger = logging.getLogger(__name__)

def add_returns(df, col="Close"):
    df["return_5"] = df[col].pct_change(5)
    df["return_20"] = df[col].pct_change(20)
    return df

def add_volatility(df):
    vol_short = df["Close"].pct_change().rolling(10).std()
    vol_long = df["Close"].pct_change().rolling(50).std()

    df["vol_ratio"] = vol_short / (vol_long + 1e-8)
    return df

def add_trend(df, col="Close"):
    df["ema_20"] = df[col].ewm(span=20).mean()
    df["ema_50"] = df[col].ewm(span=50).mean()
    df["ema_200"] = df[col].ewm(span=200).mean()

    df["trend_short"] = np.sign(df[col] - df["ema_20"])
    df["trend_mid"] = np.sign(df[col] - df["ema_50"])
    df["trend_long"] = np.sign(df[col] - df["ema_200"])

    return df

def add_macro_features(df, ticker):
    df.columns = df.columns.get_level_values(0)
    df = df.sort_values(by=["Date"], ascending=True)

    df = add_trend(df)
    df = add_returns(df)
    df = add_volatility(df)

    index_map = {
                    "^GSPC": "spx",
                    "^IXIC": "ndx"
                }
    idx = index_map[ticker]
    df = df.rename(columns={
        "trend_long": f"{idx}_trend_long",
        "return_20": f"{idx}_return_20",
        "vol_ratio": f"{idx}_vol_ratio"
    })

    return df

def add_asset_features(df, df_spx, df_ndx, target_period = 10, vol_norm_target = False, tail_quant = 0.75, class_threshold = 0.7, add_target = True):

    df = df.sort_values(by=["Date"], ascending=True)
    df["sma_20"] = df["Close"].rolling(20).mean()
    df["sma_50"] = df["Close"].rolling(50).mean()
    df["sma_200"] = df["Close"].rolling(200).mean()

    close = df["Close"].squeeze()
    df["trend_short"] = close / df["sma_20"] - 1
    df["trend_mid"] = close / df["sma_50"] - 1
    df["trend_long"] = close / df["sma_200"] - 1

    df["return_5"] = df["Close"].pct_change(5)
    df["return_20"] = df["Close"].pct_change(20)

    returns = df["Close"].pct_change()

    df["vol_14"] = returns.rolling(14).std() * np.sqrt(252)
    df["vol_1y"] = returns.rolling(252).std() * np.sqrt(252)

    df["vol_ratio"] = df["vol_14"] / df["vol_1y"]

    df["price_z_score"] = (df["Close"] - df["Close"].rolling(20).mean()) / df["Close"].rolling(20).std()

    df["volume_z_score"] = (
        df["Volume"] - df["Volume"].rolling(20).mean()
    ) / df["Volume"].rolling(20).std()

    rolling_mean = df["Close"].rolling(20).mean()
    rolling_std = df["Close"].rolling(20).std()

    df["band_position"] = (df["Close"] - (rolling_mean - 2 * rolling_std)) / (4 * rolling_std)

    df["trend_sum"] = df["trend_short"] + df["trend_mid"] + df["trend_long"]
    df["momentum_diff"] = df["return_5"] - df["return_20"]
    df["return_5_vol_adj"] = df["return_5"] / (df["vol_14"] + 1e-6)

    df = df.merge(df_spx[["Date", "spx_trend_long", "spx_return_20", "spx_vol_ratio"]], on="Date", how="left")
    df = df.merge(df_ndx[["Date", "ndx_trend_long", "ndx_return_20"]], on="Date", how="left")

    df["asset_vs_spx_return_20"] = df["return_20"] - df["spx_return_20"]
    df["asset_vs_ndx_return_20"] = df["return_20"] - df["ndx_return_20"]

    df["market_regime"] = (
                                (df["spx_trend_long"] > 0).astype(int) -
                                (df["spx_trend_long"] < 0).astype(int)
                            )
    if add_target:
        df['target'] = df.Close.shift(-target_period)/df.Close - 1

        if vol_norm_target == True:
            future_ret = df.Close.shift(-target_period) / df.Close - 1
            df["target"] = future_ret / (df["vol_14"] / np.sqrt(252) + 1e-6)

        tail_thr = df["target"].abs().quantile(tail_quant)
        df["train_selected"] = df["target"].abs() > tail_thr

        class_thr = df[df["train_selected"]]["target"].abs().quantile(class_threshold)

        df["target_cls"] = 1
        df.loc[df["target"] <= -class_thr, "target_cls"] = 0
        df.loc[df["target"] >= class_thr, "target_cls"] = 2
        df.loc[df["target"].isna(), "target_cls"] = np.nan


    exclude = ["Open", "High", "Low", "Volume", 'sma_20', 'sma_50', 'sma_200']
    nums = df.drop(columns = exclude) #.dropna()
    nums_cols = [col for col in nums.columns.tolist() if col != 'Date']
    nums[nums_cols] = nums[nums_cols].round(4)
    nums['Date'] = pd.to_datetime(nums['Date'])
    return nums