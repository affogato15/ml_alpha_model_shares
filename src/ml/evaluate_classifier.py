import pandas as pd
import json
import numpy as np
from src.settings import BASE_DIR, CONFIGS_DIR
import yaml
import logging
from src.logger_config import setup_logging
from src.ml.model import train_test_split, xgb_train
from src.data.features_pipeline import add_asset_features
from src.ml.model import xgb_predict
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots
pio.renderers.default = "browser"

setup_logging()
logger = logging.getLogger(__name__)



def evaluate_signal_quality(
    X_test: pd.DataFrame,
    y_pred_proba,
    target_period: int,
    date_col: str = "Date",
    close_col: str = "Close",
    threshold_min: float = 0.0,
    threshold_max: float = 0.99,
    threshold_step: float = 0.01,
) -> tuple[pd.DataFrame, dict[float, pd.DataFrame], float]:

    df = X_test.copy().reset_index(drop=True)

    if len(y_pred_proba) != len(df):
        raise ValueError("len(y_pred_proba) must match len(X_test)")

    if y_pred_proba.shape[1] != 3:
        raise ValueError("y_pred_proba must have 3 columns: class_0, class_1, class_2")

    if target_period <= 0:
        raise ValueError("target_period must be > 0")

    df[date_col] = pd.to_datetime(df[date_col])

    if not df[date_col].is_monotonic_increasing:
        raise ValueError("X_test must be sorted by Date BEFORE predict_proba")

    df["proba_down"] = y_pred_proba[:, 0]
    df["proba_flat"] = y_pred_proba[:, 1]
    df["proba_up"] = y_pred_proba[:, 2]

    # основной directional score
    df["score"] = df["proba_up"] - df["proba_down"]

    thresholds = np.arange(threshold_min, threshold_max + 1e-12, threshold_step)

    summary = []
    trades_by_threshold = {}

    n = len(df)

    for thr in thresholds:
        trades = []
        i = 0

        while i < n - target_period:
            score = df.loc[i, "score"]

            if pd.notna(score) and score >= thr:
                exit_idx = i + target_period

                entry_price = df.loc[i, close_col]
                exit_price = df.loc[exit_idx, close_col]

                if pd.isna(entry_price) or pd.isna(exit_price) or entry_price <= 0:
                    i += 1
                    continue

                trade_ret = exit_price / entry_price - 1.0

                trades.append({
                    "entry_idx": i,
                    "exit_idx": exit_idx,
                    "entry_date": df.loc[i, date_col],
                    "exit_date": df.loc[exit_idx, date_col],
                    "entry_price": entry_price,
                    "exit_price": exit_price,
                    "proba_down": df.loc[i, "proba_down"],
                    "proba_flat": df.loc[i, "proba_flat"],
                    "proba_up": df.loc[i, "proba_up"],
                    "score": score,
                    "threshold": float(thr),
                    "trade_ret": trade_ret,
                    "bars_held": target_period,
                    "calendar_days_held": (df.loc[exit_idx, date_col] - df.loc[i, date_col]).days,
                })

                i += target_period + 1
            else:
                i += 1

        trades_df = pd.DataFrame(trades)
        trades_by_threshold[round(float(thr), 10)] = trades_df

        if trades_df.empty:
            summary.append({
                "threshold": float(thr),
                "n_trades": 0,
                "hit_rate": np.nan,
                "mean_trade_pnl": np.nan,
                "median_trade_pnl": np.nan,
                "std_trade_pnl": np.nan,
                "sharpe_like": np.nan,
                "total_pnl_sum": 0.0,
                "total_equity": 1.0,
                "total_pnl_compound": 0.0,
                "avg_score": np.nan,
                "avg_proba_up": np.nan,
                "avg_proba_down": np.nan,
                "avg_proba_flat": np.nan,
            })
            continue

        mean_trade_pnl = trades_df["trade_ret"].mean()
        std_trade_pnl = trades_df["trade_ret"].std()
        total_equity = (1.0 + trades_df["trade_ret"]).prod()

        summary.append({
            "threshold": float(thr),
            "n_trades": len(trades_df),
            "hit_rate": (trades_df["trade_ret"] > 0).mean(),
            "mean_trade_pnl": mean_trade_pnl,
            "median_trade_pnl": trades_df["trade_ret"].median(),
            "std_trade_pnl": std_trade_pnl,
            "sharpe_like": mean_trade_pnl / (std_trade_pnl + 1e-9),
            "total_pnl_sum": trades_df["trade_ret"].sum(),
            "total_equity": total_equity,
            "total_pnl_compound": total_equity - 1.0,
            "avg_score": trades_df["score"].mean(),
            "avg_proba_up": trades_df["proba_up"].mean(),
            "avg_proba_down": trades_df["proba_down"].mean(),
            "avg_proba_flat": trades_df["proba_flat"].mean(),
        })

    hold_pnl = df[close_col].iloc[-1] / df[close_col].iloc[0] - 1.0

    return pd.DataFrame(summary), trades_by_threshold, hold_pnl



def plot_signal_quality(
    results: pd.DataFrame,
    X_test: pd.DataFrame,
    trades_by_threshold: dict,
    ticker,
    hold_pnl,
    selected_threshold: float,
    date_col: str = "Date",
    close_col: str = "Close",
) -> None:
    x = X_test.copy()
    x[date_col] = pd.to_datetime(x[date_col])
    x = x.sort_values(date_col).reset_index(drop=True)
    x['hold_equity'] = x[close_col] / x[close_col].values[0]
    thr_key = round(float(selected_threshold), 10)
    trades = trades_by_threshold.get(thr_key, pd.DataFrame()).copy()

    if not trades.empty:
        trades["entry_date"] = pd.to_datetime(trades["entry_date"])
        trades["exit_date"] = pd.to_datetime(trades["exit_date"])

        equity_points = []
        equity = 1.0

        for _, row in trades.iterrows():
            equity_points.append({
                "Date": row["entry_date"],
                "equity": equity,
                "event": "before_buy"
            })
            equity *= (1.0 + row["trade_ret"])
            equity_points.append({
                "Date": row["exit_date"],
                "equity": equity,
                "event": "after_sell"
            })

        equity_df = pd.DataFrame(equity_points).sort_values("Date")
    else:
        equity_df = pd.DataFrame(columns=["Date", "equity", "event"])

    fig = make_subplots(
        rows=2,
        cols=2,
        specs=[
            [{"secondary_y": False}, {"secondary_y": True}],
            [{"secondary_y": False}, {"secondary_y": True}],
        ],
        subplot_titles=(
            "Hit rate by threshold",
            f"Price / Trades / Equity at threshold={selected_threshold:.2f}",
            "Sharpe-like by threshold",
            f"Total Equity & Trades Count (Hold PnL = {round(hold_pnl, 2)})",
        ),
        horizontal_spacing=0.10,
        vertical_spacing=0.14,
    )

    # (1,1) Hit rate
    fig.add_trace(
        go.Scatter(
            x=results["threshold"],
            y=results["hit_rate"],
            mode="lines",
            name="Hit rate",
        ),
        row=1, col=1
    )

    # (1,2) Price
    fig.add_trace(
        go.Scatter(
            x=x[date_col],
            y=x[close_col],
            mode="lines",
            name="Price",
        ),
        row=1, col=2,
        secondary_y=False
    )
    # hold_pnl
    fig.add_trace(
        go.Scatter(
            x=x[date_col],
            y=x['hold_equity'],
            mode="lines",
            name="Hold equity",
        ),
        row=1, col=2,
        secondary_y=True
    )

    # (1,2) Buy markers
    if not trades.empty:
        fig.add_trace(
            go.Scatter(
                x=trades["entry_date"],
                y=trades["entry_price"],
                mode="markers",
                name="Buy",
                marker=dict(
                    color="green",
                    symbol="triangle-up",
                    size=10
                ),
            ),
            row=1, col=2,
            secondary_y=False
        )

        # (1,2) Sell markers
        fig.add_trace(
            go.Scatter(
                x=trades["exit_date"],
                y=trades["exit_price"],
                mode="markers",
                name="Sell",
                marker=dict(
                    color="red",
                    symbol="triangle-down",
                    size=10
                ),
            ),
            row=1, col=2,
            secondary_y=False
        )

    # (1,2) Equity curve on secondary Y
    if not equity_df.empty:
        fig.add_trace(
            go.Scatter(
                x=equity_df["Date"],
                y=equity_df["equity"],
                mode="lines+markers",
                name="Equity",
            ),
            row=1, col=2,
            secondary_y=True
        )

    # (2,1) Sharpe-like
    fig.add_trace(
        go.Scatter(
            x=results["threshold"],
            y=results["sharpe_like"],
            mode="lines",
            name="Sharpe-like",
        ),
        row=2, col=1,
        secondary_y=False
    )


    # (2,2) Total Equity
    fig.add_trace(
        go.Scatter(
            x=results["threshold"],
            y=results["total_equity"],
            mode="lines",
            name="Total Equity",
        ),
        row=2, col=2,
        secondary_y=False
    )

    fig.add_trace(
        go.Scatter(
            x=results["threshold"],
            y=results["n_trades"],
            mode="lines",
            name="Trades count",
        ),
        row=2, col=2,
        secondary_y=True
    )


    # optional vertical line for selected threshold
    for r, c in [(1, 1), (2, 1), (2, 2)]:
        fig.add_vline(
            x=selected_threshold,
            line_dash="dash",
            line_color="black",
            row=r,
            col=c
        )

    fig.update_xaxes(title_text="Score threshold", row=1, col=1)
    fig.update_yaxes(title_text="Hit rate", row=1, col=1)

    fig.update_xaxes(title_text="Date", row=1, col=2)
    fig.update_yaxes(title_text="Price", row=1, col=2, secondary_y=False)
    fig.update_yaxes(title_text="Equity", row=1, col=2, secondary_y=True)

    fig.update_xaxes(title_text="Score threshold", row=2, col=1)
    fig.update_yaxes(title_text="Sharpe-like", row=2, col=1)

    fig.update_xaxes(title_text="Score threshold", row=2, col=2)
    fig.update_yaxes(title_text="Total Equity", row=2, col=2, secondary_y=False)
    fig.update_yaxes(title_text="Trades count", row=2, col=2, secondary_y=True)

    fig.update_layout(
        height=800,
        width=1400,
        template="plotly_white",
        title_text=f"Signal quality diagnostics: {ticker}",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        ),
    )

    fig.show()

if __name__ == "__main__":
    model_save_path = BASE_DIR / 'models'
    features_path = BASE_DIR / 'features'
    assets_config_path = CONFIGS_DIR / "assets.yaml"
    ml_config_path = CONFIGS_DIR / "ml.yaml"
    raw_data_path = BASE_DIR / "data"
    feature_config_path = CONFIGS_DIR / "asset_features.yaml"

    with open(ml_config_path) as f:
        ml_config = yaml.safe_load(f)

    train_date, valid_date = ml_config['train_date'], ml_config['valid_date']

    with open(assets_config_path) as f:
        assets_config = yaml.safe_load(f)


    tickers = assets_config['tickers']

    ticker = 'PG'

    spx_df = pd.read_csv(f"{features_path}/features_^GSPC.csv", skiprows=[1], parse_dates=["Date"])
    ndx_df = pd.read_csv(f"{features_path}/features_^IXIC.csv", skiprows=[1], parse_dates=["Date"])
    raw_df = pd.read_csv(f"{raw_data_path}/raw_data_{ticker}.csv", skiprows=[1], parse_dates=["Date"])

    with open(feature_config_path) as f:
        feature_config = yaml.safe_load(f)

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

    y_pred = xgb_predict(X_test, ticker, model_save_path)

    summary_df, trades_by_threshold, hold_pnl = evaluate_signal_quality(X_test, y_pred, ticker_feature_config['target_period'])
    max_thre = summary_df[summary_df.total_equity == summary_df.total_equity.max()]["threshold"].round(2).values[0]
    plot_signal_quality(summary_df, X_test, trades_by_threshold, ticker, hold_pnl, max_thre)







