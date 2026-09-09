# ml_alpha_model

ML pipeline for daily direction signals on US stocks. Downloads OHLCV via `yfinance`, computes technical + macro features, trains a 3-class XGBoost (down / flat / up), simulates trading accounts, and visualizes results in a Dash dashboard.

For a conceptual walkthrough of what the pipeline does and why, see [ARCHITECTURE.md](./ARCHITECTURE.md).

## Layout

```
configs/         YAML: tickers, split dates, per-ticker thresholds
data/            raw OHLCV CSVs (yfinance)
features/        engineered datasets with indicators
models/          trained XGBoost models + feature metadata
predictions/     class probabilities on the test period
accounts/        simulated trading accounts + equity history

src/
  data/          data loading and feature engineering
  ml/            training, prediction, threshold diagnostics
  trade/         account state, buy/sell/hold simulation
  forward_test.py   day-by-day walk-forward simulation
  dashboard.py      Dash UI on :8050
```

## Setup

`uv` + Python 3.14+.

```bash
uv sync
source .venv/bin/activate
```

## Pipeline

Run in order:

```bash
# 1. Download OHLCV (tickers/dates from configs/assets.yaml)
python -m src.data.load_data

# 2. Compute features (macro + per-ticker)
python -m src.data.features_pipeline

# 3. Train models + predict + signal diagnostics
#    (overwrites models/xgb_*.json)
python -m src.ml.ml_pipeline

# 4. Walk-forward simulation (uses saved models, no retraining)
python -m src.forward_test

# 5. Dashboard (reads accounts/account_history.json)
python -m src.dashboard
```

Then open http://localhost:8050.

If models are already trained and you only need fresh predictions without retraining, skip step 3 — call `xgb_predict` from `src/ml/model.py` directly, or jump straight to step 4.

## Configs

- **`configs/assets.yaml`** — tickers, macro tickers (`^GSPC`, `^IXIC`), date range, timeframe.
- **`configs/ml.yaml`** — `train_date` and `valid_date`: split boundaries for train / valid / test.
- **`configs/asset_features.yaml`** — per ticker: `target_period` (forecast horizon in days), `tail_quant` and `class_threshold` (class boundaries), `ml_pred_score_threshold` (buy-signal cutoff).

## Signal logic

The model returns `P(down), P(flat), P(up)` per day.
Score: `score = P(up) − P(down)`.
Buy: `score >= ml_pred_score_threshold`.
Sell: after `target_period` days (timed exit only — no ML-based exit signal).
Fee: `0.1%` per trade (in `src/trade/model_account.py`).

## Gotchas

- **`src/ml/ml_pipeline.py`** and **`src/ml/evaluate_classifier.py:__main__`** retrain the models on every run.
- **Thresholds in `configs/asset_features.yaml`** were picked by visually inspecting metric plots on the test period → overfit to test.
- **`src/forward_test.py:55`** re-downloads 300 days of data on every simulated day (~1330 yfinance requests for 95 days instead of 14). Slow.
