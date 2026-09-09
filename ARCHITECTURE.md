# Architecture

A conceptual walkthrough of what the project does and how the pieces fit together. For install/run instructions see [README](./README.md).

## What this project does

Given daily OHLCV data for ~12 US stocks, predict whether each stock is more likely to move meaningfully **up, down, or sideways** over the next 2–4 weeks. Turn those predictions into trades, simulate a small account per ticker, and check whether the resulting strategy beats plain buy-and-hold.

For each ticker, on every trading day, the model outputs three probabilities:

    P(down)   P(flat)   P(up)

A single directional **score** is derived from them, and if the score crosses a per-ticker threshold, a long position is opened and held for a fixed number of days.

## The pipeline as a story

The project is a linear pipeline. Each stage writes to disk; the next stage reads from disk.

```
    yfinance
        │
        ▼
    data/*.csv                (1)  raw OHLCV
        │
        ▼
    features/*.csv            (2)  technical + macro features
        │
        ▼
    models/xgb_*.json         (3)  per-ticker XGBoost + feature list
        │
        ▼
    predictions/*.csv         (4)  class probabilities on the test slice
        │
        ▼
    accounts/*.json           (5)  simulated trades + equity per day
        │
        ▼
    dashboard (:8050)         (6)  visual comparison vs buy-and-hold
```

### 1. Download data

`src/data/load_data.py` pulls daily OHLCV for every ticker plus two macro indices — `^GSPC` (S&P 500) and `^IXIC` (NASDAQ) — into `data/raw_data_<ticker>.csv`. Run rarely, only when you want fresher data.

### 2. Feature engineering

`src/data/features.py` computes, for each row (= one trading day):

- **Trend** — where price stands relative to its 20 / 50 / 200-day moving averages.
- **Momentum** — 5- and 20-day returns, spread between them, volatility-adjusted return.
- **Volatility regime** — short-vs-long realized volatility ratio, price/volume z-scores.
- **Bollinger position** — how stretched price is inside its band.
- **Macro context** — the same trend / return / volatility features on SPX and NASDAQ, plus the asset's return spread vs each index, plus a simple bull/bear regime flag.

Every feature looks **only backwards** in time — no forward info leaks into inputs. Result: `features/features_<ticker>.csv`.

### 3. Train a model per ticker

`src/ml/model.py` + `src/ml/ml_pipeline.py`. Two conceptual pieces:

**Target construction.** For each row, compute the future return over `target_period` days. Then:

1. Keep only rows whose absolute future return is in the top `tail_quant` — the "extreme" tail. Idea: teach the model on cases where direction is unambiguous, not on noisy near-zero moves.
2. Inside that tail, pick class boundaries at the `class_threshold` quantile. Rows below → class **0 (down)**, above → class **2 (up)**, in between → class **1 (flat)**.

**Training.** Split by dates from `configs/ml.yaml` into train / valid / test. Fit XGBoost (multi-class, 200 trees, depth 4, lr 0.05, subsample 0.8). Save the model to `models/xgb_<ticker>.json` and its feature list to `xgb_metadata_<ticker>.json`.

### 4. Predict + threshold diagnostics

`src/ml/evaluate_classifier.py`. Load a trained model, produce class probabilities on the test slice, save to `predictions/predictions_<ticker>.csv`. Then, for a grid of thresholds `[0.00, 0.01, …, 0.99]`, simulate what would happen if we bought whenever `score >= threshold` and sold after `target_period` days. Produce a summary table (hit rate, Sharpe-like, total equity, trade count, per-threshold) and a 4-panel Plotly diagnostic to help pick a sensible threshold.

### 5. Walk-forward simulation

`src/forward_test.py` + `src/trade/`. Walk day-by-day from a start date up to today. On each day:

1. Fetch data up to that date.
2. Recompute features.
3. Run the **already-trained** model (no retraining) to get today's probabilities.
4. Apply the buy/hold/sell rule and update the account.
5. Append `{date, equity, hold_equity}` to the ticker's history.

The account state is written to `accounts/account_<ticker>.json` (full state + trade log). The per-day equity for every ticker is written to `accounts/account_history.json`.

### 6. Dashboard

`src/dashboard.py` — a Dash app on `:8050`. Reads `accounts/account_history.json`, plots strategy equity vs buy-and-hold, and shows the trade log for the selected ticker. Auto-refreshes every 2 seconds so you can watch a simulation live.

## Core vocabulary

**Score** — one number summarizing directional conviction:

    score = P(up) − P(down)

Positive → model leans up. `P(flat)` is not in the formula — it's the leftover mass that lowers both `P(up)` and `P(down)` when the model is uncertain.

**Threshold** — the score cutoff for opening a trade. Per-ticker, in `configs/asset_features.yaml` as `ml_pred_score_threshold`. Higher = fewer, more selective trades; lower = more trades, noisier.

**Target period** — the forecast horizon in days, and also the fixed holding period after a buy. Same number per ticker.

**Tail selection** — during training, only "significant" moves define classes and enter the fit. Concentrates training on cases where direction is clear.

**Timed exit** — no ML-based sell rule. Every buy leads to a sell exactly `target_period` days later.

## Two ways to look at results

**Static evaluation** (steps 3–4). The 4-panel diagnostic in `evaluate_classifier.plot_signal_quality` shows hit rate, Sharpe-like, total equity, and trade count as functions of threshold. Use this to pick or sanity-check `ml_pred_score_threshold`.

**Walk-forward simulation** (steps 5–6). The dashboard shows how the strategy would have behaved day-by-day, updating with fresh data. Compare the strategy equity curve to `hold_equity` (buy-and-hold with the same starting deposit at the first signal date).

## Key design decisions

**Per-ticker models, not one pooled model.** Each stock gets its own XGBoost. Reason: different tickers behave differently (regime, volatility, macro sensitivity). Cost: each model sees ~1500 training rows instead of ~18k pooled.

**Classification, not regression.** Predicting direction is easier than predicting magnitude, and the trading rule needs a discrete decision anyway. Three classes let the model express uncertainty via `P(flat)`.

**Timed exit, no stop-loss.** Simple and testable — every position is a fixed-horizon bet matching the training horizon. Downside: no early exit when the signal reverses.

**Long-only.** `P(down)` contributes to the score but never triggers a short position. Half the potential alpha is unused.

**Static per-ticker thresholds.** After training, the threshold is a single hand-picked number per ticker. No dynamic thresholding by regime.

## Component map

| Module | Responsibility |
|---|---|
| `src/settings.py` | `BASE_DIR`, `CONFIGS_DIR` — paths |
| `src/logger_config.py` | Colorized console logging |
| `src/data/load_data.py` | Download OHLCV via yfinance |
| `src/data/features.py` | Per-row feature computation |
| `src/data/features_pipeline.py` | Orchestrate feature computation across tickers |
| `src/ml/model.py` | Train / save / load XGBoost + date-based split |
| `src/ml/ml_pipeline.py` | End-to-end train + predict + save + diagnostic plot |
| `src/ml/evaluate_classifier.py` | Per-threshold signal metrics + 4-panel diagnostic |
| `src/trade/model_account.py` | Account state, buy/sell/revalue with fees |
| `src/trade/evaluate_strategy.py` | Apply the buy/hold/sell rule to a prediction stream |
| `src/forward_test.py` | Day-by-day walk-forward simulation |
| `src/dashboard.py` | Dash UI over `accounts/account_history.json` |

## Configs

- **`configs/assets.yaml`** — tickers, macro tickers, date range, timeframe (`1d`).
- **`configs/ml.yaml`** — `train_date`, `valid_date`: split boundaries for train / valid / test.
- **`configs/asset_features.yaml`** — per-ticker parameters: `target_period`, `tail_quant`, `class_threshold`, `ml_pred_score_threshold`.

## Output locations

- `predictions/predictions_<ticker>.csv` — raw model output on the test slice: `Date, Close, class_0, class_1, class_2`.
- `accounts/account_<ticker>.json` — end-state of the simulated account + full `trade_log`.
- `accounts/account_history.json` — per-day equity for every ticker (consumed by the dashboard).
- `models/xgb_<ticker>.json` + `xgb_metadata_<ticker>.json` — trained model and its feature list.
