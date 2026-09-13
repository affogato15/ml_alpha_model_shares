import json
import pandas as pd
import plotly.graph_objects as go

from dash import Dash, dcc, html, Input, Output, dash_table
from src.settings import BASE_DIR, CONFIGS_DIR
import yaml

account_path = BASE_DIR / "accounts"
history_path = account_path / "account_history.json"

with open(CONFIGS_DIR / "assets.yaml") as f:
    assets_config = yaml.safe_load(f)


def _tickers_with_trades():
    active = []
    for ticker in assets_config["tickers"]:
        acc_file = account_path / f"account_{ticker}.json"
        if not acc_file.exists():
            continue
        with open(acc_file) as f:
            acc = json.load(f)
        if acc.get("trade_log"):
            active.append(ticker)
    return active


tickers = ["TOTAL"] + _tickers_with_trades()

app = Dash(__name__)

app.layout = html.Div([
    html.H3("Equity dashboard"),

    dcc.Dropdown(
        id="ticker-dropdown",
        options=[{"label": t, "value": t} for t in tickers],
        value="TOTAL",
        clearable=False,
        style={"fontFamily": "Arial, sans-serif"}
    ),

    dcc.Graph(id="equity-graph"),

    html.H4("Trade log"),
    html.Div(id="trade-log"),

    dcc.Interval(
        id="interval",
        interval=2000,
        n_intervals=0
    )
])


@app.callback(
    Output("equity-graph", "figure"),
    Output("trade-log", "children"),
    Input("interval", "n_intervals"),
    Input("ticker-dropdown", "value")
)
def update_graph(_, ticker):
    fig = go.Figure()

    if not history_path.exists():
        return fig, html.Div("No data")

    with open(history_path, "r") as f:
        account_history = json.load(f)

    # -------- GRAPH --------
    if ticker == "TOTAL":
        first_trade_dates = {}
        for t in account_history.keys():
            acc_file = account_path / f"account_{t}.json"
            if not acc_file.exists():
                continue
            with open(acc_file) as f:
                acc = json.load(f)
            trade_log = acc.get("trade_log", [])
            if trade_log:
                first_trade_dates[t] = pd.to_datetime(trade_log[0]["date"])

        frames = []
        for t, rows in account_history.items():
            if not rows or t not in first_trade_dates:
                continue
            tmp = pd.DataFrame(rows)
            tmp["Date"] = pd.to_datetime(tmp["Date"])
            tmp = tmp[tmp["Date"] >= first_trade_dates[t]]
            if tmp.empty:
                continue
            tmp["Ticker"] = t
            frames.append(tmp)

        if not frames:
            return fig, html.Div("No trades")

        hist = pd.concat(frames)

        plot_df = hist.groupby("Date", as_index=False).agg(
            equity=("equity", "sum"),
            signal_hold_equity=("signal_hold_equity", "sum"),
            market_hold_equity=("market_hold_equity", "sum"),
        )

        all_frames = []
        for t, rows in account_history.items():
            if not rows:
                continue
            tmp = pd.DataFrame(rows)
            tmp["Date"] = pd.to_datetime(tmp["Date"])
            all_frames.append(tmp)

        naive_df = (
            pd.concat(all_frames)
            .groupby("Date", as_index=False)
            .agg(naive_hold_equity=("market_hold_equity", "sum"))
        )
        plot_df = plot_df.merge(naive_df, on="Date", how="left")

        title = "Equity dashboard: TOTAL"
    else:
        hist = pd.DataFrame(account_history.get(ticker, []))
        if hist.empty:
            return fig, html.Div("No trades")

        hist["Date"] = pd.to_datetime(hist["Date"])
        plot_df = hist
        title = f"Equity dashboard: {ticker}"

    fig.add_trace(go.Scatter(x=plot_df["Date"], y=plot_df["equity"], mode="lines", name="Strategy"))
    fig.add_trace(go.Scatter(x=plot_df["Date"], y=plot_df["market_hold_equity"], mode="lines", name="Hold from test start (active)"))
    if "naive_hold_equity" in plot_df.columns:
        fig.add_trace(go.Scatter(x=plot_df["Date"], y=plot_df["naive_hold_equity"], mode="lines", name="Naive equal-weight (all)"))

    fig.update_layout(
        width=1100,
        height=550,
        template="plotly_white",
        title_text=title,
        font=dict(family="Arial, Helvetica, sans-serif")
    )

    # -------- TRADE LOG --------
    if ticker == "TOTAL":
        all_trades = []
        for t in assets_config["tickers"]:
            acc_file = account_path / f"account_{t}.json"
            if not acc_file.exists():
                continue
            with open(acc_file, "r") as f:
                acc = json.load(f)
            for trade in acc.get("trade_log", []):
                all_trades.append({"Ticker": t, **trade})

        if not all_trades:
            return fig, html.Div("No trades yet")

        trades = pd.DataFrame(all_trades)
        trades["date"] = pd.to_datetime(trades["date"])
        trades = trades.sort_values("date").reset_index(drop=True)
        trades["date"] = trades["date"].dt.strftime("%Y-%m-%d")
    else:
        account_file = account_path / f"account_{ticker}.json"

        if not account_file.exists():
            return fig, html.Div("No trades yet")

        with open(account_file, "r") as f:
            account = json.load(f)

        trades = pd.DataFrame(account.get("trade_log", []))

        if trades.empty:
            return fig, html.Div("No trades yet")

        trades["date"] = pd.to_datetime(trades["date"]).dt.strftime("%Y-%m-%d")

    table = dash_table.DataTable(
        data=trades.to_dict("records"),
        columns=[{"name": c, "id": c} for c in trades.columns],
        page_size=10,
        style_table={"overflowX": "auto"},
        style_cell={"fontFamily": "Arial", "fontSize": "12px"}
    )

    return fig, table


if __name__ == "__main__":
    app.run(debug=True, port=8050)