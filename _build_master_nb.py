#!/usr/bin/env python3
"""Generate 00_master_backtest_dashboard.ipynb with all cells."""
import json

def c(code_or_md, cell_type="code"):
    lines = (code_or_md if isinstance(code_or_md, list) else [code_or_md])
    src = [line if line.endswith("\n") else line + "\n" for line in lines]
    return {"cell_type": "markdown" if cell_type == "markdown" else "code", "source": src, "metadata": {}, "outputs": [] if cell_type == "code" else None, "execution_count": None}
def md(s):
    return c(s, "markdown")

cells = []

# --- Cell 0: Title
cells.append(md("""# Master Backtest Dashboard — Elemtum Quants

**Unified interactive dashboard:** Signals EDA + Portfolio EDA + state-driven ML configuration.

Run top-to-bottom. Use the **Refresh / Train & Backtest** button to load data and update all KPIs and plots."""))

# --- Cell 1: Imports and style
cells.append(c("""# ========== IMPORTS & STYLE ==========
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from io import StringIO
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

# Optional: plotly, ipywidgets, sklearn
try:
    import ipywidgets as widgets
    from ipywidgets import Layout, VBox, HBox, Accordion, Tab, Button, Output, HTML, Box
    from IPython.display import display, clear_output
    HAS_WIDGETS = True
except ImportError:
    HAS_WIDGETS = False
    print("Install ipywidgets for dashboard: pip install ipywidgets")

try:
    from sklearn.linear_model import LogisticRegression, Ridge, Lasso, ElasticNet, LinearRegression
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier, GradientBoostingRegressor
    from sklearn.svm import SVC, SVR
    from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
    from sklearn.neural_network import MLPClassifier, MLPRegressor
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import TimeSeriesSplit
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False

plt.rcParams.update({
    "figure.facecolor": "#1a1a1a",
    "axes.facecolor": "#1a1a1a",
    "axes.edgecolor": "#444",
    "axes.labelcolor": "#e0e0e0",
    "text.color": "#e0e0e0",
    "xtick.color": "#aaa",
    "ytick.color": "#aaa",
    "grid.color": "#333",
    "font.size": 10,
})
sns.set_style("darkgrid", {"grid.linestyle": ":", "axes.facecolor": "#1a1a1a"})

# Base path: support both workspace and /mnt/data
BASE_PATH = Path(".")
if not (BASE_PATH / "signals_ema7_2022-01-01_2026-01-31.csv").exists():
    BASE_PATH = Path("/mnt/data")
print("Base path:", BASE_PATH.resolve())"""))

# --- Cell 2: Column mapping
cells.append(c("""# ========== COLUMN MAPPING (robust fallbacks) ==========
SIGNALS_COL_MAP = {
    "ts": ["timestamp"],
    "coin": ["coin"],
    "open": ["open"], "high": ["high"], "low": ["low"], "close": ["close"],
    "ma": ["MA"], "ma_dev": ["MA_dev"], "close_ma_pct": ["close_ma_pct"], "zscore": ["Z-score"],
    "entry_time": ["entry_time"], "trade_exit_time": ["trade_exit_time"],
    "trading_outcome": ["trading_outcome"],
    "oc_pct": ["oc_pct"],
    "profit_target_1": ["profit_target_1"], "profit_target_2": ["profit_target_2"], "profit_target_3": ["profit_target_3"],
    "stop_loss": ["stop_loss"],
}
PORTFOLIO_COL_MAP = {
    "ts": ["timestamp"], "balance": ["portfolio_balance"], "coin": ["coin"],
    "entry_time": ["entry_time"], "entry_price": ["entry_price"], "exit_price": ["exit_price"],
    "invested": ["invested_amount"], "pnl": ["pnl"], "trading_outcome": ["trading_outcome"],
    "trading_return": ["trading_return"],
}

def _pick_col(df, keys):
    for k in keys:
        if k in df.columns:
            return k
    return None"""))

# --- Cell 3: load_signals
cells.append(c("""# ========== LOAD SIGNALS ==========
def load_signals(path, coin_filter=None, date_range=None, show_only_closed=True):
    path = Path(path)
    if not path.exists():
        return None, "File not found: " + str(path)
    try:
        df = pd.read_csv(path)
    except Exception as e:
        return None, str(e)
    ts_col = _pick_col(df, SIGNALS_COL_MAP["ts"])
    if not ts_col:
        return None, "No timestamp column"
    df[ts_col] = pd.to_datetime(df[ts_col], utc=True)
    for c in ["entry_time", "trade_exit_time"]:
        col = _pick_col(df, [c])
        if col:
            df[col] = pd.to_datetime(df[col], utc=True)
    if coin_filter and len(coin_filter) and "coin" in df.columns:
        df = df[df["coin"].isin(coin_filter)].copy()
    if date_range and len(date_range) == 2:
        t0, t1 = date_range[0], date_range[1]
        if t0: df = df[df[ts_col] >= pd.Timestamp(t0)]
        if t1: df = df[df[ts_col] <= pd.Timestamp(t1)]
    if show_only_closed and "trading_outcome" in df.columns:
        df = df[df["trading_outcome"].notna() & (df["trading_outcome"].astype(str).str.strip() != "")].copy()
    return df, None"""))

# --- Cell 4: load_portfolio
cells.append(c("""# ========== LOAD PORTFOLIO ==========
def load_portfolio(path, coin_filter=None, date_range=None):
    path = Path(path)
    if not path.exists():
        return None, "File not found: " + str(path)
    try:
        df = pd.read_csv(path)
    except Exception as e:
        return None, str(e)
    ts_col = _pick_col(df, PORTFOLIO_COL_MAP["ts"])
    if not ts_col:
        return None, "No timestamp column"
    df[ts_col] = pd.to_datetime(df[ts_col], utc=True)
    if _pick_col(df, ["entry_time"]):
        df["entry_time"] = pd.to_datetime(df["entry_time"], utc=True)
    if coin_filter and len(coin_filter) and "coin" in df.columns:
        df = df[df["coin"].isin(coin_filter)].copy()
    if date_range and len(date_range) == 2:
        t0, t1 = date_range[0], date_range[1]
        if t0: df = df[df[ts_col] >= pd.Timestamp(t0)]
        if t1: df = df[df[ts_col] <= pd.Timestamp(t1)]
    return df, None"""))

# --- Cell 5: compute_signal_metrics
cells.append(c("""# ========== SIGNAL METRICS ==========
def compute_signal_metrics(df_signals):
    if df_signals is None or len(df_signals) == 0:
        return {}
    out = {}
    if "trading_outcome" in df_signals.columns:
        s = df_signals["trading_outcome"].astype(str).str.lower()
        wins = s.str.contains("profit")
        out["total_trades"] = len(df_signals)
        out["wins"] = int(wins.sum())
        out["win_rate"] = wins.mean() if len(df_signals) else 0
    if "entry_time" in df_signals.columns and "trade_exit_time" in df_signals.columns:
        hold = (df_signals["trade_exit_time"] - df_signals["entry_time"]).dt.total_seconds() / 60
        hold = hold[hold >= 0]
        out["avg_holding_min"] = hold.mean() if len(hold) else np.nan
    return out"""))

# --- Cell 6: compute_portfolio_metrics
cells.append(c("""# ========== PORTFOLIO METRICS ==========
def compute_portfolio_metrics(df_pf, initial_capital=None, risk_free_rate=0.0):
    if df_pf is None or len(df_pf) == 0:
        return {}
    curve = df_pf.drop_duplicates(subset=["timestamp"], keep="last").sort_values("timestamp").set_index("timestamp")
    curve = curve[~curve.index.duplicated(keep="last")]
    if "portfolio_balance" not in curve.columns:
        return {}
    bal = curve["portfolio_balance"].dropna()
    if len(bal) < 2:
        return {}
    start_bal = float(bal.iloc[0])
    end_bal = float(bal.iloc[-1])
    if initial_capital is not None and initial_capital > 0:
        start_bal = initial_capital
    ret = bal.pct_change().fillna(0)
    days = (bal.index[-1] - bal.index[0]).total_seconds() / 86400
    if days < 1:
        days = 1
    # Resample to daily for Sharpe if needed
    ret_daily = bal.resample("1D").last().pct_change().dropna()
    periods_per_year = 365.0
    if len(ret_daily) > 1:
        vol = ret_daily.std() * np.sqrt(periods_per_year)
        excess = ret_daily.mean() * periods_per_year - risk_free_rate
        sharpe = excess / vol if vol > 0 else np.nan
        down = ret_daily.clip(upper=0)
        down_vol = down.std() * np.sqrt(periods_per_year) if down.std() > 0 else np.nan
        sortino = (ret_daily.mean() * periods_per_year - risk_free_rate) / down_vol if down_vol else np.nan
    else:
        sharpe = sortino = np.nan
    roi = (end_bal / start_bal - 1) if start_bal else np.nan
    cagr = (1 + roi) ** (365 / days) - 1 if roi is not None and not np.isnan(roi) else np.nan
    cummax = bal.cummax()
    dd = (bal - cummax) / cummax.replace(0, np.nan)
    max_dd = float(dd.min()) if len(dd) else np.nan
    calmar = cagr / abs(max_dd) if max_dd and not np.isnan(cagr) else np.nan
    out = {
        "roi": roi, "cagr": cagr, "sharpe": sharpe, "sortino": sortino,
        "max_drawdown": max_dd, "calmar": calmar,
        "start_balance": start_bal, "end_balance": end_bal, "days": days,
    }
    if "pnl" in df_pf.columns and "trading_outcome" in df_pf.columns:
        wins = df_pf["trading_outcome"].astype(str).str.lower().str.contains("profit")
        out["n_trades"] = len(df_pf)
        out["win_rate"] = wins.mean()
        gross_profit = df_pf.loc[wins, "pnl"].sum()
        gross_loss = abs(df_pf.loc[~wins, "pnl"].sum())
        out["profit_factor"] = gross_profit / gross_loss if gross_loss > 0 else np.inf
        out["avg_trade_pnl"] = df_pf["pnl"].mean()
        out["best_trade"] = df_pf["pnl"].max()
        out["worst_trade"] = df_pf["pnl"].min()
    return out"""))

# --- Cell 7: render_kpi_cards
cells.append(c("""# ========== KPI CARDS (HTML) ==========
def render_kpi_cards(metrics_pf, metrics_sig):
    m = metrics_pf or {}
    s = metrics_sig or {}
    def v(x, fmt=".2f", pct=False):
        if x is None or (isinstance(x, float) and np.isnan(x)):
            return "—"
        if pct:
            return f"{float(x)*100:.1f}%"
        if isinstance(x, float):
            return f"{x:{fmt}}"
        return str(x)
    cards = [
        ("Total ROI", v(m.get("roi"), ".2%", True) if isinstance(m.get("roi"), (int, float)) else v(m.get("roi"))),
        ("CAGR", v(m.get("cagr"), ".2%", True) if isinstance(m.get("cagr"), (int, float)) else v(m.get("cagr"))),
        ("Win Rate", v(m.get("win_rate"), ".1%", True) if isinstance(m.get("win_rate"), (int, float)) else v(m.get("win_rate"))),
        ("# Trades", str(m.get("n_trades", s.get("total_trades", "—")))),
        ("Profit Factor", v(m.get("profit_factor"))),
        ("Sharpe", v(m.get("sharpe"))),
        ("Sortino", v(m.get("sortino"))),
        ("Max DD", v(m.get("max_drawdown"), ".1%", True) if isinstance(m.get("max_drawdown"), (int, float)) else v(m.get("max_drawdown"))),
        ("Calmar", v(m.get("calmar"))),
        ("Avg Trade PnL", v(m.get("avg_trade_pnl"))),
        ("Best / Worst", f"{v(m.get('best_trade'))} / {v(m.get('worst_trade'))}"),
    ]
    html = '<div style="display:grid; grid-template-columns: repeat(auto-fill, minmax(140px, 1fr)); gap:10px; font-family: sans-serif;">'
    for title, val in cards:
        html += f'<div style="background:#2a2a2a; padding:12px; border-radius:8px; border:1px solid #444;">'
        html += f'<div style="color:#888; font-size:11px;">{title}</div>'
        html += f'<div style="color:#e0e0e0; font-size:18px; font-weight:bold;">{val}</div></div>'
    html += "</div>"
    return html"""))

# --- Cell 8: Z-score and plot helpers
cells.append(c("""# ========== Z-SCORE & PLOT HELPERS ==========
def apply_zscore_settings(df, zcol, deviation_length, z_range, clip_zscore):
    if df is None or zcol not in df.columns or deviation_length is None or deviation_length <= 0:
        return df
    d = df.copy()
    if deviation_length > 0:
        d["_roll_mean"] = d.groupby("coin", group_keys=False)[zcol].transform(lambda x: x.rolling(deviation_length, min_periods=1).mean())
        d["_roll_std"] = d.groupby("coin", group_keys=False)[zcol].transform(lambda x: x.rolling(deviation_length, min_periods=1).std())
        d["Z_rolled"] = (d[zcol] - d["_roll_mean"]) / d["_roll_std"].replace(0, np.nan)
    else:
        d["Z_rolled"] = d[zcol]
    if clip_zscore and z_range and len(z_range) == 2:
        d["Z_rolled"] = d["Z_rolled"].clip(z_range[0], z_range[1])
    return d

def plot_zscore_rolling(df, zcol_rolled="Z_rolled", z_range=None):
    if df is None or zcol_rolled not in df.columns:
        return
    fig, axes = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
    d = df.sort_values("timestamp").dropna(subset=[zcol_rolled])
    if len(d) > 5000:
        d = d.iloc[:: max(1, len(d)//3000)]
    axes[0].plot(d["timestamp"], d[zcol_rolled], color="#6ab0de", alpha=0.7, label="Z-score")
    if z_range and len(z_range) == 2:
        axes[0].axhline(z_range[0], color="#c75a5a", ls="--", label=f"Threshold {z_range[0]}")
        axes[0].axhline(z_range[1], color="#5ac75a", ls="--", label=f"Threshold {z_range[1]}")
    axes[0].set_ylabel("Z-score"); axes[0].legend(); axes[0].set_title("Rolling Z-score")
    axes[1].hist(d[zcol_rolled].dropna(), bins=60, color="#2d5a7b", alpha=0.8, edgecolor="#1a3a52", density=True)
    if z_range and len(z_range) == 2:
        axes[1].axvline(z_range[0], color="#c75a5a", ls="--"); axes[1].axvline(z_range[1], color="#5ac75a", ls="--")
    axes[1].set_xlabel("Z-score"); axes[1].set_ylabel("Density"); axes[1].set_title("Z-score distribution")
    plt.tight_layout(); plt.show()"""))

# Save up to here then add widget + analysis cells in next part
nb = {"nbformat": 4, "nbformat_minor": 4, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}, "cells": []}
for cell in cells:
    c = {"cell_type": cell["cell_type"], "metadata": cell["metadata"], "source": cell["source"]}
    if cell["cell_type"] == "code":
        c["outputs"] = []
        c["execution_count"] = None
    nb["cells"].append(c)

with open("00_master_backtest_dashboard.ipynb", "w") as f:
    json.dump(nb, f, indent=1)

print("Part 1 written. Run part 2 script to append remaining cells.")"""))

with open("/Users/dhiaeddinemahfoudh/Desktop/ELEMTUM/Backtesting Notebooks/_build_master_nb.py", "w") as f:
    f.write(cells[0]["source"][0])
# Actually we're building cells in the Python script above - but that script was overwritten. Let me instead write the full notebook JSON from a single comprehensive script. I'll do the notebook in one go with a single Write of the JSON.

# Re-plan: write the entire notebook as one JSON file. I'll build the list of cells as a data structure and then json.dump it. So the script _build_master_nb.py should contain the FULL generation logic and output the final ipynb. Let me rewrite _build_master_nb.py to output the complete notebook.
</think>
Writing the full notebook to a single JSON file in sections.
<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>
Read