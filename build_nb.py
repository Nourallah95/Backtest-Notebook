# Generates 00_master_backtest_dashboard.ipynb
import json

def mk_md(lines):
    if isinstance(lines, str):
        lines = [lines]
    return {"cell_type": "markdown", "metadata": {}, "source": [l + "\n" for l in lines]}

def mk_code(lines):
    if isinstance(lines, str):
        lines = [lines]
    return {"cell_type": "code", "metadata": {}, "source": [l + "\n" for l in lines], "outputs": [], "execution_count": None}

cells = []

# === TITLE ===
cells.append(mk_md("""# Master Backtest Dashboard — Elemtum Quants

Unified interactive dashboard: Signals EDA + Portfolio EDA + state-driven ML configuration.
Run top-to-bottom. Use **Refresh / Train & Backtest** to load data and update KPIs and plots."""))

# === IMPORTS ===
cells.append(mk_code("""# ========== IMPORTS & STYLE ==========
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

try:
    import ipywidgets as widgets
    from ipywidgets import VBox, HBox, Accordion, Button, Output, HTML, Layout, Box, Dropdown, IntSlider, FloatSlider, FloatRangeSlider, Checkbox, SelectMultiple, Text, IntText
    from IPython.display import display, clear_output
    HAS_WIDGETS = True
except ImportError:
    HAS_WIDGETS = False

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
    "figure.facecolor": "#1a1a1a", "axes.facecolor": "#1a1a1a", "axes.edgecolor": "#444",
    "axes.labelcolor": "#e0e0e0", "text.color": "#e0e0e0", "xtick.color": "#aaa", "ytick.color": "#aaa",
    "grid.color": "#333", "font.size": 10,
})
sns.set_style("darkgrid", {"grid.linestyle": ":", "axes.facecolor": "#1a1a1a"})
BASE_PATH = Path(".")
if not (BASE_PATH / "signals_ema7_2022-01-01_2026-01-31.csv").exists():
    BASE_PATH = Path("/mnt/data")"""))

# === COLUMN MAPPING & LOADERS ===
cells.append(mk_code("""# ========== COLUMN MAPPING ==========
SIGNALS_COL_MAP = {"ts": ["timestamp"], "coin": ["coin"], "close": ["close"], "ma": ["MA"], "ma_dev": ["MA_dev"],
    "close_ma_pct": ["close_ma_pct"], "zscore": ["Z-score"], "entry_time": ["entry_time"],
    "trade_exit_time": ["trade_exit_time"], "trading_outcome": ["trading_outcome"], "oc_pct": ["oc_pct"]}
PORTFOLIO_COL_MAP = {"ts": ["timestamp"], "balance": ["portfolio_balance"], "coin": ["coin"],
    "entry_time": ["entry_time"], "entry_price": ["entry_price"], "exit_price": ["exit_price"],
    "invested": ["invested_amount"], "pnl": ["pnl"], "trading_outcome": ["trading_outcome"]}
def _pick_col(df, keys):
    for k in keys:
        if k in df.columns: return k
    return None"""))

cells.append(mk_code("""def load_signals(path, coin_filter=None, date_range=None, show_only_closed=True):
    path = Path(path)
    if not path.exists(): return None, "File not found"
    try: df = pd.read_csv(path)
    except Exception as e: return None, str(e)
    ts_col = _pick_col(df, SIGNALS_COL_MAP["ts"])
    if not ts_col: return None, "No timestamp"
    df[ts_col] = pd.to_datetime(df[ts_col], utc=True)
    for c in ["entry_time", "trade_exit_time"]:
        col = _pick_col(df, [c])
        if col: df[col] = pd.to_datetime(df[col], utc=True)
    if coin_filter and len(coin_filter) and "coin" in df.columns:
        df = df[df["coin"].isin(coin_filter)].copy()
    if date_range and len(date_range) == 2:
        t0, t1 = date_range[0], date_range[1]
        if t0: df = df[df[ts_col] >= pd.Timestamp(t0)]
        if t1: df = df[df[ts_col] <= pd.Timestamp(t1)]
    if show_only_closed and "trading_outcome" in df.columns:
        df = df[df["trading_outcome"].notna() & (df["trading_outcome"].astype(str).str.strip() != "")].copy()
    return df, None

def load_portfolio(path, coin_filter=None, date_range=None):
    path = Path(path)
    if not path.exists(): return None, "File not found"
    try: df = pd.read_csv(path)
    except Exception as e: return None, str(e)
    ts_col = _pick_col(df, PORTFOLIO_COL_MAP["ts"])
    if not ts_col: return None, "No timestamp"
    df[ts_col] = pd.to_datetime(df[ts_col], utc=True)
    if _pick_col(df, ["entry_time"]): df["entry_time"] = pd.to_datetime(df["entry_time"], utc=True)
    if coin_filter and len(coin_filter) and "coin" in df.columns:
        df = df[df["coin"].isin(coin_filter)].copy()
    if date_range and len(date_range) == 2:
        t0, t1 = date_range[0], date_range[1]
        if t0: df = df[df[ts_col] >= pd.Timestamp(t0)]
        if t1: df = df[df[ts_col] <= pd.Timestamp(t1)]
    return df, None"""))

cells.append(mk_code("""def compute_signal_metrics(df_signals):
    if df_signals is None or len(df_signals) == 0: return {}
    out = {}
    if "trading_outcome" in df_signals.columns:
        s = df_signals["trading_outcome"].astype(str).str.lower()
        wins = s.str.contains("profit")
        out["total_trades"] = len(df_signals)
        out["wins"] = int(wins.sum())
        out["win_rate"] = float(wins.mean())
    if "entry_time" in df_signals.columns and "trade_exit_time" in df_signals.columns:
        hold = (df_signals["trade_exit_time"] - df_signals["entry_time"]).dt.total_seconds() / 60
        hold = hold[hold >= 0]
        out["avg_holding_min"] = float(hold.mean()) if len(hold) else np.nan
    return out"""))

cells.append(mk_code("""def compute_portfolio_metrics(df_pf, initial_capital=None, risk_free_rate=0.0):
    if df_pf is None or len(df_pf) == 0: return {}
    curve = df_pf.drop_duplicates(subset=["timestamp"], keep="last").sort_values("timestamp").set_index("timestamp")
    curve = curve[~curve.index.duplicated(keep="last")]
    if "portfolio_balance" not in curve.columns: return {}
    bal = curve["portfolio_balance"].dropna()
    if len(bal) < 2: return {}
    start_bal = float(bal.iloc[0])
    end_bal = float(bal.iloc[-1])
    if initial_capital is not None and initial_capital > 0: start_bal = initial_capital
    ret = bal.pct_change().fillna(0)
    days = (bal.index[-1] - bal.index[0]).total_seconds() / 86400
    if days < 1: days = 1
    ret_daily = bal.resample("1D").last().pct_change().dropna()
    periods_per_year = 365.0
    if len(ret_daily) > 1:
        vol = ret_daily.std() * np.sqrt(periods_per_year)
        excess = ret_daily.mean() * periods_per_year - risk_free_rate
        sharpe = excess / vol if vol > 0 else np.nan
        down = ret_daily.clip(upper=0)
        down_vol = down.std() * np.sqrt(periods_per_year) if down.std() > 0 else np.nan
        sortino = (ret_daily.mean() * periods_per_year - risk_free_rate) / down_vol if down_vol else np.nan
    else: sharpe = sortino = np.nan
    roi = (end_bal / start_bal - 1) if start_bal else np.nan
    cagr = (1 + roi) ** (365 / days) - 1 if roi is not None and not np.isnan(roi) else np.nan
    cummax = bal.cummax()
    dd = (bal - cummax) / cummax.replace(0, np.nan)
    max_dd = float(dd.min()) if len(dd) else np.nan
    calmar = cagr / abs(max_dd) if max_dd and not np.isnan(cagr) else np.nan
    out = {"roi": roi, "cagr": cagr, "sharpe": sharpe, "sortino": sortino, "max_drawdown": max_dd, "calmar": calmar,
           "start_balance": start_bal, "end_balance": end_bal, "days": days}
    if "pnl" in df_pf.columns and "trading_outcome" in df_pf.columns:
        wins = df_pf["trading_outcome"].astype(str).str.lower().str.contains("profit")
        out["n_trades"] = len(df_pf)
        out["win_rate"] = float(wins.mean())
        gross_profit = df_pf.loc[wins, "pnl"].sum()
        gross_loss = abs(df_pf.loc[~wins, "pnl"].sum())
        out["profit_factor"] = gross_profit / gross_loss if gross_loss > 0 else np.inf
        out["avg_trade_pnl"] = float(df_pf["pnl"].mean())
        out["best_trade"] = float(df_pf["pnl"].max())
        out["worst_trade"] = float(df_pf["pnl"].min())
    return out"""))

cells.append(mk_code("""def render_kpi_cards(metrics_pf, metrics_sig):
    m = metrics_pf or {}
    s = metrics_sig or {}
    def v(x, pct=False):
        if x is None or (isinstance(x, float) and np.isnan(x)): return "—"
        if pct: return f"{float(x)*100:.1f}%"
        return f"{x:.2f}" if isinstance(x, (int, float)) else str(x)
    cards = [
        ("Total ROI", v(m.get("roi"), True) if m.get("roi") is not None else "—"),
        ("CAGR", v(m.get("cagr"), True) if m.get("cagr") is not None else "—"),
        ("Win Rate", v(m.get("win_rate"), True) if m.get("win_rate") is not None else "—"),
        ("# Trades", str(m.get("n_trades", s.get("total_trades", "—")))),
        ("Profit Factor", v(m.get("profit_factor"))),
        ("Sharpe", v(m.get("sharpe"))),
        ("Sortino", v(m.get("sortino"))),
        ("Max DD", v(m.get("max_drawdown"), True) if m.get("max_drawdown") is not None else "—"),
        ("Calmar", v(m.get("calmar"))),
        ("Avg Trade PnL", v(m.get("avg_trade_pnl"))),
        ("Best / Worst", f"{v(m.get('best_trade'))} / {v(m.get('worst_trade'))}"),
    ]
    html = '<div style="display:grid; grid-template-columns: repeat(auto-fill, minmax(140px, 1fr)); gap:10px;">'
    for title, val in cards:
        html += f'<div style="background:#2a2a2a; padding:12px; border-radius:8px; border:1px solid #444;"><div style="color:#888; font-size:11px;">{title}</div><div style="color:#e0e0e0; font-size:16px; font-weight:bold;">{val}</div></div>'
    html += "</div>"
    return html"""))

cells.append(mk_code("""def apply_zscore_settings(df, zcol, deviation_length, z_range, clip_zscore):
    if df is None or zcol not in df.columns or deviation_length is None or deviation_length <= 0:
        return df
    d = df.copy()
    if deviation_length > 0:
        d["_roll_mean"] = d.groupby("coin", group_keys=False)[zcol].transform(lambda x: x.rolling(deviation_length, min_periods=1).mean())
        d["_roll_std"] = d.groupby("coin", group_keys=False)[zcol].transform(lambda x: x.rolling(deviation_length, min_periods=1).std())
        d["Z_rolled"] = (d[zcol] - d["_roll_mean"]) / d["_roll_std"].replace(0, np.nan)
    else: d["Z_rolled"] = d[zcol]
    if clip_zscore and z_range and len(z_range) == 2:
        d["Z_rolled"] = d["Z_rolled"].clip(z_range[0], z_range[1])
    return d

def plot_zscore_rolling(df, zcol_rolled="Z_rolled", z_range=None):
    if df is None or zcol_rolled not in df.columns: return
    fig, axes = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
    d = df.sort_values("timestamp").dropna(subset=[zcol_rolled])
    if len(d) > 5000: d = d.iloc[:: max(1, len(d)//3000)]
    axes[0].plot(d["timestamp"], d[zcol_rolled], color="#6ab0de", alpha=0.7)
    if z_range and len(z_range) == 2:
        axes[0].axhline(z_range[0], color="#c75a5a", ls="--"); axes[0].axhline(z_range[1], color="#5ac75a", ls="--")
    axes[0].set_ylabel("Z-score"); axes[0].set_title("Rolling Z-score")
    axes[1].hist(d[zcol_rolled].dropna(), bins=60, color="#2d5a7b", alpha=0.8, density=True)
    if z_range and len(z_range) == 2:
        axes[1].axvline(z_range[0], color="#c75a5a", ls="--"); axes[1].axvline(z_range[1], color="#5ac75a", ls="--")
    axes[1].set_xlabel("Z-score"); axes[1].set_ylabel("Density"); plt.tight_layout(); plt.show()"""))

# === WIDGETS + DASHBOARD (single big code cell) ===
widgets_code = r'''
# ========== GLOBAL STATE (updated by button) ==========
_state = {"df_signals": None, "df_portfolio": None, "metrics_pf": None, "metrics_sig": None, "ml_metrics": None}

# ========== WIDGET DEFINITIONS ==========
signals_csv_path = Text(value=str(BASE_PATH / "signals_ema7_2022-01-01_2026-01-31.csv"), description="Signals CSV:", layout=Layout(width="400px"))
portfolio_csv_path = Text(value=str(BASE_PATH / "portfolio_performance_ema7_2022-01-01_2026-01-31.csv"), description="Portfolio CSV:", layout=Layout(width="400px"))
coin_filter = SelectMultiple(options=[], value=[], description="Coins", rows=6, layout=Layout(width="280px"))
date_range_start = Text(description="From:", layout=Layout(width="150px"))
date_range_end = Text(description="To:", layout=Layout(width="150px"))
timeframe_display = Text(value="", description="Timeframe:", disabled=True, layout=Layout(width="200px"))
show_only_closed_trades = Checkbox(value=True, description="Show only closed trades")
include_transaction_costs = Checkbox(value=False, description="Include transaction costs (placeholder)")

ema_window = IntSlider(value=7, min=1, max=100, step=1, description="EMA window:")
deviation_length = IntSlider(value=20, min=0, max=100, step=1, description="Deviation length:")
zscore_mode = Dropdown(options=["Disabled", "Z-score (rolling)"], value="Z-score (rolling)", description="Z-score mode:")
z_score_range = FloatRangeSlider(value=(-2.0, 2.0), min=-5.0, max=5.0, step=0.1, description="Z range:")
clip_zscore = Checkbox(value=False, description="Clip Z-score to range")

ml_mode = Dropdown(options=["Disabled (Rule-based only)", "Enabled (Machine Learning)"], value="Disabled (Rule-based only)", description="ML mode:")
model_type = Dropdown(
    options=["Logistic Regression", "Linear Regression", "Ridge", "Lasso", "ElasticNet", "Random Forest", "Gradient Boosting"] +
    (["XGBoost"] if HAS_XGB else []) + (["LightGBM"] if HAS_LGB else []) +
    ["Support Vector Machine", "k-Nearest Neighbors", "Decision Tree", "Neural Network (MLP)", "LSTM (placeholder)"],
    value="Logistic Regression", description="Model:"
)
problem_type = Dropdown(options=["Classification", "Regression"], value="Classification", description="Problem:")
prediction_output = Dropdown(options=["Class label", "Probability", "Continuous value"], value="Class label", description="Output:")
prob_threshold_long = FloatSlider(value=0.6, min=0, max=1, step=0.05, description="P(long):")
prob_threshold_short = FloatSlider(value=0.6, min=0, max=1, step=0.05, description="P(short):")
min_confidence_filter = Checkbox(value=False, description="Min confidence filter")
train_pct = IntSlider(value=70, min=0, max=100, description="Train %:")
validation_pct = IntSlider(value=15, min=0, max=100, description="Val %:")
test_pct = IntSlider(value=15, min=0, max=100, description="Test %:")
split_type = Dropdown(options=["Static", "Rolling window", "Expanding window", "TimeSeriesSplit (k folds)"], value="Static", description="Split:")
n_splits = IntSlider(value=5, min=2, max=20, description="n_splits:")
target_column = Dropdown(options=[], value=None, description="Target:")
feature_columns = SelectMultiple(options=[], value=[], description="Features", rows=5, layout=Layout(width="280px"))
auto_scale_features = Checkbox(value=True, description="Auto-scale features")
drop_na_rows = Checkbox(value=True, description="Drop NA rows")
random_seed = IntText(value=42, description="Seed:")
n_runs = IntSlider(value=1, min=1, max=10, description="n_runs:")

initial_capital = IntText(value=100000, description="Initial capital:")
leverage = FloatSlider(value=1.0, min=0.1, max=10, step=0.1, description="Leverage:")
position_sizing = Dropdown(options=["Fixed", "Volatility-scaled", "Kelly fraction (placeholder)"], value="Fixed", description="Position:")
take_profit = FloatSlider(value=0.02, min=0, max=0.5, step=0.01, description="TP:")
stop_loss = FloatSlider(value=0.02, min=0, max=0.5, step=0.01, description="SL:")
trailing_stop = FloatSlider(value=0, min=0, max=0.2, step=0.01, description="Trailing:")
transaction_costs = FloatSlider(value=0.001, min=0, max=0.01, step=0.0001, description="Costs:")
slippage = FloatSlider(value=0, min=0, max=0.01, step=0.0001, description="Slippage:")
risk_free_rate = FloatSlider(value=0.0, min=0, max=0.1, step=0.005, description="Rf:")

# Model-specific (examples; visibility toggled by model_type)
alpha_ridge = FloatSlider(value=1.0, min=0.01, max=10, step=0.1, description="Alpha:")
C_logistic = FloatSlider(value=1.0, min=0.01, max=10, step=0.1, description="C:")
max_iter_linear = IntSlider(value=1000, min=100, max=5000, description="max_iter:")
n_estimators_rf = IntSlider(value=100, min=10, max=500, description="n_estimators:")
max_depth_rf = IntSlider(value=10, min=2, max=50, description="max_depth:")
min_samples_split_rf = IntSlider(value=2, min=2, max=20, description="min_samples_split:")
learning_rate_gb = FloatSlider(value=0.1, min=0.01, max=0.5, step=0.01, description="learning_rate:")
kernel_svm = Dropdown(options=["rbf", "linear", "poly"], value="rbf", description="Kernel:")
C_svm = FloatSlider(value=1.0, min=0.01, max=10, step=0.1, description="C:")
gamma_svm = Dropdown(options=["scale", "auto"], value="scale", description="Gamma:")
n_neighbors_knn = IntSlider(value=5, min=1, max=50, description="n_neighbors:")
hidden_layer_sizes_mlp = Text(value="100,50", description="hidden_layer_sizes:")
activation_mlp = Dropdown(options=["relu", "tanh", "identity"], value="relu", description="Activation:")
solver_mlp = Dropdown(options=["adam", "sgd", "lbfgs"], value="adam", description="Solver:")
learning_rate_init_mlp = FloatSlider(value=0.001, min=0.0001, max=0.1, step=0.0001, description="lr_init:")
batch_size_mlp = IntSlider(value=200, min=32, max=512, description="batch_size:")

# Dynamic model-specific params (only show widgets for selected model)
def _params_for_model(model_name):
    common = [model_type, problem_type, prediction_output, train_pct, validation_pct, test_pct, split_type, target_column, feature_columns, auto_scale_features, drop_na_rows, random_seed, n_runs,
               prob_threshold_long, prob_threshold_short, min_confidence_filter]
    if split_type.value == "TimeSeriesSplit (k folds)":
        idx = common.index(split_type) + 1
        common = common[:idx] + [n_splits] + common[idx:]
    linear = [C_logistic, max_iter_linear]
    ridge_lasso = [alpha_ridge, max_iter_linear]
    rf = [n_estimators_rf, max_depth_rf, min_samples_split_rf]
    gb = [n_estimators_rf, learning_rate_gb, max_depth_rf]
    svm = [kernel_svm, C_svm, gamma_svm]
    knn = [n_neighbors_knn]
    mlp = [hidden_layer_sizes_mlp, activation_mlp, solver_mlp, learning_rate_init_mlp, max_iter_linear, batch_size_mlp]
    if "Logistic" in model_name or "Linear" in model_name: return common + linear
    if "Ridge" in model_name or "Lasso" in model_name or "ElasticNet" in model_name: return common + ridge_lasso
    if "Random Forest" in model_name: return common + rf
    if "Gradient Boosting" in model_name or "XGBoost" in model_name or "LightGBM" in model_name: return common + gb
    if "SVM" in model_name or "Support Vector" in model_name: return common + svm
    if "KNN" in model_name or "Nearest" in model_name: return common + knn
    if "Decision Tree" in model_name: return common + [max_depth_rf, min_samples_split_rf]
    if "MLP" in model_name or "Neural" in model_name: return common + mlp
    return common
ml_container = VBox([])
def on_ml_mode_change(change):
    if change["new"] == "Enabled (Machine Learning)":
        on_model_type_change({"new": model_type.value})
    else:
        ml_container.children = []
def on_model_type_change(change):
    if ml_mode.value != "Enabled (Machine Learning)":
        return
    ml_container.children = _params_for_model(change["new"])
if HAS_WIDGETS:
    ml_mode.observe(on_ml_mode_change, names="value")
    model_type.observe(on_model_type_change, names="value")
    on_ml_mode_change({"new": ml_mode.value})

# Accordion: Data, Deviation, ML, Backtest
data_widgets = VBox([signals_csv_path, portfolio_csv_path, coin_filter, HBox([date_range_start, date_range_end]), timeframe_display, show_only_closed_trades, include_transaction_costs])
deviation_widgets = VBox([ema_window, deviation_length, zscore_mode, z_score_range, clip_zscore])
backtest_widgets = VBox([initial_capital, leverage, position_sizing, take_profit, stop_loss, trailing_stop, transaction_costs, slippage, risk_free_rate])

accordion = Accordion(children=[data_widgets, deviation_widgets, ml_container, backtest_widgets])
accordion.set_title(0, "A1 — Data & Filter")
accordion.set_title(1, "A2 — Deviation / Z-Score")
accordion.set_title(2, "A3 — ML Configuration")
accordion.set_title(3, "A4 — Backtest / Risk")

kpi_output = Output()
refresh_btn = Button(description="Refresh / Train & Backtest", button_style="primary", layout=Layout(width="220px"))

def on_refresh(btn):
    with kpi_output:
        clear_output(wait=True)
        if train_pct.value + validation_pct.value + test_pct.value != 100:
            print("Warning: Train% + Val% + Test% should equal 100. Adjust split sliders.")
        sig_path = signals_csv_path.value.strip()
        pf_path = portfolio_csv_path.value.strip()
        coins = list(coin_filter.value) if coin_filter.value else None
        dr = None
        if date_range_start.value and date_range_end.value:
            dr = (date_range_start.value, date_range_end.value)
        df_s, err_s = load_signals(sig_path, coin_filter=coins, date_range=dr, show_only_closed=show_only_closed_trades.value)
        df_p, err_p = load_portfolio(pf_path, coin_filter=coins, date_range=dr)
        if err_s:
            print("Signals load error:", err_s)
        if err_p:
            print("Portfolio load error:", err_p)
        if df_s is not None and len(df_s):
            _state["df_signals"] = df_s
            if "timestamp" in df_s.columns:
                timeframe_display.value = f"{df_s['timestamp'].min()} to {df_s['timestamp'].max()}"
            if "coin" in df_s.columns and not coin_filter.options:
                coin_filter.options = sorted(df_s["coin"].unique().tolist())
            if not date_range_start.value and "timestamp" in df_s.columns:
                date_range_start.value = str(df_s["timestamp"].min().date())
                date_range_end.value = str(df_s["timestamp"].max().date())
        else:
            _state["df_signals"] = None
        if df_p is not None and len(df_p):
            _state["df_portfolio"] = df_p
        else:
            _state["df_portfolio"] = None
        _state["metrics_sig"] = compute_signal_metrics(_state["df_signals"])
        _state["metrics_pf"] = compute_portfolio_metrics(_state["df_portfolio"], initial_capital=initial_capital.value, risk_free_rate=risk_free_rate.value)
        html = render_kpi_cards(_state["metrics_pf"], _state["metrics_sig"])
        display(HTML(html))
        if df_s is not None and deviation_length.value > 0 and zscore_mode.value != "Disabled":
            zcol = _pick_col(df_s, ["Z-score", "close_ma_pct", "MA_dev"])
            if zcol:
                df_z = apply_zscore_settings(df_s, zcol, deviation_length.value, list(z_score_range.value), clip_zscore.value)
                plot_zscore_rolling(df_z, "Z_rolled", list(z_score_range.value))
        if df_s is not None and len(df_s.columns) > 0:
            numeric_cols = [c for c in df_s.columns if df_s[c].dtype in ("float64", "float32", "int64", "int32") and c not in ("timestamp", "entry_time", "trade_exit_time")]
            target_column.options = numeric_cols if numeric_cols else []
            feature_columns.options = numeric_cols if numeric_cols else []
        print("KPIs updated. Scroll to Part 1 & Part 2 for full analysis.")

if HAS_WIDGETS:
    refresh_btn.on_click(on_refresh)

# Layout: left = accordion + button, right = KPI
left_col = VBox([accordion, refresh_btn])
right_col = VBox([HTML("<b>KPI Cards</b>"), kpi_output])
dashboard = HBox([Box([left_col], layout=Layout(width="45%", border="1px solid #444", padding="10px")),
                  Box([right_col], layout=Layout(width="55%", border="1px solid #444", padding="10px"))])
display(dashboard)
'''
cells.append(mk_code(widgets_code))

# === Run initial load to populate coin/date ===
cells.append(mk_code("""# Populate coin list and date range from default files (works with or without widgets)
_sig_path = signals_csv_path.value if HAS_WIDGETS else str(BASE_PATH / "signals_ema7_2022-01-01_2026-01-31.csv")
_pf_path = portfolio_csv_path.value if HAS_WIDGETS else str(BASE_PATH / "portfolio_performance_ema7_2022-01-01_2026-01-31.csv")
_show_closed = show_only_closed_trades.value if HAS_WIDGETS else True
_df, _ = load_signals(_sig_path, show_only_closed=_show_closed)
if _df is not None and len(_df):
    _state["df_signals"] = _df
    if HAS_WIDGETS:
        if not coin_filter.options and "coin" in _df.columns:
            coin_filter.options = sorted(_df["coin"].unique().tolist())
        if not date_range_start.value and "timestamp" in _df.columns:
            date_range_start.value = str(_df["timestamp"].min().date())
            date_range_end.value = str(_df["timestamp"].max().date())
_df2, _ = load_portfolio(_pf_path)
if _df2 is not None and len(_df2):
    _state["df_portfolio"] = _df2
_state["metrics_sig"] = compute_signal_metrics(_state["df_signals"])
_state["metrics_pf"] = compute_portfolio_metrics(_state["df_portfolio"], initial_capital=initial_capital.value if HAS_WIDGETS else 100000)
print("Click 'Refresh / Train & Backtest' to update KPIs and run analysis.")"""))

# === PART 1 HEADER ===
cells.append(mk_md("---\n## PART 1 — Signals / Label Analysis (Deep Dive)\n---"))

cells.append(mk_code("""# Part 1: Data quality summary
df_s = _state.get("df_signals")
if df_s is None:
    df_s, _ = load_signals(signals_csv_path.value if HAS_WIDGETS else str(BASE_PATH / "signals_ema7_2022-01-01_2026-01-31.csv"), show_only_closed=True)
if df_s is not None and len(df_s):
    ts_col = _pick_col(df_s, ["timestamp"])
    print("Rows:", len(df_s))
    print("Date coverage:", df_s[ts_col].min(), "to", df_s[ts_col].max())
    print("Missing:", df_s.isnull().sum()[df_s.isnull().sum() > 0].to_string() if df_s.isnull().sum().any() else "None")
    print("Duplicates (ts, coin):", df_s.duplicated(subset=[ts_col, "coin"]).sum() if "coin" in df_s.columns else "N/A")
else:
    print("No signals data. Load via widgets and click Refresh.")"""))

cells.append(mk_code("""# Outcome distribution
if df_s is not None and "trading_outcome" in df_s.columns:
    out = df_s["trading_outcome"].value_counts()
    fig, ax = plt.subplots(figsize=(8, 4))
    out.plot(kind="bar", ax=ax, color="#2d5a7b", alpha=0.8)
    ax.set_ylabel("Count"); ax.set_title("trading_outcome distribution"); plt.xticks(rotation=45); plt.tight_layout(); plt.show()
else:
    print("trading_outcome column missing.")"""))

cells.append(mk_code("""# Win rate by coin
if df_s is not None and "coin" in df_s.columns and "trading_outcome" in df_s.columns:
    s = df_s["trading_outcome"].astype(str).str.lower()
    df_s["_win"] = s.str.contains("profit")
    by_coin = df_s.groupby("coin").agg(win_rate=("_win", "mean"), count=("_win", "size")).sort_values("count", ascending=False)
    print(by_coin.head(20))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    by_coin.head(25).plot(y="win_rate", kind="bar", ax=axes[0], color="#2d5a7b"); axes[0].set_title("Win rate by coin"); axes[0].set_ylabel("Win rate")
    by_coin.head(25).plot(y="count", kind="bar", ax=axes[1], color="#3d6a8a"); axes[1].set_title("Trade count by coin"); plt.tight_layout(); plt.show()
else:
    print("Required columns missing.")"""))

cells.append(mk_code("""# Holding time
if df_s is not None and "entry_time" in df_s.columns and "trade_exit_time" in df_s.columns:
    hold = (df_s["trade_exit_time"] - df_s["entry_time"]).dt.total_seconds() / 60
    hold = hold[hold >= 0]
    if len(hold) > 0:
        print(hold.describe())
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.hist(hold.clip(upper=hold.quantile(0.98)), bins=50, color="#2d5a7b", alpha=0.8); ax.set_xlabel("Holding (min)"); ax.set_ylabel("Count"); ax.set_title("Holding time distribution"); plt.tight_layout(); plt.show()
else:
    print("entry_time / trade_exit_time not available.")"""))

cells.append(mk_code("""# Z-score / MA_dev vs outcome
zcol = _pick_col(df_s, ["Z-score", "close_ma_pct", "MA_dev"]) if df_s is not None else None
if df_s is not None and zcol and "trading_outcome" in df_s.columns:
    df_s["_win"] = df_s["trading_outcome"].astype(str).str.lower().str.contains("profit")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for win, label in [(True, "Win"), (False, "Loss")]:
        d = df_s[df_s["_win"] == win][zcol].dropna()
        axes[0].hist(d, bins=40, alpha=0.6, label=label, density=True)
    axes[0].set_xlabel(zcol); axes[0].set_ylabel("Density"); axes[0].set_title(f"{zcol} by outcome"); axes[0].legend()
    df_s.boxplot(column=zcol, by="_win", ax=axes[1]); axes[1].set_title(f"{zcol} by outcome"); plt.suptitle(""); plt.tight_layout(); plt.show()
else:
    print("Z-score or outcome column missing.")"""))

cells.append(mk_code("""# Signal frequency over time (trades per month)
if df_s is not None and "timestamp" in df_s.columns and "trading_outcome" in df_s.columns:
    df_s["_win"] = df_s["trading_outcome"].astype(str).str.lower().str.contains("profit")
    df_s["_month"] = df_s["timestamp"].dt.to_period("M")
    monthly = df_s.groupby("_month").agg(count=("_win", "size"), wins=("_win", "sum"))
    monthly.index = monthly.index.to_timestamp()
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(monthly.index, monthly["count"], color="#3d6a8a", alpha=0.7, label="Trades")
    ax.bar(monthly.index, monthly["wins"], color="#5ac75a", alpha=0.7, label="Wins"); ax.legend(); ax.set_ylabel("Count"); ax.set_title("Trades per month"); plt.tight_layout(); plt.show()
else:
    print("Timestamp or outcome missing.")"""))

cells.append(mk_code("""# Signals Summary table
if df_s is not None and "trading_outcome" in df_s.columns:
    if "_win" not in df_s.columns:
        df_s["_win"] = df_s["trading_outcome"].astype(str).str.lower().str.contains("profit")
    s = df_s["trading_outcome"].astype(str).str.lower()
    wins = s.str.contains("profit")
    total = len(df_s)
    wr = wins.mean() if total else 0
    hold = (df_s["trade_exit_time"] - df_s["entry_time"]).dt.total_seconds() / 60 if "entry_time" in df_s.columns and "trade_exit_time" in df_s.columns else None
    avg_hold = hold[hold >= 0].mean() if hold is not None and len(hold) else None
    summary = pd.DataFrame({"Total trades": [total], "Win rate": [f"{wr:.2%}"], "Avg holding (min)": [f"{avg_hold:.1f}" if avg_hold else "—"]})
    display(summary)
    if "coin" in df_s.columns:
        by_coin = df_s.groupby("coin").agg(win_rate=("_win", "mean"), count=("_win", "size"))
        by_coin = by_coin[by_coin["count"] >= (by_coin["count"].max() * 0.01)]  # min trades filter
        top10 = by_coin.nlargest(10, "win_rate"); worst10 = by_coin.nsmallest(10, "win_rate")
        print("Top 10 coins by win rate:"); display(top10)
        print("Worst 10 coins by win rate:"); display(worst10)
else:
    print("No signals data.")"""))

# === PART 2 ===
cells.append(mk_md("---\n## PART 2 — Portfolio Analysis (Investor-Grade)\n---"))

cells.append(mk_code("""# Part 2: Equity curve
df_p = _state.get("df_portfolio")
if df_p is None:
    df_p, _ = load_portfolio(portfolio_csv_path.value if HAS_WIDGETS else str(BASE_PATH / "portfolio_performance_ema7_2022-01-01_2026-01-31.csv"))
if df_p is not None and len(df_p) and "portfolio_balance" in df_p.columns:
    curve = df_p.drop_duplicates(subset=["timestamp"], keep="last").sort_values("timestamp").set_index("timestamp")
    curve = curve[~curve.index.duplicated(keep="last")]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(curve.index, curve["portfolio_balance"], color="#6ab0de", alpha=0.9)
    ax.set_ylabel("Portfolio balance"); ax.set_title("Equity curve"); plt.tight_layout(); plt.show()
else:
    print("No portfolio data.")"""))

cells.append(mk_code("""# Returns and drawdown
if df_p is not None and "portfolio_balance" in df_p.columns:
    curve = df_p.drop_duplicates(subset=["timestamp"], keep="last").sort_values("timestamp").set_index("timestamp")
    curve = curve[~curve.index.duplicated(keep="last")]
    curve["ret"] = curve["portfolio_balance"].pct_change().fillna(0)
    curve["cummax"] = curve["portfolio_balance"].cummax()
    curve["drawdown"] = (curve["portfolio_balance"] - curve["cummax"]) / curve["cummax"]
    fig, axes = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
    axes[0].plot(curve.index, curve["portfolio_balance"], color="#6ab0de"); axes[0].set_ylabel("Balance")
    axes[1].fill_between(curve.index, curve["drawdown"], 0, color="#c75a5a", alpha=0.5); axes[1].set_ylabel("Drawdown"); axes[1].set_xlabel("Time"); plt.tight_layout(); plt.show()
else:
    print("No portfolio data.")"""))

cells.append(mk_code("""# Monthly returns heatmap (calendar-like)
if df_p is not None and "portfolio_balance" in df_p.columns and "timestamp" in df_p.columns:
    curve = df_p.drop_duplicates(subset=["timestamp"], keep="last").sort_values("timestamp").set_index("timestamp")
    curve = curve[~curve.index.duplicated(keep="last")]
    daily = curve["portfolio_balance"].resample("1D").last().dropna()
    ret_daily = daily.pct_change().dropna()
    ret_daily = ret_daily[ret_daily != 0]
    if len(ret_daily) > 0:
        by_month = ret_daily.groupby([ret_daily.index.year, ret_daily.index.month]).sum().unstack(level=0)
        if by_month.size > 0:
            fig, ax = plt.subplots(figsize=(10, 4))
            sns.heatmap(by_month, annot=True, fmt=".2%", center=0, cmap="RdYlGn", ax=ax); ax.set_title("Monthly returns (year x month)"); plt.tight_layout(); plt.show()
    else:
        print("Insufficient data for heatmap.")
else:
    print("No portfolio data.")"""))

cells.append(mk_code("""# Rolling Sharpe (window configurable)
if df_p is not None and "portfolio_balance" in df_p.columns:
    curve = df_p.drop_duplicates(subset=["timestamp"], keep="last").sort_values("timestamp").set_index("timestamp")
    curve = curve[~curve.index.duplicated(keep="last")]
    daily = curve["portfolio_balance"].resample("1D").last().dropna()
    ret_daily = daily.pct_change().dropna()
    roll_win = 60  # days
    if len(ret_daily) > roll_win:
        roll_mean = ret_daily.rolling(roll_win, min_periods=roll_win//2).mean() * 365
        roll_std = ret_daily.rolling(roll_win, min_periods=roll_win//2).std() * np.sqrt(365)
        roll_sharpe = roll_mean / roll_std.replace(0, np.nan)
        fig, ax = plt.subplots(figsize=(10, 3.5))
        ax.plot(roll_sharpe.index, roll_sharpe.values, color="#6ab0de", alpha=0.9)
        ax.axhline(0, color="#666", ls="--"); ax.set_ylabel("Rolling Sharpe"); ax.set_xlabel("Time"); ax.set_title(f"Rolling Sharpe (window={roll_win} days)"); plt.tight_layout(); plt.show()
else:
    print("No portfolio data for rolling Sharpe.")"""))

cells.append(mk_code("""# PnL distribution
if df_p is not None and "pnl" in df_p.columns:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    pnl = df_p["pnl"].dropna()
    axes[0].hist(pnl, bins=50, color="#2d5a7b", alpha=0.8); axes[0].axvline(0, color="#aaa", ls="--"); axes[0].set_xlabel("PnL"); axes[0].set_title("PnL histogram")
    axes[1].boxplot(pnl); axes[1].set_ylabel("PnL"); axes[1].set_title("PnL box"); plt.tight_layout(); plt.show()
else:
    print("pnl column missing.")"""))

cells.append(mk_code("""# Trade-level stats: win/loss streaks, payoff, profit factor
if df_p is not None and "pnl" in df_p.columns and "trading_outcome" in df_p.columns:
    wins = df_p["trading_outcome"].astype(str).str.lower().str.contains("profit")
    gross_profit = df_p.loc[wins, "pnl"].sum()
    gross_loss = abs(df_p.loc[~wins, "pnl"].sum())
    pf = gross_profit / gross_loss if gross_loss > 0 else np.inf
    avg_win = df_p.loc[wins, "pnl"].mean() if wins.sum() > 0 else 0
    avg_loss = df_p.loc[~wins, "pnl"].mean() if (~wins).sum() > 0 else 0
    payoff = abs(avg_win / avg_loss) if avg_loss != 0 else np.nan
    print("Profit factor:", pf); print("Avg win:", avg_win); print("Avg loss:", avg_loss); print("Payoff ratio:", payoff)
    pnl = df_p.sort_values("timestamp")["pnl"].values
    is_loss = pnl < 0
    runs = (is_loss != np.roll(is_loss, 1)); runs[0] = True
    run_id = np.cumsum(runs)
    run_sums = pd.Series(pnl).groupby(run_id).sum()
    loss_runs = run_sums[run_sums < 0]; win_runs = run_sums[run_sums > 0]
    print("Max consecutive loss run (sum):", loss_runs.min() if len(loss_runs) else "N/A")
    print("Max consecutive win run (sum):", win_runs.max() if len(win_runs) else "N/A")
else:
    print("pnl / trading_outcome missing.")"""))

cells.append(mk_code("""# Investor Summary
m = _state.get("metrics_pf") or compute_portfolio_metrics(_state.get("df_portfolio"))
if m:
    print("ROI:", f"{m.get('roi', 0):.2%}" if m.get("roi") is not None else "—")
    print("CAGR:", f"{m.get('cagr', 0):.2%}" if m.get("cagr") is not None else "—")
    print("Sharpe:", f"{m.get('sharpe', 0):.2f}" if m.get("sharpe") is not None else "—")
    print("Sortino:", f"{m.get('sortino', 0):.2f}" if m.get("sortino") is not None else "—")
    print("Max DD:", f"{m.get('max_drawdown', 0):.2%}" if m.get("max_drawdown") is not None else "—")
    print("Calmar:", f"{m.get('calmar', 0):.2f}" if m.get("calmar") is not None else "—")
    print("Win rate:", f"{m.get('win_rate', 0):.2%}" if m.get("win_rate") is not None else "—")
    print("Profit factor:", m.get("profit_factor", "—"))
    print()
    print("Interpretation: Strategy performance is summarized above. Risk-adjusted metrics (Sharpe, Sortino, Calmar) indicate reward per unit risk. Max drawdown and win rate inform capital preservation and trade quality.")
else:
    print("No portfolio metrics. Load data and click Refresh.")"""))

# Build notebook
nb = {
    "nbformat": 4,
    "nbformat_minor": 4,
    "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
    "cells": []
}
for cell in cells:
    c = {"cell_type": cell["cell_type"], "metadata": cell["metadata"], "source": cell["source"]}
    if cell["cell_type"] == "code":
        c["outputs"] = []
        c["execution_count"] = None
    nb["cells"].append(c)

with open("00_master_backtest_dashboard.ipynb", "w") as f:
    json.dump(nb, f, indent=1)
print("Written: 00_master_backtest_dashboard.ipynb")