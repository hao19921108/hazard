"""
Real-time hazard signal backtest for SPY drawdown crash entries.

Design goals:
- No look-ahead in features: return and realized volatility are shifted by 1 day.
- No look-ahead in hazard estimates: each prediction uses only rows before that date.
- Avoid VIX and MA. Use market-native features only:
    1) age since last crash-entry
    2) lagged accumulated return over 21/63/126 days
    3) lagged realized volatility over 21/63/126 days
- Test whether predicted daily hazard has edge for:
    1) same-day crash-entry events
    2) forward max drawdown over 21/63 trading days

Input expected: SPY_20y.csv in same directory or /mnt/data.
"""

import os
import math
import warnings
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

SPY_PATH_CANDIDATES = [
    "SPY_20y.csv",
    "/mnt/data/SPY_20y.csv",
]

SAMPLE_START = "2020-01-01"
LOOKBACKS = [21, 63, 126]
THRESHOLDS = [-0.03, -0.05, -0.075, -0.10]
AFTERSHOCK_CUTOFF = 10
MIN_TRAIN_DAYS = 756  # about 3 trading years
PRIOR_STRENGTH = 50   # shrink sparse state hazards toward global prior
TEST_START = "2020-01-01"

RET_BUCKETS = [
    (-np.inf, -0.03, "bad_return(<-3%)"),
    (-0.03, 0.03, "flat(-3%~+3%)"),
    (0.03, 0.08, "mild_up(+3%~+8%)"),
    (0.08, np.inf, "strong_up(>+8%)"),
]


def find_spy_path() -> str:
    for p in SPY_PATH_CANDIDATES:
        if os.path.exists(p):
            return p
    raise FileNotFoundError("Could not find SPY_20y.csv. Put it in current directory or /mnt/data.")


def load_spy() -> pd.DataFrame:
    path = find_spy_path()
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    date_col = "Date" if "Date" in df.columns else "date"
    close_col = "Adj Close" if "Adj Close" in df.columns else "Close"
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values(date_col).reset_index(drop=True)
    df = df.rename(columns={date_col: "date", close_col: "close"})
    df = df[["date", "close"]].dropna()
    df["ret1"] = df["close"].pct_change()
    df["year"] = df["date"].dt.year
    return df


def assign_ret_bucket(x: float) -> str:
    if pd.isna(x):
        return np.nan
    for lo, hi, label in RET_BUCKETS:
        if x > lo and x <= hi:
            return label
    return np.nan


def make_features(df: pd.DataFrame, lookback: int) -> pd.DataFrame:
    out = df.copy()
    out[f"ret_{lookback}"] = out["close"].pct_change(lookback).shift(1)
    out[f"rv_{lookback}"] = out["ret1"].rolling(lookback).std().shift(1) * np.sqrt(252)
    out[f"ret_bucket_{lookback}"] = out[f"ret_{lookback}"].apply(assign_ret_bucket)

    # Expanding, lagged volatility percentile buckets. This avoids full-sample quantile look-ahead.
    rv = out[f"rv_{lookback}"]
    low_q = rv.expanding(min_periods=252).quantile(1/3).shift(1)
    high_q = rv.expanding(min_periods=252).quantile(2/3).shift(1)

    def vol_bucket(row):
        val = row[f"rv_{lookback}"]
        lo = row["_rv_low_q"]
        hi = row["_rv_high_q"]
        if pd.isna(val) or pd.isna(lo) or pd.isna(hi):
            return np.nan
        if val <= lo:
            return "low_vol"
        if val <= hi:
            return "mid_vol"
        return "high_vol"

    out["_rv_low_q"] = low_q
    out["_rv_high_q"] = high_q
    out[f"vol_bucket_{lookback}"] = out.apply(vol_bucket, axis=1)
    out = out.drop(columns=["_rv_low_q", "_rv_high_q"])
    return out


def add_crash_events_and_age(df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    out = df.copy()
    out["running_peak"] = out["close"].cummax()
    out["drawdown"] = out["close"] / out["running_peak"] - 1.0
    out["crash_event"] = ((out["drawdown"] <= threshold) & (out["drawdown"].shift(1) > threshold)).astype(int)

    age = []
    last_event_idx = None
    for i, ev in enumerate(out["crash_event"].values):
        # age at start of day, using events through previous day only
        if last_event_idx is None:
            age.append(np.nan)
        else:
            age.append(i - last_event_idx)
        if ev == 1:
            last_event_idx = i
    out["age_since_event_lag"] = age
    out["post_aftershock"] = out["age_since_event_lag"] > AFTERSHOCK_CUTOFF
    out["aftershock"] = out["age_since_event_lag"].between(1, AFTERSHOCK_CUTOFF, inclusive="both")
    return out


def forward_max_drawdown(close: pd.Series, horizon: int) -> pd.Series:
    # From today's close, worst forward return over next horizon trading days.
    vals = close.values
    out = np.full(len(vals), np.nan)
    for i in range(len(vals)):
        j1 = i + 1
        j2 = min(len(vals), i + horizon + 1)
        if j1 >= len(vals):
            continue
        future_min = np.min(vals[j1:j2])
        out[i] = future_min / vals[i] - 1.0
    return pd.Series(out, index=close.index)


def walkforward_predict(df: pd.DataFrame, lookback: int, threshold: float, include_age_bucket: bool = False) -> pd.DataFrame:
    data = make_features(add_crash_events_and_age(df, threshold), lookback)
    data["fwd_dd_21"] = forward_max_drawdown(data["close"], 21)
    data["fwd_dd_63"] = forward_max_drawdown(data["close"], 63)
    data["fwd_crash_21"] = (data["fwd_dd_21"] <= threshold).astype(float)
    data["fwd_crash_63"] = (data["fwd_dd_63"] <= threshold).astype(float)

    # Focus baseline structural model outside the aftershock window.
    data = data[data["post_aftershock"]].copy()
    data = data.dropna(subset=[f"ret_bucket_{lookback}", f"vol_bucket_{lookback}"])

    if include_age_bucket:
        bins = [-np.inf, 21, 42, 63, 126, 252, np.inf]
        labels = ["11-21", "22-42", "43-63", "64-126", "127-252", "253+"]
        data["age_bucket"] = pd.cut(data["age_since_event_lag"], bins=bins, labels=labels)
        key_cols = ["age_bucket", f"ret_bucket_{lookback}", f"vol_bucket_{lookback}"]
    else:
        key_cols = [f"ret_bucket_{lookback}", f"vol_bucket_{lookback}"]

    data = data.sort_values("date").reset_index(drop=True)

    # Fast expanding walk-forward. Prediction for row i uses counts from rows < i only.
    state_days: Dict[Tuple[str, ...], int] = {}
    state_events: Dict[Tuple[str, ...], float] = {}
    total_days = 0
    total_events = 0.0
    pred_list = []
    n_state_list = []
    global_list = []

    for _, row in data.iterrows():
        key = tuple(str(row[c]) for c in key_cols)
        if total_days < MIN_TRAIN_DAYS:
            pred = np.nan
            n_state = state_days.get(key, 0)
            global_h = np.nan
        else:
            global_h = total_events / total_days if total_days else np.nan
            n_state = state_days.get(key, 0)
            e_state = state_events.get(key, 0.0)
            pred = (e_state + PRIOR_STRENGTH * global_h) / (n_state + PRIOR_STRENGTH)
        pred_list.append(pred)
        n_state_list.append(n_state)
        global_list.append(global_h)

        # update after prediction
        ev = float(row["crash_event"])
        state_days[key] = state_days.get(key, 0) + 1
        state_events[key] = state_events.get(key, 0.0) + ev
        total_days += 1
        total_events += ev

    data["pred_hazard"] = pred_list
    data["train_state_days"] = n_state_list
    data["train_global_hazard"] = global_list
    return data


def summarize_predictions(pred: pd.DataFrame, threshold: float, lookback: int) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    test = pred[(pred["date"] >= pd.Timestamp(TEST_START)) & pred["pred_hazard"].notna()].copy()
    if test.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    # Quantile buckets of predictions within test sample for evaluation only.
    # qcut can fail if too many duplicate predictions; rank first.
    test["hazard_quantile"] = pd.qcut(test["pred_hazard"].rank(method="first"), 5, labels=["Q1_low", "Q2", "Q3", "Q4", "Q5_high"])

    q = test.groupby("hazard_quantile", observed=True).agg(
        days=("date", "count"),
        avg_pred_hazard=("pred_hazard", "mean"),
        actual_crash_events=("crash_event", "sum"),
        actual_daily_hazard=("crash_event", "mean"),
        avg_fwd_dd_21=("fwd_dd_21", "mean"),
        med_fwd_dd_21=("fwd_dd_21", "median"),
        prob_fwd_crash_21=("fwd_crash_21", "mean"),
        avg_fwd_dd_63=("fwd_dd_63", "mean"),
        med_fwd_dd_63=("fwd_dd_63", "median"),
        prob_fwd_crash_63=("fwd_crash_63", "mean"),
    ).reset_index()
    prior = test["crash_event"].mean()
    q["daily_hazard_lift"] = q["actual_daily_hazard"] / prior if prior > 0 else np.nan

    # Top-vs-bottom practical contrast.
    top = test[test["hazard_quantile"] == "Q5_high"]
    bot = test[test["hazard_quantile"] == "Q1_low"]
    contrast = pd.DataFrame([{
        "threshold": threshold,
        "lookback": lookback,
        "test_days": len(test),
        "test_prior_daily_hazard": prior,
        "top_days": len(top),
        "bottom_days": len(bot),
        "top_daily_hazard": top["crash_event"].mean(),
        "bottom_daily_hazard": bot["crash_event"].mean(),
        "top_vs_bottom_hazard_ratio": (top["crash_event"].mean() / bot["crash_event"].mean()) if bot["crash_event"].mean() > 0 else np.inf,
        "top_prob_fwd_crash_21": top["fwd_crash_21"].mean(),
        "bottom_prob_fwd_crash_21": bot["fwd_crash_21"].mean(),
        "top_avg_fwd_dd_21": top["fwd_dd_21"].mean(),
        "bottom_avg_fwd_dd_21": bot["fwd_dd_21"].mean(),
        "top_prob_fwd_crash_63": top["fwd_crash_63"].mean(),
        "bottom_prob_fwd_crash_63": bot["fwd_crash_63"].mean(),
        "top_avg_fwd_dd_63": top["fwd_dd_63"].mean(),
        "bottom_avg_fwd_dd_63": bot["fwd_dd_63"].mean(),
    }])

    # State table on test observations, to expose what high signal means.
    state = test.groupby([f"ret_bucket_{lookback}", f"vol_bucket_{lookback}"], observed=True).agg(
        days=("date", "count"),
        avg_pred_hazard=("pred_hazard", "mean"),
        actual_crash_events=("crash_event", "sum"),
        actual_daily_hazard=("crash_event", "mean"),
        prob_fwd_crash_21=("fwd_crash_21", "mean"),
        avg_fwd_dd_21=("fwd_dd_21", "mean"),
        prob_fwd_crash_63=("fwd_crash_63", "mean"),
        avg_fwd_dd_63=("fwd_dd_63", "mean"),
    ).reset_index().sort_values("avg_pred_hazard", ascending=False)

    return q, contrast, state


def maybe_auc(y_true: np.ndarray, score: np.ndarray) -> float:
    mask = np.isfinite(y_true) & np.isfinite(score)
    y = y_true[mask]
    s = score[mask]
    if len(np.unique(y)) < 2:
        return np.nan
    # Mann-Whitney AUC implementation.
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(s) + 1)
    n_pos = y.sum()
    n_neg = len(y) - n_pos
    rank_sum_pos = ranks[y == 1].sum()
    return (rank_sum_pos - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def run_all() -> str:
    pd.set_option("display.width", 240)
    pd.set_option("display.max_columns", 50)
    pd.set_option("display.float_format", lambda x: f"{x:.6f}")

    df = load_spy()
    lines: List[str] = []
    all_contrasts = []
    auc_rows = []

    lines.append("REAL-TIME HAZARD SIGNAL BACKTEST")
    lines.append("=" * 110)
    lines.append("Features: lagged accumulated return + lagged realized volatility. No VIX, no MA.")
    lines.append("Prediction: expanding walk-forward empirical-Bayes hazard table, trained only on prior rows.")
    lines.append(f"Test start: {TEST_START}; aftershock removed: age <= {AFTERSHOCK_CUTOFF}; min training days: {MIN_TRAIN_DAYS}; prior strength: {PRIOR_STRENGTH}")
    lines.append("")

    for threshold in THRESHOLDS:
        lines.append("\n" + "#" * 110)
        lines.append(f"THRESHOLD: drawdown crash-entry <= {threshold:.1%}")
        lines.append("#" * 110)
        for lb in LOOKBACKS:
            pred = walkforward_predict(df, lb, threshold, include_age_bucket=False)
            test = pred[(pred["date"] >= pd.Timestamp(TEST_START)) & pred["pred_hazard"].notna()].copy()
            q, contrast, state = summarize_predictions(pred, threshold, lb)
            if not contrast.empty:
                all_contrasts.append(contrast)
            auc_daily = maybe_auc(test["crash_event"].values.astype(float), test["pred_hazard"].values.astype(float)) if not test.empty else np.nan
            auc_fwd21 = maybe_auc(test["fwd_crash_21"].values.astype(float), test["pred_hazard"].values.astype(float)) if not test.empty else np.nan
            auc_fwd63 = maybe_auc(test["fwd_crash_63"].values.astype(float), test["pred_hazard"].values.astype(float)) if not test.empty else np.nan
            auc_rows.append({
                "threshold": threshold,
                "lookback": lb,
                "test_days": len(test),
                "daily_auc": auc_daily,
                "fwd21_auc": auc_fwd21,
                "fwd63_auc": auc_fwd63,
                "events_daily": test["crash_event"].sum() if not test.empty else 0,
                "events_fwd21": test["fwd_crash_21"].sum() if not test.empty else 0,
                "events_fwd63": test["fwd_crash_63"].sum() if not test.empty else 0,
            })

            lines.append("\n" + "=" * 110)
            lines.append(f"LOOKBACK {lb}D: PREDICTED HAZARD QUINTILES")
            lines.append("=" * 110)
            lines.append(q.to_string(index=False) if not q.empty else "No test data.")

            lines.append("\n" + "-" * 110)
            lines.append(f"LOOKBACK {lb}D: TOP VS BOTTOM HAZARD CONTRAST")
            lines.append("-" * 110)
            lines.append(contrast.to_string(index=False) if not contrast.empty else "No contrast.")

            lines.append("\n" + "-" * 110)
            lines.append(f"LOOKBACK {lb}D: STATE TABLE SORTED BY AVG PREDICTED HAZARD")
            lines.append("-" * 110)
            lines.append(state.head(12).to_string(index=False) if not state.empty else "No states.")

    if all_contrasts:
        con = pd.concat(all_contrasts, ignore_index=True)
        con["threshold_label"] = con["threshold"].map(lambda x: f"{x:.1%}")
        lines.append("\n" + "#" * 110)
        lines.append("SUMMARY: TOP VS BOTTOM HAZARD CONTRASTS")
        lines.append("#" * 110)
        keep = [
            "threshold_label", "lookback", "test_prior_daily_hazard", "top_daily_hazard", "bottom_daily_hazard",
            "top_vs_bottom_hazard_ratio", "top_prob_fwd_crash_21", "bottom_prob_fwd_crash_21",
            "top_prob_fwd_crash_63", "bottom_prob_fwd_crash_63", "top_avg_fwd_dd_21", "bottom_avg_fwd_dd_21",
        ]
        lines.append(con[keep].to_string(index=False))

    auc_df = pd.DataFrame(auc_rows)
    if not auc_df.empty:
        auc_df["threshold_label"] = auc_df["threshold"].map(lambda x: f"{x:.1%}")
        lines.append("\n" + "#" * 110)
        lines.append("AUC DIAGNOSTICS")
        lines.append("#" * 110)
        lines.append(auc_df[["threshold_label", "lookback", "test_days", "events_daily", "daily_auc", "events_fwd21", "fwd21_auc", "events_fwd63", "fwd63_auc"]].to_string(index=False))

    return "\n".join(lines)


if __name__ == "__main__":
    output = run_all()
    print(output)
