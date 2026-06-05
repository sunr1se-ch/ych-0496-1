import numpy as np
import pandas as pd
from typing import Dict, Tuple, Optional, List


def fit_quadratic(x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    coeffs = np.polyfit(x, y, 2)
    x_fit = np.linspace(x.min(), x.max(), 200)
    y_fit = np.polyval(coeffs, x_fit)
    return x_fit, y_fit


def find_optimal_force(x: np.ndarray, y: np.ndarray) -> float:
    coeffs = np.polyfit(x, y, 2)
    a, b, c = coeffs
    if a > 0:
        optimal_x = -b / (2 * a)
        optimal_x = max(x.min(), min(x.max(), optimal_x))
    else:
        optimal_x = x[np.argmin(y)]
    return float(optimal_x)


def compute_recommended_range(df: pd.DataFrame) -> Optional[Tuple[float, float]]:
    if df.empty:
        return None
    rpm_groups = df.groupby("rpm")
    if len(rpm_groups) == 0:
        return None
    intervals = []

    for rpm, group in rpm_groups:
        x = group["tracking_force_g"].values
        y = group["thd_pct"].values
        if len(x) == 0:
            continue
        min_thd_force = x[np.argmin(y)]
        intervals.append((min_thd_force - 0.1, min_thd_force + 0.1))

    if len(intervals) == 0:
        return None

    lower = max(interval[0] for interval in intervals)
    upper = min(interval[1] for interval in intervals)

    if lower > upper:
        return None

    return round(lower, 3), round(upper, 3)


def get_fit_by_rpm(df: pd.DataFrame) -> Dict[int, Dict]:
    result = {}
    if df.empty:
        return result
    for rpm, group in df.groupby("rpm"):
        x = group["tracking_force_g"].values
        y = group["thd_pct"].values
        if len(x) == 0:
            continue
        x_fit, y_fit = fit_quadratic(x, y)
        optimal = find_optimal_force(x, y)
        coeffs = np.polyfit(x, y, 2)
        thd_at_optimal = np.polyval(coeffs, optimal)
        result[int(rpm)] = {
            "x": x,
            "y": y,
            "x_fit": x_fit,
            "y_fit": y_fit,
            "optimal_force": round(optimal, 3),
            "min_thd": round(float(thd_at_optimal), 4)
        }
    return result


def assign_force_bins(df: pd.DataFrame, bin_width: float = 0.05) -> pd.DataFrame:
    df = df.copy()
    min_force = df["tracking_force_g"].min()
    df["force_bin"] = (np.floor((df["tracking_force_g"] - min_force) / bin_width) * bin_width + min_force).round(3)
    return df


def compute_channel_imbalance(df: pd.DataFrame, bin_width: float = 0.05) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()

    df_binned = assign_force_bins(df, bin_width)

    grouped = df_binned.groupby(["rpm", "force_bin", "channel"]).agg(
        thd_median=("thd_pct", "median"),
        sample_count=("thd_pct", "count")
    ).reset_index()

    pivoted = grouped.pivot(
        index=["rpm", "force_bin"],
        columns="channel",
        values=["thd_median", "sample_count"]
    ).reset_index()

    pivoted.columns = ["rpm", "force_bin", "thd_L", "thd_R", "count_L", "count_R"]

    pivoted["delta_thd_pct"] = np.abs(pivoted["thd_L"] - pivoted["thd_R"])

    pivoted = pivoted.dropna(subset=["thd_L", "thd_R"])

    return pivoted


def get_imbalanced_sessions(df: pd.DataFrame, imbalance_df: pd.DataFrame,
                             threshold: float = 0.15) -> pd.DataFrame:
    if df.empty or imbalance_df.empty:
        return pd.DataFrame()

    imbalanced_bins = imbalance_df[imbalance_df["delta_thd_pct"] > threshold]

    if imbalanced_bins.empty:
        return pd.DataFrame()

    df_binned = assign_force_bins(df)

    merged = df_binned.merge(
        imbalanced_bins[["rpm", "force_bin", "delta_thd_pct"]],
        on=["rpm", "force_bin"],
        how="inner"
    )

    return merged.drop(columns=["force_bin"])


def add_channel_delta_column(df: pd.DataFrame, bin_width: float = 0.05) -> pd.DataFrame:
    if df.empty:
        df = df.copy()
        df["channel_delta_pct"] = np.nan
        return df

    imbalance_df = compute_channel_imbalance(df, bin_width)

    if imbalance_df.empty:
        df = df.copy()
        df["channel_delta_pct"] = np.nan
        return df

    df_binned = assign_force_bins(df, bin_width)

    delta_map = {}
    for _, row in imbalance_df.iterrows():
        key = (int(row["rpm"]), float(row["force_bin"]))
        delta_map[key] = row["delta_thd_pct"]

    df_binned["channel_delta_pct"] = df_binned.apply(
        lambda r: delta_map.get((int(r["rpm"]), float(r["force_bin"])), np.nan),
        axis=1
    )

    return df_binned.drop(columns=["force_bin"])
