import numpy as np
import pandas as pd
from typing import Dict, Tuple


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


def compute_recommended_range(df: pd.DataFrame) -> Tuple[float, float]:
    rpm_groups = df.groupby("rpm")
    intervals = []

    for rpm, group in rpm_groups:
        x = group["tracking_force_g"].values
        y = group["thd_pct"].values
        optimal = find_optimal_force(x, y)
        intervals.append((optimal - 0.1, optimal + 0.1))

    lower = max(interval[0] for interval in intervals)
    upper = min(interval[1] for interval in intervals)

    if lower > upper:
        mid = (lower + upper) / 2
        lower = mid - 0.05
        upper = mid + 0.05

    return round(lower, 3), round(upper, 3)


def get_fit_by_rpm(df: pd.DataFrame) -> Dict[int, Dict]:
    result = {}
    for rpm, group in df.groupby("rpm"):
        x = group["tracking_force_g"].values
        y = group["thd_pct"].values
        x_fit, y_fit = fit_quadratic(x, y)
        optimal = find_optimal_force(x, y)
        result[int(rpm)] = {
            "x": x,
            "y": y,
            "x_fit": x_fit,
            "y_fit": y_fit,
            "optimal_force": round(optimal, 3),
            "min_thd": round(float(y.min()), 4)
        }
    return result
