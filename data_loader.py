import pandas as pd
from pathlib import Path

DATA_PATH = Path(__file__).parent / "sample_stylus.csv"
WOW_FLUTTER_THRESHOLD = 0.35


def load_raw_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    return df


def filter_wow_flutter(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    mask = df["wow_flutter_pct"] <= WOW_FLUTTER_THRESHOLD
    filtered = df[mask].reset_index(drop=True)
    removed = int((~mask).sum())
    return filtered, removed


def filter_force_range(df: pd.DataFrame, min_force: float, max_force: float) -> pd.DataFrame:
    mask = (df["tracking_force_g"] >= min_force) & (df["tracking_force_g"] <= max_force)
    return df[mask].reset_index(drop=True)


def get_force_range(df: pd.DataFrame) -> tuple[float, float]:
    if df.empty:
        return 0.0, 0.0
    return float(df["tracking_force_g"].min()), float(df["tracking_force_g"].max())
