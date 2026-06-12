from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
RAW_CSV = PROJECT_ROOT / "data" / "data analytic dataset" / "2018-2019_Daily_Attendance_with_weather.csv"
CLEANED_CSV = PROJECT_ROOT / "data" / "data analytic dataset" / "2018-2019_Daily_Attendance_with_weather_cleaned.csv"
DEFAULT_CSV = CLEANED_CSV if CLEANED_CSV.exists() else RAW_CSV
OUT_DIR = PROJECT_ROOT / "result" / "analytics" / "model_comparison"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_daily_frame(csv_path: Path = DEFAULT_CSV) -> pd.DataFrame:
    """
    Build a daily attendance frame aggregated across schools.
    Requires columns: Date, Enrolled, Present.
    Optional weather columns: temp_max, temp_min, precipitation.
    """
    df = pd.read_csv(csv_path, parse_dates=["Date"])

    daily = (
        df.groupby("Date")[["Enrolled", "Present"]]
        .sum()
        .reset_index()
        .sort_values("Date")
    )
    daily["attendance_rate"] = daily["Present"] / daily["Enrolled"] * 100.0

    # Bring weather features if available.
    for c in ["temp_max", "temp_min", "precipitation"]:
        if c in df.columns:
            weather_daily = df.groupby("Date")[c].mean().reset_index()
            daily = daily.merge(weather_daily, on="Date", how="left")

    return daily


def build_series_and_exog(daily: pd.DataFrame) -> Tuple[pd.Series, pd.DataFrame]:
    """
    Build business-day target series + exogenous matrix.
    Exog always includes day-of-week, and weather fields if present.
    """
    # Use calendar days so the model also sees weekends.
    # IMPORTANT: the source dataset typically has no weekend rows, so do NOT
    # forward-fill attendance into weekends (that creates fake weekend attendance).
    ts = daily.set_index("Date")["attendance_rate"].asfreq("D")
    weekend_mask = ts.index.dayofweek >= 5
    ts.loc[weekend_mask & ts.isna()] = 0.0
    ts = ts.ffill()
    exog = pd.DataFrame(index=ts.index)
    exog["dow"] = ts.index.dayofweek.astype(float)

    for c in ["temp_max", "temp_min", "precipitation"]:
        if c in daily.columns:
            exog[c] = daily.set_index("Date")[c].reindex(ts.index).ffill().astype(float)

    return ts, exog


def split_train_test(ts: pd.Series, test_size: int = 20) -> Tuple[pd.Series, pd.Series]:
    if test_size <= 0 or test_size >= len(ts):
        raise ValueError("test_size must be in (0, len(ts))")
    return ts.iloc[:-test_size], ts.iloc[-test_size:]


def split_exog(exog: pd.DataFrame, test_size: int = 20) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if test_size <= 0 or test_size >= len(exog):
        raise ValueError("test_size must be in (0, len(exog))")
    return exog.iloc[:-test_size], exog.iloc[-test_size:]


def compute_metrics(actual: pd.Series, pred: pd.Series) -> Dict[str, float]:
    actual = actual.astype(float)
    pred = pred.astype(float)
    rmse = float(np.sqrt(np.mean((actual.values - pred.values) ** 2)))
    safe_actual = np.where(np.abs(actual.values) < 1e-9, np.nan, actual.values)
    mape = float(np.nanmean(np.abs((actual.values - pred.values) / safe_actual)) * 100.0)
    return {"rmse": rmse, "mape": mape}


def build_supervised_features(
    ts: pd.Series,
    exog: pd.DataFrame,
    *,
    max_lag: int = 10,
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Build tabular supervised features for tree/boosting models.
    Features:
      - exogenous variables (dow/weather)
      - lag features of target
      - rolling mean/std of target
    """
    df = pd.DataFrame(index=ts.index)

    for c in exog.columns:
        df[c] = exog[c].astype(float)

    for lag in range(1, max_lag + 1):
        df[f"lag_{lag}"] = ts.shift(lag)

    df["roll_mean_3"] = ts.shift(1).rolling(3).mean()
    df["roll_mean_5"] = ts.shift(1).rolling(5).mean()
    df["roll_std_5"] = ts.shift(1).rolling(5).std()

    y = ts.copy()
    mask = df.notna().all(axis=1)
    return df.loc[mask], y.loc[mask]

