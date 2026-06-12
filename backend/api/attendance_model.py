from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import os
from datetime import date

import numpy as np
import pandas as pd
import pickle
import requests


PROJECT_ROOT = Path(__file__).resolve().parents[2]
# Weather-enhanced dataset paths (cleaned preferred if available)
RAW_CSV_PATH = PROJECT_ROOT / "data" / "data analytic dataset" / "2018-2019_Daily_Attendance_with_weather.csv"
CLEANED_CSV_PATH = PROJECT_ROOT / "data" / "data analytic dataset" / "2018-2019_Daily_Attendance_with_weather_cleaned.csv"
CSV_PATH = CLEANED_CSV_PATH if CLEANED_CSV_PATH.exists() else RAW_CSV_PATH
# Optional: point to merged / school-only daily CSV (Date, Enrolled, Present, temp_max, temp_min, precipitation)
TRAINING_CSV_OVERRIDE = (os.getenv("ATTENDANCE_TRAINING_CSV") or "").strip()

MODEL_DIR = PROJECT_ROOT / "data" / "models"
MODEL_PATH = MODEL_DIR / "attendance_xgboost.pkl"
MAX_LAG = 14
# Weekend rows use pred=0 for display. For autoregressive ``history_vals``, ``zeros`` matches
# training (weekend y=0). ``ffill_last_school_day`` keeps the last weekday prediction in the
# buffer (can misalign lags vs training). Override: ATTENDANCE_FORECAST_WEEKEND_HISTORY_MODE.
_WEEKEND_HISTORY_MODE = (os.getenv("ATTENDANCE_FORECAST_WEEKEND_HISTORY_MODE") or "zeros").strip().lower()
# If booster returns NaN/inf or absurdly low % on a weekday (common with bad features / long
# calendar recursion), blend toward typical **weekday** training mean. Set to 0 to disable.
_RESCUE_BLEND = float(os.getenv("ATTENDANCE_FORECAST_RESCUE_BLEND") or "0.62")
_RESCUE_BELOW_PCT = float(os.getenv("ATTENDANCE_FORECAST_RESCUE_BELOW_PCT") or "22")


def _load_attendance_frame() -> pd.DataFrame:
    """
    Load daily attendance + weather for forecasting.

    - Default: NYC public CSV (many schools per date → groupby Date sum).
    - If ``ATTENDANCE_TRAINING_CSV`` is set to a pre-aggregated daily file (one row per Date, no School DBN),
      that file is used as-is (school merge export / school-only history).
    """
    path = Path(TRAINING_CSV_OVERRIDE) if TRAINING_CSV_OVERRIDE else CSV_PATH
    if not path.exists():
        raise FileNotFoundError(str(path))

    df = pd.read_csv(path, parse_dates=["Date"])

    if "School DBN" in df.columns:
        daily = (
            df.groupby("Date")[["Enrolled", "Present", "temp_max", "temp_min", "precipitation"]]
            .sum()
            .reset_index()
            .sort_values("Date")
        )
    else:
        need = {"Date", "Enrolled", "Present", "temp_max", "temp_min", "precipitation"}
        missing = need - set(df.columns)
        if missing:
            raise ValueError(f"Training CSV missing columns {sorted(missing)}: got {list(df.columns)}")
        daily = df[list(need)].copy().sort_values("Date")

    daily["attendance_rate"] = daily["Present"] / daily["Enrolled"] * 100.0
    return daily


def _make_series_and_exog() -> tuple[pd.Series, pd.DataFrame]:
    """
    Build the target series (attendance_rate) and exogenous matrix including:
      - day-of-week
      - temperature max/min
      - precipitation
    All aligned on a calendar-day index (includes weekends).
    """
    daily = _load_attendance_frame()

    # Calendar-day index so we can model weekends explicitly.
    # IMPORTANT: the source dataset has NO weekend rows. We must NOT forward-fill
    # attendance into weekends (that creates fake weekend attendance).
    ts = daily.set_index("Date")["attendance_rate"].asfreq("D")
    weekend_mask = ts.index.dayofweek >= 5
    ts.loc[weekend_mask & ts.isna()] = 0.0
    # Fill any remaining gaps (e.g., missing weekdays) forward.
    ts = ts.ffill()

    # Reindex weather features to same calendar-day index
    weather = (
        daily.set_index("Date")[["temp_max", "temp_min", "precipitation"]]
        .reindex(ts.index)
        .ffill()
    )

    dow = ts.index.dayofweek.astype(float)
    exog = pd.DataFrame(
        {
            "dow": dow,
            "temp_max": weather["temp_max"].astype(float),
            "temp_min": weather["temp_min"].astype(float),
            "precipitation": weather["precipitation"].astype(float),
        },
        index=ts.index,
    )
    return ts, exog


def _forecast_lat_lon_from_env() -> Optional[Tuple[float, float]]:
    """If both ``SCHOOL_WEATHER_LAT`` and ``SCHOOL_WEATHER_LON`` are set (no defaults), use Open-Meteo for future exog."""
    la = (os.getenv("SCHOOL_WEATHER_LAT") or "").strip()
    lo = (os.getenv("SCHOOL_WEATHER_LON") or "").strip()
    if la and lo:
        return float(la), float(lo)
    return None


def _use_open_meteo_for_future_exog() -> bool:
    v = (os.getenv("ATTENDANCE_OPEN_METEO_FUTURE_EXOG") or "1").strip().lower()
    if v in ("0", "false", "no", "off"):
        return False
    return _forecast_lat_lon_from_env() is not None


def _open_meteo_parse_daily_series(data: dict) -> Dict[str, Tuple[float, float, float]]:
    """Map YYYY-MM-DD -> (temp_max, temp_min, precipitation)."""
    daily = data.get("daily") or {}
    times = daily.get("time") or []
    out: Dict[str, Tuple[float, float, float]] = {}
    tmax_a = daily.get("temperature_2m_max") or []
    tmin_a = daily.get("temperature_2m_min") or []
    prec_a = daily.get("precipitation_sum") or []

    def _fv(arr: list, i: int) -> float:
        if i >= len(arr):
            return 0.0
        v = arr[i]
        if v is None:
            return 0.0
        return float(v)

    for i, t in enumerate(times):
        if not t:
            continue
        key = str(t)[:10]
        out[key] = (_fv(tmax_a, i), _fv(tmin_a, i), _fv(prec_a, i))
    return out


def _open_meteo_archive_range(
    start_d: date, end_d: date, lat: float, lon: float, *, timeout_sec: float = 35.0
) -> Dict[str, Tuple[float, float, float]]:
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_d.isoformat(),
        "end_date": end_d.isoformat(),
        "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum",
        "timezone": "auto",
    }
    r = requests.get(url, params=params, timeout=timeout_sec)
    r.raise_for_status()
    return _open_meteo_parse_daily_series(r.json())


def _open_meteo_forecast_days(lat: float, lon: float, forecast_days: int, *, timeout_sec: float = 35.0) -> Dict[str, Tuple[float, float, float]]:
    """Open-Meteo forecast from real-world today for up to ``forecast_days`` (capped at 16)."""
    url = "https://api.open-meteo.com/v1/forecast"
    fd = max(1, min(int(forecast_days), 16))
    params = {
        "latitude": lat,
        "longitude": lon,
        "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum",
        "forecast_days": fd,
        "timezone": "auto",
        "models": "best_match",
    }
    r = requests.get(url, params=params, timeout=timeout_sec)
    r.raise_for_status()
    return _open_meteo_parse_daily_series(r.json())


def _weekday_mean_exog_row(dt_ts: pd.Timestamp, hist_weather: pd.DataFrame, weekday_means: pd.DataFrame) -> Dict[str, float]:
    d = float(int(dt_ts.dayofweek))
    row: Dict[str, float] = {"dow": d}
    match = weekday_means[weekday_means["dow"] == d]
    if not match.empty:
        row["temp_max"] = float(match["temp_max"].iloc[0])
        row["temp_min"] = float(match["temp_min"].iloc[0])
        row["precipitation"] = float(match["precipitation"].iloc[0])
    else:
        row["temp_max"] = float(hist_weather["temp_max"].mean())
        row["temp_min"] = float(hist_weather["temp_min"].mean())
        row["precipitation"] = float(hist_weather["precipitation"].mean())
    return row


def _make_future_exog(index: pd.DatetimeIndex, hist_weather: pd.DataFrame) -> Tuple[pd.DataFrame, str]:
    """
    Build exogenous variables for future prediction dates.

    Default: day-of-week + average historical weather per weekday (same as before).

    When ``ATTENDANCE_OPEN_METEO_FUTURE_EXOG`` is not disabled and both ``SCHOOL_WEATHER_LAT`` and
    ``SCHOOL_WEATHER_LON`` are set: merge **Open-Meteo archive** (reanalysis for calendar days before today)
    and **Open-Meteo forecast** (for real-world today onward, up to 16 days ahead). Any date still missing
    falls back to the weekday-mean approximation.

    Returns ``(exog_future, mode_tag)``.
    """
    hist_weather = hist_weather.copy()
    hist_weather["dow"] = hist_weather.index.dayofweek
    weekday_means = (
        hist_weather.groupby("dow")[["temp_max", "temp_min", "precipitation"]]
        .mean()
        .reset_index()
    )

    latlon = _forecast_lat_lon_from_env()
    meteo_by_day: Dict[str, Tuple[float, float, float]] = {}
    if _use_open_meteo_for_future_exog() and latlon is not None:
        lat, lon = latlon
        today = date.today()
        cal_dates = sorted({pd.Timestamp(d).normalize().date() for d in index})
        arch_dates = [d for d in cal_dates if d < today]
        fc_dates = [d for d in cal_dates if d >= today]

        try:
            if arch_dates:
                meteo_by_day.update(_open_meteo_archive_range(min(arch_dates), max(arch_dates), lat, lon))
            if fc_dates:
                need = (max(fc_dates) - today).days + 1
                meteo_by_day.update(_open_meteo_forecast_days(lat, lon, need))
        except Exception:
            meteo_by_day = {}

    rows = []
    meteo_hits = 0
    for dt in index:
        d = float(int(dt.dayofweek))
        ds = str(pd.Timestamp(dt).normalize().date())
        if meteo_by_day and ds in meteo_by_day:
            tmax, tmin, prec = meteo_by_day[ds]
            rows.append({"dow": d, "temp_max": tmax, "temp_min": tmin, "precipitation": prec})
            meteo_hits += 1
        else:
            rows.append(_weekday_mean_exog_row(dt, hist_weather, weekday_means))

    if meteo_hits == 0:
        mode = "weekday_mean_only"
    elif meteo_hits == len(index):
        mode = "open_meteo_archive_plus_forecast"
    else:
        mode = "open_meteo_with_weekday_fallback"

    return pd.DataFrame(rows, index=index), mode


def _build_supervised_features(ts: pd.Series, exog: pd.DataFrame, max_lag: int = MAX_LAG):
    X = pd.DataFrame(index=ts.index)
    for c in exog.columns:
        X[c] = exog[c].astype(float)
    for lag in range(1, max_lag + 1):
        X[f"lag_{lag}"] = ts.shift(lag)
    X["roll_mean_3"] = ts.shift(1).rolling(3).mean()
    X["roll_mean_5"] = ts.shift(1).rolling(5).mean()
    X["roll_std_5"] = ts.shift(1).rolling(5).std()

    y = ts.copy()
    mask = X.notna().all(axis=1)
    return X.loc[mask], y.loc[mask]


def _train_xgboost(ts: pd.Series, exog: pd.DataFrame, max_lag: int = MAX_LAG):
    try:
        from xgboost import XGBRegressor
    except Exception as e:
        raise RuntimeError(
            "xgboost is required for attendance forecasting. Install with: pip install xgboost"
        ) from e

    X, y = _build_supervised_features(ts, exog, max_lag=max_lag)
    model = XGBRegressor(
        n_estimators=500,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X, y)

    pred_train = pd.Series(model.predict(X), index=X.index)
    resid_std = float((y - pred_train).std(ddof=1))
    if not np.isfinite(resid_std) or resid_std <= 0:
        resid_std = 1.0

    return {
        "model_name": "XGBoostRegressor",
        "model": model,
        "feature_columns": list(X.columns),
        "max_lag": max_lag,
        "residual_std": resid_std,
    }


def train_and_save_best_model() -> Path:
    """
    Train the production forecaster (XGBoostRegressor) once and save artifact for API inference.
    """
    ts, exog = _make_series_and_exog()
    artifact = _train_xgboost(ts, exog, max_lag=MAX_LAG)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(artifact, f)
    return MODEL_PATH


def _load_or_train_best_model():
    if MODEL_PATH.exists():
        with open(MODEL_PATH, "rb") as f:
            return pickle.load(f)
    # Fallback: train once on demand if artifact not found.
    train_and_save_best_model()
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


def _make_one_feature_row(
    history_vals: list[float],
    exog_row: dict,
    *,
    max_lag: int,
    feature_columns: list[str],
) -> pd.DataFrame:
    feats: Dict[str, float] = {}
    for k, v in exog_row.items():
        feats[k] = float(v)

    for lag in range(1, max_lag + 1):
        feats[f"lag_{lag}"] = float(history_vals[-lag])

    last3 = history_vals[-3:]
    last5 = history_vals[-5:]
    feats["roll_mean_3"] = float(np.mean(last3))
    feats["roll_mean_5"] = float(np.mean(last5))
    feats["roll_std_5"] = float(np.std(last5, ddof=1)) if len(last5) >= 2 else 0.0
    if not np.isfinite(feats["roll_std_5"]):
        feats["roll_std_5"] = 0.0

    row = pd.DataFrame([feats])
    # Ensure strict feature ordering expected by model
    row = row.reindex(columns=feature_columns)
    return row


def _sanitize_pct(x: Any) -> float:
    """Keep JSON finite; NaN from the booster would otherwise break mobile formatting."""
    v = float(np.float64(x))
    if not np.isfinite(v):
        return 0.0
    return float(np.clip(v, 0.0, 100.0))


def _finite_or(v: Any, fallback: float) -> float:
    try:
        x = float(np.float64(v))
    except (TypeError, ValueError):
        return float(fallback)
    if not np.isfinite(x):
        return float(fallback)
    return float(x)


def _weekday_training_mean(ts: pd.Series) -> float:
    wd = ts[ts.index.dayofweek < 5].astype(float)
    if wd.empty:
        return 90.0
    m = float(wd.mean())
    return m if np.isfinite(m) else 90.0


def _prepare_predict_row(
    row: pd.DataFrame,
    *,
    feature_columns: list[str],
    fill: float,
) -> pd.DataFrame:
    """XGBoost + reindex can yield NaNs; those often become 0%% after sanitize."""
    out = row.reindex(columns=feature_columns).astype(np.float64)
    out = out.replace([np.inf, -np.inf], np.nan).fillna(float(fill))
    return out


def _weekday_dates_from(start: pd.Timestamp, count: int) -> pd.DatetimeIndex:
    """First ``count`` Mon–Fri days on/after ``start`` (no Sat/Sun rows)."""
    out: List[pd.Timestamp] = []
    cur = start.normalize()
    while len(out) < count:
        if int(cur.dayofweek) < 5:
            out.append(cur)
        cur = cur + pd.Timedelta(days=1)
    return pd.DatetimeIndex(out)


def forecast_attendance(
    days: int = 10,
    start_date: Optional[str] = None,
    *,
    weekdays_only: bool = False,
) -> Dict[str, Any]:
    """
    Forecast `days` calendar days using XGBoostRegressor.

    If ``start_date`` (YYYY-MM-DD) is set, the window starts on that day (for calendar UI).
    If omitted, the first day is the day after the last date in the training CSV.

    If ``weekdays_only`` is True, ``days`` is the number of **school days** returned (Mon–Fri only).
    Weekend rows are omitted so UI "next N weekdays" can match by ``date`` without Sat/Sun slots.
    Requires ``start_date`` when weekdays_only is True (use the first predictive day).

    Returns ``{"forecast": [...], "history_last_date": "YYYY-MM-DD"}``.
    """
    if days <= 0:
        raise ValueError("days must be a positive integer")
    if weekdays_only and not (start_date and str(start_date).strip()):
        raise ValueError("weekdays_only requires start_date (YYYY-MM-DD)")

    ts, exog = _make_series_and_exog()
    artifact = _load_or_train_best_model()
    model = artifact["model"]
    feature_columns = artifact["feature_columns"]
    max_lag = int(artifact["max_lag"])
    resid_std = float(artifact["residual_std"])

    last_date = ts.index[-1]
    if start_date and str(start_date).strip():
        start = pd.Timestamp(str(start_date).strip()[:10]).normalize()
        if getattr(start, "tzinfo", None) is not None:
            start = pd.Timestamp(start.date())
        if weekdays_only:
            future_index = _weekday_dates_from(start, days)
        else:
            future_index = pd.date_range(start=start, periods=days, freq="D")
    else:
        if weekdays_only:
            raise ValueError("weekdays_only requires start_date")
        future_index = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=days, freq="D")

    hist_weather = exog[["temp_max", "temp_min", "precipitation"]]
    exog_future, exog_weather_mode = _make_future_exog(future_index, hist_weather)
    history_vals = [float(v) for v in ts.values]
    preds: List[float] = []
    lower: List[float] = []
    upper: List[float] = []

    if len(history_vals) < max_lag:
        raise ValueError(f"Not enough history to forecast: need at least {max_lag} points.")

    train_wd_mean = _weekday_training_mean(ts)
    ex_tm_mean = float(np.nanmean(hist_weather["temp_max"].astype(float).to_numpy()))
    ex_tn_mean = float(np.nanmean(hist_weather["temp_min"].astype(float).to_numpy()))
    ex_pr_mean = float(np.nanmean(hist_weather["precipitation"].astype(float).to_numpy()))
    if not np.isfinite(ex_tm_mean):
        ex_tm_mean = 20.0
    if not np.isfinite(ex_tn_mean):
        ex_tn_mean = 18.0
    if not np.isfinite(ex_pr_mean):
        ex_pr_mean = 0.0

    wd_mask = ts.index.dayofweek < 5
    last_school_rate = float(ts.loc[wd_mask].iloc[-1]) if bool(wd_mask.any()) else float(train_wd_mean)
    if not np.isfinite(last_school_rate):
        last_school_rate = float(train_wd_mean)

    rescue_on = _RESCUE_BELOW_PCT > 0 and 0 < _RESCUE_BLEND <= 1

    for dt in future_index:
        # Business rule: if there is no school on weekends, force attendance to 0.
        # The raw dataset has no weekend rows; weekend targets are synthetic zeros.
        if int(dt.dayofweek) >= 5:
            pred = 0.0
            preds.append(pred)
            lower.append(0.0)
            upper.append(0.0)
            if _WEEKEND_HISTORY_MODE in ("ffill_last_school_day", "ffill"):
                history_vals.append(float(last_school_rate))
            else:
                history_vals.append(0.0)
            continue

        ex = exog_future.loc[dt]
        ex_row = {
            "dow": float(dt.dayofweek),
            "temp_max": _finite_or(ex["temp_max"], ex_tm_mean),
            "temp_min": _finite_or(ex["temp_min"], ex_tn_mean),
            "precipitation": _finite_or(ex["precipitation"], ex_pr_mean),
        }
        row = _make_one_feature_row(
            history_vals,
            ex_row,
            max_lag=max_lag,
            feature_columns=feature_columns,
        )
        row = _prepare_predict_row(row, feature_columns=feature_columns, fill=float(train_wd_mean))
        raw_pred = float(model.predict(row)[0])
        if not np.isfinite(raw_pred):
            raw_pred = float(train_wd_mean)
        pred_clipped = _sanitize_pct(raw_pred)
        if rescue_on and int(dt.dayofweek) < 5 and pred_clipped < _RESCUE_BELOW_PCT:
            w = float(_RESCUE_BLEND)
            pred_clipped = float(np.clip((1.0 - w) * pred_clipped + w * train_wd_mean, 0.0, 100.0))
        center = float(pred_clipped)
        lo_raw = center - 1.96 * resid_std
        hi_raw = center + 1.96 * resid_std
        preds.append(pred_clipped)
        lower.append(_sanitize_pct(lo_raw))
        upper.append(_sanitize_pct(hi_raw))
        last_school_rate = float(pred_clipped)
        history_vals.append(float(pred_clipped))

    out: List[Dict] = []
    for dt, pred, lo, hi in zip(future_index, preds, lower, upper):
        is_wk = int(dt.dayofweek) >= 5
        out.append(
            {
                "date": str(dt.date()),
                "pred": float(pred),
                "lower": float(lo),
                "upper": float(hi),
                "weekday_mon0": int(dt.dayofweek),
                "is_weekend": bool(is_wk),
            }
        )

    return {
        "forecast": out,
        "history_last_date": str(last_date.date()),
        "weekdays_only": bool(weekdays_only),
        "futureExogWeatherMode": exog_weather_mode,
        "weekendHistoryMode": _WEEKEND_HISTORY_MODE,
        "trainWeekdayMeanPct": round(float(train_wd_mean), 4),
        "forecastRescueBlend": float(_RESCUE_BLEND) if rescue_on else 0.0,
        "forecastRescueBelowPct": float(_RESCUE_BELOW_PCT) if rescue_on else 0.0,
    }

