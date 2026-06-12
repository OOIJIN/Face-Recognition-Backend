"""
Local SQLite store for school-level daily attendance + weather, for retraining the forecast model.

Weather source (no API key):
  Open-Meteo (https://open-meteo.com/) — free HTTP JSON APIs.
  - **Past / historical calendar days:** ``archive-api.open-meteo.com`` (reanalysis / records).
  - **Today and upcoming days:** ``api.open-meteo.com`` forecast with ``models=best_match`` where supported.

  The **attendance rate forecaster** (``forecast_attendance`` / ``GET /analytics/attendance_forecast``) can also
  blend the same archive + forecast for future exogenous weather when both ``SCHOOL_WEATHER_LAT`` and
  ``SCHOOL_WEATHER_LON`` are set and ``ATTENDANCE_OPEN_METEO_FUTURE_EXOG`` is not ``0`` (see ``attendance_model.py``).

Coordinate priority for Open-Meteo (most specific wins):

1. Optional lat/lon on each ``POST /analytics/school_day`` body
2. Admin site saved in SQLite (``PUT /analytics/school/weather_location``) — use building-level
   decimal degrees (5–7 decimals); country-level centroids are much less accurate for weather cells
3. Environment ``SCHOOL_WEATHER_LAT`` / ``SCHOOL_WEATHER_LON`` (e.g. campus fallback)
4. Built-in default (Singapore example) if nothing else is set
"""

from __future__ import annotations

import os
import sqlite3
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ANALYTICS_DIR = PROJECT_ROOT / "data" / "analytics"
DB_PATH = DATA_ANALYTICS_DIR / "school_attendance.sqlite"
DEFAULT_MERGED_CSV = DATA_ANALYTICS_DIR / "merged_training_daily.csv"
DEFAULT_SCHOOL_EXPORT_XLSX = DATA_ANALYTICS_DIR / "school_daily_export.xlsx"
DEFAULT_SCHOOL_EXPORT_CSV = DATA_ANALYTICS_DIR / "school_daily_export.csv"

# NYC-style CSV used as historical prior when merging (same paths as attendance_model)
_CLEANED = PROJECT_ROOT / "data" / "data analytic dataset" / "2018-2019_Daily_Attendance_with_weather_cleaned.csv"
_RAW = PROJECT_ROOT / "data" / "data analytic dataset" / "2018-2019_Daily_Attendance_with_weather.csv"
_NYC_CSV = _CLEANED if _CLEANED.exists() else _RAW


def _connect() -> sqlite3.Connection:
    DATA_ANALYTICS_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with _connect() as c:
        c.execute(
            """
            CREATE TABLE IF NOT EXISTS school_daily (
                day TEXT PRIMARY KEY,
                enrolled REAL NOT NULL,
                present REAL NOT NULL,
                temp_max REAL,
                temp_min REAL,
                precipitation REAL,
                weather_lat REAL,
                weather_lon REAL,
                weather_source TEXT,
                weather_fetched_at TEXT,
                notes TEXT,
                created_at TEXT NOT NULL
            )
            """
        )
        c.execute(
            """
            CREATE TABLE IF NOT EXISTS school_weather_site (
                singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
                latitude REAL NOT NULL,
                longitude REAL NOT NULL,
                place_label TEXT,
                updated_at TEXT NOT NULL
            )
            """
        )
        c.commit()


def _env_coords_if_set() -> Optional[Tuple[float, float]]:
    """Only when both vars are explicitly set in the environment (no defaults)."""
    la = (os.getenv("SCHOOL_WEATHER_LAT") or "").strip()
    lo = (os.getenv("SCHOOL_WEATHER_LON") or "").strip()
    if la and lo:
        return float(la), float(lo)
    return None


def _built_in_example_lat_lon() -> Tuple[float, float]:
    """Last-resort coordinates (Singapore example) when admin + env are unset."""
    return 1.3521, 103.8198


def get_admin_weather_location() -> Optional[Dict[str, Any]]:
    """Return saved admin site if present; does not include env fallback."""
    init_db()
    with _connect() as c:
        row = c.execute(
            "SELECT latitude, longitude, place_label, updated_at FROM school_weather_site WHERE singleton = 1"
        ).fetchone()
    if not row:
        return None
    return {
        "latitude": float(row["latitude"]),
        "longitude": float(row["longitude"]),
        "placeLabel": (row["place_label"] or "") or None,
        "updatedAt": row["updated_at"],
    }


def set_admin_weather_location(
    latitude: float,
    longitude: float,
    *,
    place_label: Optional[str] = None,
) -> Dict[str, Any]:
    """Persist campus/building coordinates for all future weather fetches unless overridden per request."""
    lat, lon = float(latitude), float(longitude)
    if not (-90.0 <= lat <= 90.0) or not (-180.0 <= lon <= 180.0):
        raise ValueError("latitude must be [-90,90] and longitude [-180,180]")
    init_db()
    now = datetime.now(timezone.utc).isoformat()
    with _connect() as c:
        c.execute(
            """
            INSERT INTO school_weather_site (singleton, latitude, longitude, place_label, updated_at)
            VALUES (1, ?, ?, ?, ?)
            ON CONFLICT(singleton) DO UPDATE SET
                latitude=excluded.latitude,
                longitude=excluded.longitude,
                place_label=excluded.place_label,
                updated_at=excluded.updated_at
            """,
            (lat, lon, (place_label or "").strip(), now),
        )
        c.commit()
    return get_admin_weather_location() or {}


def clear_admin_weather_location() -> None:
    init_db()
    with _connect() as c:
        c.execute("DELETE FROM school_weather_site WHERE singleton = 1")
        c.commit()


def resolve_weather_coordinates(
    *,
    latitude: Optional[float] = None,
    longitude: Optional[float] = None,
) -> Tuple[float, float, str]:
    """
    Returns (lat, lon, source) where source is request_body | admin_database | environment_default | built_in_default.
    """
    if latitude is not None and longitude is not None:
        return float(latitude), float(longitude), "request_body"
    admin = get_admin_weather_location()
    if admin is not None:
        return float(admin["latitude"]), float(admin["longitude"]), "admin_database"
    env_hit = _env_coords_if_set()
    if env_hit is not None:
        return env_hit[0], env_hit[1], "environment_default"
    lat0, lon0 = _built_in_example_lat_lon()
    return lat0, lon0, "built_in_default"


def fetch_open_meteo_daily_weather(
    day: date,
    latitude: float,
    longitude: float,
    *,
    timeout_sec: float = 20.0,
) -> Dict[str, Any]:
    """
    Fetch one calendar day of daily max/min temperature and precipitation sum.

    Uses Open-Meteo archive for past dates and forecast API for today/future so you do not need an API key.
    """
    ds = day.isoformat()
    today = date.today()
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": ds,
        "end_date": ds,
        "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum",
        "timezone": "auto",
    }
    if day < today:
        url = "https://archive-api.open-meteo.com/v1/archive"
    else:
        url = "https://api.open-meteo.com/v1/forecast"
        # Prefer highest-resolution model mix where the API supports it (near-term forecasts).
        params["models"] = "best_match"

    r = requests.get(url, params=params, timeout=timeout_sec)
    r.raise_for_status()
    data = r.json()
    daily = data.get("daily") or {}
    times = daily.get("time") or []
    if not times or times[0] != ds:
        raise RuntimeError(f"Open-Meteo returned no row for {ds}: {data!r:.800}")

    def _first_float(key: str) -> float:
        arr = daily.get(key) or []
        if not arr:
            return 0.0
        v = arr[0]
        if v is None:
            return 0.0
        return float(v)

    tmax = _first_float("temperature_2m_max")
    tmin = _first_float("temperature_2m_min")
    prec = _first_float("precipitation_sum")
    kind = "archive" if day < today else "forecast"
    return {
        "temp_max": tmax,
        "temp_min": tmin,
        "precipitation": prec,
        "weather_source": url.split("/")[2],
        "weather_kind": kind,
        "weather_fetched_at": datetime.now(timezone.utc).isoformat(),
    }


def upsert_school_day(
    day: date,
    enrolled: float,
    present: float,
    *,
    latitude: Optional[float] = None,
    longitude: Optional[float] = None,
    fetch_weather: bool = True,
    notes: Optional[str] = None,
    override_weather: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """
    Insert or replace one school day. When ``fetch_weather`` is True, fills temp_max/min and precipitation from Open-Meteo.
    Pass ``override_weather`` with keys temp_max, temp_min, precipitation to skip the HTTP call.
    """
    init_db()
    lat, lon, coord_src = resolve_weather_coordinates(latitude=latitude, longitude=longitude)

    if enrolled <= 0:
        raise ValueError("enrolled must be > 0")
    if present < 0 or present > enrolled:
        raise ValueError("present must be in [0, enrolled]")

    wx_src = "manual_override"
    wx_at = datetime.now(timezone.utc).isoformat()
    if override_weather:
        tmax = float(override_weather["temp_max"])
        tmin = float(override_weather["temp_min"])
        prec = float(override_weather.get("precipitation", 0.0))
    elif fetch_weather:
        w = fetch_open_meteo_daily_weather(day, lat, lon)
        tmax = float(w["temp_max"])
        tmin = float(w["temp_min"])
        prec = float(w["precipitation"])
        wx_src = str(w["weather_source"])
        wx_at = str(w["weather_fetched_at"])
        wx_kind = str(w.get("weather_kind") or "")
    else:
        tmax = tmin = prec = 0.0
        wx_src = "none"
        wx_kind = ""

    ds = day.isoformat()
    created = datetime.now(timezone.utc).isoformat()
    with _connect() as c:
        c.execute(
            """
            INSERT INTO school_daily (
                day, enrolled, present, temp_max, temp_min, precipitation,
                weather_lat, weather_lon, weather_source, weather_fetched_at, notes, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(day) DO UPDATE SET
                enrolled=excluded.enrolled,
                present=excluded.present,
                temp_max=excluded.temp_max,
                temp_min=excluded.temp_min,
                precipitation=excluded.precipitation,
                weather_lat=excluded.weather_lat,
                weather_lon=excluded.weather_lon,
                weather_source=excluded.weather_source,
                weather_fetched_at=excluded.weather_fetched_at,
                notes=excluded.notes,
                created_at=excluded.created_at
            """,
            (
                ds,
                enrolled,
                present,
                tmax,
                tmin,
                prec,
                lat,
                lon,
                wx_src,
                wx_at,
                notes or "",
                created,
            ),
        )
        c.commit()

    return {
        "day": ds,
        "enrolled": enrolled,
        "present": present,
        "temp_max": tmax,
        "temp_min": tmin,
        "precipitation": prec,
        "weather_source": wx_src,
        "weather_latitude": lat,
        "weather_longitude": lon,
        "weather_coordinates_source": coord_src,
        "weather_kind": wx_kind or None,
        "attendance_rate_pct": round(100.0 * present / enrolled, 4),
    }


def list_school_days(limit: int = 500) -> List[Dict[str, Any]]:
    init_db()
    lim = max(1, min(int(limit), 5000))
    with _connect() as c:
        rows = c.execute(
            f"SELECT * FROM school_daily ORDER BY day DESC LIMIT {lim}"
        ).fetchall()
    return [dict(r) for r in rows]


def school_days_dataframe() -> pd.DataFrame:
    init_db()
    with _connect() as c:
        df = pd.read_sql_query("SELECT * FROM school_daily ORDER BY day ASC", c)
    if df.empty:
        return df
    df["Date"] = pd.to_datetime(df["day"]).dt.normalize()
    df = df.rename(
        columns={
            "enrolled": "Enrolled",
            "present": "Present",
        }
    )
    return df


def env_weather_variables_set() -> bool:
    return _env_coords_if_set() is not None


def weather_location_export_df() -> pd.DataFrame:
    """Rows for Excel sheet ``Weather_site`` documenting how coordinates are resolved."""
    elat, elon, src = resolve_weather_coordinates()
    admin = get_admin_weather_location()
    rows: List[Dict[str, Any]] = [
        {"field": "effective_latitude", "value": elat},
        {"field": "effective_longitude", "value": elon},
        {"field": "coordinate_priority_used", "value": src},
    ]
    if admin:
        rows.extend(
            [
                {"field": "admin_saved_latitude", "value": admin["latitude"]},
                {"field": "admin_saved_longitude", "value": admin["longitude"]},
                {"field": "admin_place_label", "value": admin.get("placeLabel")},
                {"field": "admin_updated_at_utc", "value": admin.get("updatedAt")},
            ]
        )
    else:
        rows.append(
            {
                "field": "admin_saved_site",
                "value": "(not set — use PUT /analytics/school/weather_location from an admin UI)",
            }
        )
    if env_weather_variables_set():
        ev = _env_coords_if_set()
        assert ev is not None
        rows.extend(
            [
                {"field": "env_SCHOOL_WEATHER_LAT", "value": ev[0]},
                {"field": "env_SCHOOL_WEATHER_LON", "value": ev[1]},
            ]
        )
    else:
        rows.append({"field": "env_SCHOOL_WEATHER", "value": "(optional — both unset in environment)"})
    rows.append(
        {
            "field": "accuracy_note",
            "value": (
                "Use 5–7 decimal degrees (building / gate pin). Country centroids are coarse versus the weather grid. "
                "Historical days: Open-Meteo ERA5-Land archive (~11 km cells). "
                "Forecast days: API uses models=best_match for a higher-resolution blend where available."
            ),
        }
    )
    return pd.DataFrame(rows)


def export_school_to_csv(path: Optional[Path] = None) -> Path:
    """One row per day: Date, Enrolled, Present, temp_max, temp_min, precipitation (matches training loader)."""
    out = Path(path) if path else DEFAULT_SCHOOL_EXPORT_CSV
    out.parent.mkdir(parents=True, exist_ok=True)
    df = school_days_dataframe()
    if df.empty:
        pd.DataFrame(
            columns=["Date", "Enrolled", "Present", "temp_max", "temp_min", "precipitation"]
        ).to_csv(out, index=False)
        return out
    slim = df[["Date", "Enrolled", "Present", "temp_max", "temp_min", "precipitation"]].copy()
    slim["Date"] = slim["Date"].dt.strftime("%Y-%m-%d")
    slim.to_csv(out, index=False)
    return out


def export_school_to_excel(path: Optional[Path] = None) -> Path:
    out = Path(path) if path else DEFAULT_SCHOOL_EXPORT_XLSX
    out.parent.mkdir(parents=True, exist_ok=True)
    init_db()
    site_df = weather_location_export_df()
    df = school_days_dataframe()
    daily_cols = [
        "Date",
        "Enrolled",
        "Present",
        "temp_max",
        "temp_min",
        "precipitation",
        "weather_lat",
        "weather_lon",
        "weather_source",
        "weather_fetched_at",
        "notes",
    ]
    if df.empty:
        daily = pd.DataFrame(columns=daily_cols)
    else:
        daily = df[daily_cols].copy()
        daily["Date"] = daily["Date"].dt.strftime("%Y-%m-%d")
    try:
        with pd.ExcelWriter(out, engine="openpyxl") as writer:
            daily.to_excel(writer, sheet_name="Daily", index=False)
            site_df.to_excel(writer, sheet_name="Weather_site", index=False)
    except ImportError as e:
        raise RuntimeError("Excel export requires openpyxl: pip install openpyxl") from e
    return out


def _nyc_daily_aggregate() -> pd.DataFrame:
    if not _NYC_CSV.exists():
        raise FileNotFoundError(f"NYC training CSV not found: {_NYC_CSV}")
    df = pd.read_csv(_NYC_CSV, parse_dates=["Date"])
    daily = (
        df.groupby("Date")[["Enrolled", "Present", "temp_max", "temp_min", "precipitation"]]
        .sum()
        .reset_index()
        .sort_values("Date")
    )
    return daily


def build_merged_training_daily_csv(
    out_path: Optional[Path] = None,
    *,
    school_overrides_nyc: bool = True,
) -> Path:
    """
    Build a single daily CSV suitable for ``ATTENDANCE_TRAINING_CSV``:
    - Starts from aggregated NYC public dataset (city-wide daily totals + weather).
    - Overlays rows from ``school_daily`` for the same calendar date when ``school_overrides_nyc`` is True
      so your school's Enrolled/Present/weather replace that day for retraining toward local conditions.
    """
    out = Path(out_path) if out_path else DEFAULT_MERGED_CSV
    out.parent.mkdir(parents=True, exist_ok=True)
    nyc = _nyc_daily_aggregate()
    school = school_days_dataframe()
    if school.empty:
        nyc = nyc.copy()
        nyc["Date"] = pd.to_datetime(nyc["Date"]).dt.strftime("%Y-%m-%d")
        nyc.to_csv(out, index=False)
        return out

    s = school[["Date", "Enrolled", "Present", "temp_max", "temp_min", "precipitation"]].copy()

    merged = nyc.merge(s, on="Date", how="outer", suffixes=("_nyc", "_sch"))
    picks: Dict[str, Any] = {}
    for base in ["Enrolled", "Present", "temp_max", "temp_min", "precipitation"]:
        cn = f"{base}_nyc"
        cs = f"{base}_sch"
        if school_overrides_nyc:
            picks[base] = merged[cs].combine_first(merged[cn])
        else:
            picks[base] = merged[cn].combine_first(merged[cs])
    out_df = pd.DataFrame({"Date": merged["Date"], **picks})
    out_df = out_df.sort_values("Date")
    out_df["Date"] = pd.to_datetime(out_df["Date"]).dt.strftime("%Y-%m-%d")
    out_df.to_csv(out, index=False)
    return out
