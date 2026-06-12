"""
Fetch historical daily weather and join it onto the attendance CSV.

We use the Open-Meteo archive API (free, no API key required):
https://open-meteo.com/en/docs/historical-weather-api

This script supports a *split* mode:
  - Dates BEFORE a cutoff use NYC weather
  - Dates ON/AFTER the cutoff use Malaysia weather (e.g. Kuala Lumpur)

Output:
    data/data analytic dataset/2018-2019_Daily_Attendance_with_weather.csv
"""

from pathlib import Path

import pandas as pd
import requests


PROJECT_ROOT = Path(__file__).resolve().parents[3]
ATT_CSV = PROJECT_ROOT / "data" / "data analytic dataset" / "2018-2019_Daily_Attendance_20240429.csv"
OUT_CSV = PROJECT_ROOT / "data" / "data analytic dataset" / "2018-2019_Daily_Attendance_with_weather.csv"

# =============================================================================
# CONFIG: Change these to match your dataset / locations
# =============================================================================
# If your dataset contains both NYC (old rows) and Malaysia (new rows),
# set the cutoff date here.
# - Rows with Date < SPLIT_DATE will use NYC weather
# - Rows with Date >= SPLIT_DATE will use Malaysia weather
#
# IMPORTANT: This is the main place you asked to comment.
SPLIT_DATE = "2020-01-01"  # <-- CHANGE THIS (YYYY-MM-DD) to your Malaysia starting date

# Location 1: New York City
NYC = {
    "latitude": 40.7128,
    "longitude": -74.0060,
    "timezone": "America/New_York",
}

# Location 2: Malaysia (default: Kuala Lumpur)
MALAYSIA = {
    "latitude": 3.1390,          # <-- CHANGE if your Malaysian city is different
    "longitude": 101.6869,       # <-- CHANGE if your Malaysian city is different
    "timezone": "Asia/Kuala_Lumpur",
}


def fetch_weather(start_date: str, end_date: str, *, latitude: float, longitude: float, timezone: str) -> pd.DataFrame:
    """
    Fetch daily weather between start_date and end_date (YYYY-MM-DD).
    Returns a DataFrame with columns:
        Date, temp_max, temp_min, precipitation
    """
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start_date,
        "end_date": end_date,
        "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum",
        "timezone": timezone,
    }

    resp = requests.get(url, params=params, timeout=30)
    resp.raise_for_status()
    data = resp.json()

    daily = data["daily"]
    df = pd.DataFrame(
        {
            "Date": pd.to_datetime(daily["time"], format="%Y-%m-%d"),
            "temp_max": daily["temperature_2m_max"],
            "temp_min": daily["temperature_2m_min"],
            "precipitation": daily["precipitation_sum"],
        }
    )
    return df


def main() -> None:
    print(f"Loading attendance CSV: {ATT_CSV}")
    df = pd.read_csv(ATT_CSV, parse_dates=["Date"], date_format="%Y%m%d")

    split_dt = pd.to_datetime(SPLIT_DATE, format="%Y-%m-%d")

    start = df["Date"].min().strftime("%Y-%m-%d")
    end = df["Date"].max().strftime("%Y-%m-%d")
    print(f"Date range in attendance data: {start} → {end}")
    print(f"Split date (NYC before / MY from): {split_dt.date()}")

    # Fetch weather for each region only if that date range exists in the dataset
    parts = []

    nyc_mask = df["Date"] < split_dt
    if nyc_mask.any():
        nyc_start = df.loc[nyc_mask, "Date"].min().strftime("%Y-%m-%d")
        nyc_end = df.loc[nyc_mask, "Date"].max().strftime("%Y-%m-%d")
        print(f"Fetching NYC weather: {nyc_start} → {nyc_end}")
        nyc_weather = fetch_weather(nyc_start, nyc_end, **NYC)
        parts.append(nyc_weather)

    my_mask = df["Date"] >= split_dt
    if my_mask.any():
        my_start = df.loc[my_mask, "Date"].min().strftime("%Y-%m-%d")
        my_end = df.loc[my_mask, "Date"].max().strftime("%Y-%m-%d")
        print(f"Fetching Malaysia weather: {my_start} → {my_end}")
        my_weather = fetch_weather(my_start, my_end, **MALAYSIA)
        parts.append(my_weather)

    if not parts:
        raise RuntimeError("No dates found in dataset; cannot fetch weather.")

    weather_df = pd.concat(parts, ignore_index=True).drop_duplicates(subset=["Date"]).sort_values("Date")
    print(f"Weather rows fetched: {len(weather_df)}")

    print("Merging weather into attendance data …")
    merged = df.merge(weather_df, on="Date", how="left")

    print(f"Saving merged CSV with weather to: {OUT_CSV}")
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(OUT_CSV, index=False)
    print("Done.")


if __name__ == "__main__":
    main()

