from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
RAW_CSV = PROJECT_ROOT / "data" / "data analytic dataset" / "2018-2019_Daily_Attendance_with_weather.csv"
OUT_CSV = PROJECT_ROOT / "data" / "data analytic dataset" / "2018-2019_Daily_Attendance_with_weather_cleaned.csv"


def _fill_numeric_null_with_mean(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for c in cols:
        if c not in out.columns:
            continue
        out[c] = pd.to_numeric(out[c], errors="coerce")
        mean_val = out[c].mean(skipna=True)
        if pd.isna(mean_val):
            mean_val = 0.0
        out[c] = out[c].fillna(float(mean_val))
    return out


def _remove_iqr_outliers(df: pd.DataFrame, cols: list[str], iqr_k: float = 1.5) -> pd.DataFrame:
    out = df.copy()
    keep_mask = pd.Series(True, index=out.index)
    for c in cols:
        if c not in out.columns:
            continue
        s = pd.to_numeric(out[c], errors="coerce")
        q1 = s.quantile(0.25)
        q3 = s.quantile(0.75)
        iqr = q3 - q1
        if pd.isna(iqr) or float(iqr) == 0.0:
            continue
        lo = q1 - iqr_k * iqr
        hi = q3 + iqr_k * iqr
        keep_mask &= s.between(lo, hi, inclusive="both")
    return out.loc[keep_mask].copy()


def main() -> None:
    print(f"Loading raw CSV: {RAW_CSV}")
    df = pd.read_csv(RAW_CSV, parse_dates=["Date"])
    before_rows = len(df)

    numeric_cols = ["Enrolled", "Present", "temp_max", "temp_min", "precipitation"]
    df = _fill_numeric_null_with_mean(df, numeric_cols)
    df = _remove_iqr_outliers(df, numeric_cols, iqr_k=1.5)

    after_rows = len(df)
    removed = before_rows - after_rows

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)

    print(f"Saved cleaned CSV: {OUT_CSV}")
    print(f"Rows before: {before_rows:,}")
    print(f"Rows after:  {after_rows:,}")
    print(f"Outliers removed: {removed:,}")


if __name__ == "__main__":
    main()
