#!/usr/bin/env python3
"""
Combine the NYC public training CSV with a Firestore daily export (same columns) for pretraining.

Default NYC path matches the cleaned dataset in-repo. After merging, point training at the output::

    export ATTENDANCE_TRAINING_CSV=/path/to/merged_nyc_plus_firestore_training.csv
    rm -f data/models/attendance_xgboost.pkl
    python backend/scripts/analytics/train_best_attendance_model.py
    # or restart API so it retrains on first forecast if .pkl missing

Duplicate rows (same School DBN + Date): keep Firestore by default, or NYC with --prefer nyc.

Example (from repo root on WSL)::

    python backend/scripts/export_firestore_daily_attendance_csv.py \\
        --out data/analytics/firestore_daily_export.csv \\
        --school-dbn 01M015 \\
        --start-date 2026-04-01 \\
        --end-date 2026-04-30

    python backend/scripts/merge_firestore_export_with_nyc_csv.py \\
        --nyc \"data/data analytic dataset/2018-2019_Daily_Attendance_with_weather_cleaned.csv\" \\
        --firestore data/analytics/firestore_daily_export.csv \\
        --out data/analytics/merged_nyc_plus_firestore_training.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

CANONICAL_COLS = [
    "School DBN",
    "Date",
    "Enrolled",
    "Absent",
    "Present",
    "Released",
    "temp_max",
    "temp_min",
    "precipitation",
]


def _normalize_frame(df: pd.DataFrame, *, label: str) -> pd.DataFrame:
    missing = [c for c in CANONICAL_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"{label}: missing columns {missing}; got {list(df.columns)}")
    out = df[CANONICAL_COLS].copy()
    out["Date"] = pd.to_datetime(out["Date"], errors="coerce").dt.strftime("%Y-%m-%d")
    bad_dates = out["Date"].isna() | (out["Date"] == "")
    if bad_dates.any():
        raise ValueError(f"{label}: {int(bad_dates.sum())} row(s) have invalid Date")
    for c in ("Enrolled", "Absent", "Present", "Released"):
        out[c] = pd.to_numeric(out[c], errors="coerce").fillna(0).astype(int)
    for c in ("temp_max", "temp_min", "precipitation"):
        out[c] = pd.to_numeric(out[c], errors="coerce").fillna(0.0).astype(float)
    out["School DBN"] = out["School DBN"].astype(str).str.strip()
    return out


def merge_training_nyc_plus_firestore_frames(
    nyc: pd.DataFrame,
    firestore: pd.DataFrame,
    *,
    prefer: str = "firestore",
) -> pd.DataFrame:
    prefer = (prefer or "firestore").strip().lower()
    if prefer not in ("firestore", "nyc"):
        raise ValueError("prefer must be 'firestore' or 'nyc'")

    nyc_n = _normalize_frame(nyc, label="nyc")
    fs_n = _normalize_frame(firestore, label="firestore")

    if prefer == "firestore":
        combined = pd.concat([nyc_n, fs_n], ignore_index=True)
        combined = combined.drop_duplicates(subset=["School DBN", "Date"], keep="last")
    else:
        combined = pd.concat([fs_n, nyc_n], ignore_index=True)
        combined = combined.drop_duplicates(subset=["School DBN", "Date"], keep="last")

    combined = combined.sort_values(["Date", "School DBN"], kind="mergesort").reset_index(drop=True)
    return combined


def merge_training_nyc_plus_firestore(
    nyc_path: Path,
    firestore_path: Path,
    *,
    prefer: str = "firestore",
) -> pd.DataFrame:
    return merge_training_nyc_plus_firestore_frames(
        pd.read_csv(nyc_path),
        pd.read_csv(firestore_path),
        prefer=prefer,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Merge NYC attendance CSV + Firestore export for model pretraining.")
    ap.add_argument(
        "--nyc",
        type=Path,
        default=PROJECT_ROOT
        / "data"
        / "data analytic dataset"
        / "2018-2019_Daily_Attendance_with_weather_cleaned.csv",
        help="Path to NYC-style cleaned CSV (default: in-repo cleaned file)",
    )
    ap.add_argument(
        "--firestore",
        type=Path,
        default=PROJECT_ROOT / "data" / "analytics" / "firestore_daily_export.csv",
        help="CSV from export_firestore_daily_attendance_csv.py",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=PROJECT_ROOT / "data" / "analytics" / "merged_nyc_plus_firestore_training.csv",
        help="Merged output CSV path",
    )
    ap.add_argument(
        "--prefer",
        choices=("firestore", "nyc"),
        default="firestore",
        help="When School DBN+Date exists in both files, which row to keep (default: firestore)",
    )
    args = ap.parse_args()

    nyc_p = Path(args.nyc).resolve()
    fs_p = Path(args.firestore).resolve()
    if not nyc_p.is_file():
        raise SystemExit(f"NYC CSV not found: {nyc_p}")
    if not fs_p.is_file():
        raise SystemExit(f"Firestore export not found: {fs_p}")

    nyc_df = pd.read_csv(nyc_p)
    fs_df = pd.read_csv(fs_p)
    merged = merge_training_nyc_plus_firestore_frames(nyc_df, fs_df, prefer=args.prefer)
    out_p = Path(args.out).resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(out_p, index=False)

    print(f"NYC rows:        {len(nyc_df)}")
    print(f"Firestore rows:  {len(fs_df)}")
    print(f"Merged rows:     {len(merged)}  (dedupe key: School DBN + Date, prefer={args.prefer})")
    print(f"Wrote: {out_p}")
    print()
    print("Next: set ATTENDANCE_TRAINING_CSV to the output path, remove data/models/attendance_xgboost.pkl,")
    print("then run: python backend/scripts/analytics/train_best_attendance_model.py")


if __name__ == "__main__":
    main()
