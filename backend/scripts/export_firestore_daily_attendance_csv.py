#!/usr/bin/env python3
"""
Export Firestore attendance logs to NYC-style daily CSV (same columns as
``2018-2019_Daily_Attendance_with_weather.csv``).

Requires ``FIREBASE_SERVICE_ACCOUNT_PATH`` or ``GOOGLE_APPLICATION_CREDENTIALS``.

For the Firestore layout shown in the app (``ATTENDANCE_LOG``, ``DateString``, ``StudentID``, …)
set these in ``.env`` (project root):

    FIRESTORE_ATTENDANCE_COLLECTION=ATTENDANCE_LOG
    FIRESTORE_LOG_STUDENT_ID_FIELD=StudentID
    FIRESTORE_LOG_CLASS_ID_FIELD=ClassID
    FIRESTORE_LOG_DAY_KEY_FIELD=DateString
    FIRESTORE_LOG_STATUS_FIELD=Status

Usage:

    python backend/scripts/export_firestore_daily_attendance_csv.py \\
        --out data/analytics/firestore_daily_export.csv \\
        --school-dbn 01M015 \\
        --start-date 2026-04-01 \\
        --end-date 2026-04-30

Add ``--by-class`` for one row per (date, class). ``School DBN`` becomes ``<school>|<classId>``.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _load_dotenv() -> None:
    env_path = PROJECT_ROOT / ".env"
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


def _init_firebase() -> None:
    import firebase_admin
    from firebase_admin import credentials

    if getattr(firebase_admin, "_apps", []):
        return
    sa_path = os.getenv("FIREBASE_SERVICE_ACCOUNT_PATH") or os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
    if not sa_path:
        raise SystemExit(
            "Set FIREBASE_SERVICE_ACCOUNT_PATH or GOOGLE_APPLICATION_CREDENTIALS to your service account JSON."
        )
    p = Path(sa_path)
    if not p.exists():
        raise SystemExit(f"Service account file not found: {p}")
    cred = credentials.Certificate(str(p))
    firebase_admin.initialize_app(cred)


def main() -> None:
    _load_dotenv()
    ap = argparse.ArgumentParser(description="Firestore attendance → daily CSV (NYC column layout).")
    ap.add_argument(
        "--out",
        type=Path,
        default=PROJECT_ROOT / "data" / "analytics" / "firestore_daily_export.csv",
        help="Output CSV path",
    )
    ap.add_argument(
        "--school-dbn",
        type=str,
        default=os.getenv("FIRESTORE_EXPORT_SCHOOL_DBN", "SCHOOL-01"),
        help='Value for "School DBN" column (default: FIRESTORE_EXPORT_SCHOOL_DBN or SCHOOL-01)',
    )
    ap.add_argument("--start-date", type=str, default="", help="YYYY-MM-DD inclusive lower bound (optional)")
    ap.add_argument("--end-date", type=str, default="", help="YYYY-MM-DD inclusive upper bound (optional)")
    ap.add_argument(
        "--by-class",
        action="store_true",
        help="One row per calendar day per ClassID; School DBN becomes <school>|<class>",
    )
    ap.add_argument(
        "--progress-every",
        type=int,
        default=2000,
        metavar="N",
        help="Print progress every N documents (0 disables)",
    )
    args = ap.parse_args()

    start = args.start_date.strip() or None
    end = args.end_date.strip() or None
    if start:
        if len(start) < 10:
            raise SystemExit("--start-date must be YYYY-MM-DD")
        start = start[:10]
    if end:
        if len(end) < 10:
            raise SystemExit("--end-date must be YYYY-MM-DD")
        end = end[:10]

    _init_firebase()
    from firebase_admin import firestore

    from backend.api.firestore_daily_aggregate import (
        attendance_field_map_from_env,
        collect_from_firestore,
        daily_aggregate_to_dataframe,
        write_nyc_style_csv,
    )

    fmap = attendance_field_map_from_env()
    print(f"Collection: {fmap.collection!r}")
    print(f"Fields: student={fmap.student_id!r} day={fmap.day_key!r} status={fmap.status!r} class={fmap.class_id!r}")

    db = firestore.client()
    pe = max(0, int(args.progress_every))

    def log(msg: str) -> None:
        print(msg)

    rows = collect_from_firestore(
        db,
        fmap,
        start_day=start,
        end_day=end,
        progress_every=pe,
        log=log if pe else None,
    )
    print(f"Deduped student-day rows: {len(rows)}")
    df = daily_aggregate_to_dataframe(
        rows,
        school_dbn=args.school_dbn,
        group_by_class=bool(args.by_class),
        start_day=start,
        end_day=end,
    )
    out = write_nyc_style_csv(df, args.out)
    print(f"Wrote {len(df)} day row(s) to {out}")


if __name__ == "__main__":
    main()
