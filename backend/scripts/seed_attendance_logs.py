#!/usr/bin/env python3
"""
Create synthetic attendance log documents for every student for the last NUM_DAYS calendar days
(or last NUM_DAYS weekdays if --weekdays-only).

Firestore layout is configured in SCHEMA — align with your Flutter app.

Collection IDs are **case-sensitive**. Same env vars as ``backend/api/server.py``::

    FIRESTORE_STUDENTS_COLLECTION   (default: students; e.g. USER)
    FIRESTORE_ATTENDANCE_COLLECTION (default: attendance; e.g. ATTENDANCE_LOG)

Optional field names (PascalCase app defaults); override via env ``FIRESTORE_LOG_*``::

    StudentID, ClassID, DateString, Status,
    ClockInTime, ClockOutTime, temp_max, temp_min, precipitation, updatedAt, weather_source

Display names are **not** stored on logs — resolve ``StudentID`` / ``ClassID`` from ``USER`` and ``CLASS``.

Status distribution: **80%** Present, **10%** Late, **10%** Absent (exact strings).

Usage:
  python backend/scripts/seed_attendance_logs.py
  python backend/scripts/seed_attendance_logs.py --days 30 --students-collection USER --attendance-collection ATTENDANCE_LOG
  python backend/scripts/seed_attendance_logs.py --days 20 --weekdays-only --start-date 2026-05-01

Requires FIREBASE_SERVICE_ACCOUNT_PATH or GOOGLE_APPLICATION_CREDENTIALS.
Also run from project root (``~/FYP``) so ``.env`` is loaded, or export those vars in the shell.

Run from repo root recommended:
  cd ~/FYP && python backend/scripts/seed_attendance_logs.py
"""

from __future__ import annotations

import argparse
import os
import random
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, Optional

try:
    from zoneinfo import ZoneInfo
except ImportError:
    ZoneInfo = None  # type: ignore[misc, assignment]

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


SCHEMA = {
    "students_collection": "students",
    "classes_collection": "classes",
    "attendance_collection": "attendance",
    "student_class_id_field": "class",
    "seed_marker_field": "seeded",
    # Attendance log (match Flutter / Firestore console)
    "log_student_id_field": "StudentID",
    "log_class_id_field": "ClassID",
    "log_day_key_field": "DateString",
    "log_status_field": "Status",
    "log_clock_in_field": "ClockInTime",
    "log_clock_out_field": "ClockOutTime",
    "log_clock_in_conf_field": "ClockInConfidence",
    "log_clock_out_conf_field": "ClockOutConfidence",
    "log_temp_max_field": "temp_max",
    "log_temp_min_field": "temp_min",
    "log_precipitation_field": "precipitation",
    "log_updated_at_field": "updatedAt",
    "log_weather_source_field": "weather_source",
    # Optional legacy field (omit from payload by default)
    "log_date_ts_field": "",
}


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


def _init_firebase():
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


def _resolve_collections() -> tuple[str, str, str]:
    students = (
        os.getenv("FIRESTORE_STUDENTS_COLLECTION")
        or SCHEMA["students_collection"]
    ).strip()
    attendance = (
        os.getenv("FIRESTORE_ATTENDANCE_COLLECTION")
        or SCHEMA["attendance_collection"]
    ).strip()
    classes = (
        os.getenv("FIRESTORE_CLASSES_COLLECTION")
        or SCHEMA["classes_collection"]
    ).strip()
    return students, attendance, classes


def _resolve_log_fields() -> dict[str, str]:
    def _f(env: str, default: str) -> str:
        v = (os.getenv(env) or "").strip()
        return v if v else default

    return {
        "sid": _f("FIRESTORE_LOG_STUDENT_ID_FIELD", SCHEMA["log_student_id_field"]),
        "cid": _f("FIRESTORE_LOG_CLASS_ID_FIELD", SCHEMA["log_class_id_field"]),
        "day": _f("FIRESTORE_LOG_DAY_KEY_FIELD", SCHEMA["log_day_key_field"]),
        "status": _f("FIRESTORE_LOG_STATUS_FIELD", SCHEMA["log_status_field"]),
        "clock_in": _f("FIRESTORE_LOG_CLOCK_IN_FIELD", SCHEMA["log_clock_in_field"]),
        "clock_out": _f("FIRESTORE_LOG_CLOCK_OUT_FIELD", SCHEMA["log_clock_out_field"]),
        "cin_conf": _f("FIRESTORE_LOG_CLOCK_IN_CONF_FIELD", SCHEMA["log_clock_in_conf_field"]),
        "cout_conf": _f("FIRESTORE_LOG_CLOCK_OUT_CONF_FIELD", SCHEMA["log_clock_out_conf_field"]),
        "tmax": _f("FIRESTORE_LOG_TEMP_MAX_FIELD", SCHEMA["log_temp_max_field"]),
        "tmin": _f("FIRESTORE_LOG_TEMP_MIN_FIELD", SCHEMA["log_temp_min_field"]),
        "precip": _f("FIRESTORE_LOG_PRECIPITATION_FIELD", SCHEMA["log_precipitation_field"]),
        "updated": _f("FIRESTORE_LOG_UPDATED_AT_FIELD", SCHEMA["log_updated_at_field"]),
        "wsrc": _f("FIRESTORE_LOG_WEATHER_SOURCE_FIELD", SCHEMA["log_weather_source_field"]),
        "legacy_ts": _f("FIRESTORE_LOG_DATE_TS_FIELD", SCHEMA["log_date_ts_field"]),
    }


def _attendance_document_id(student_id: str, day_key: str) -> str:
    order = (os.getenv("FIRESTORE_ATTENDANCE_DOC_ID_ORDER") or "day_student").strip().lower()
    if order in ("student_day", "student_first"):
        return f"{student_id}_{day_key}"
    return f"{day_key}_{student_id}"


def _iter_days(*, end: date, n: int, weekdays_only: bool) -> Iterator[date]:
    """Yield up to n calendar days going backwards from end (inclusive)."""
    d = end
    count = 0
    while count < n:
        if weekdays_only and d.weekday() >= 5:
            d -= timedelta(days=1)
            continue
        yield d
        count += 1
        d -= timedelta(days=1)


def _pick_status(rng: random.Random) -> str:
    """Exactly Present / Late / Absent for the app (80% / 10% / 10%)."""
    r = rng.random()
    if r < 0.50:
        return "Present"
    if r < 0.60:
        return "Late"
    return "Absent"


def _school_tz():
    name = (os.getenv("SEED_ATTENDANCE_TZ") or "Asia/Singapore").strip()
    if ZoneInfo is not None:
        try:
            return ZoneInfo(name)
        except Exception:
            pass
    return timezone(timedelta(hours=8))


def _random_weather(rng: random.Random) -> tuple[float, float, float]:
    tmax = round(rng.uniform(24.0, 36.0), 1)
    tmin = round(rng.uniform(18.0, min(31.0, tmax - 2.0)), 1)
    prec = round(rng.uniform(0.0, 22.0), 1)
    return tmax, tmin, prec


def _clock_in_local(d: date, rng: random.Random) -> datetime:
    tz = _school_tz()
    h = rng.randint(7, 8)
    m = rng.randint(0, 59) if h == 7 else rng.randint(0, 45)
    return datetime(d.year, d.month, d.day, h, m, rng.randint(0, 59), tzinfo=tz)


def _build_log_payload(
    *,
    student_id: str,
    class_id: str,
    day_key: str,
    day: date,
    status: str,
    rng: random.Random,
    lf: dict[str, str],
    seed_field: str,
) -> dict[str, Any]:
    tmax, tmin, prec = _random_weather(rng)
    weather_sources = ("open-meteo-forecast", "open-meteo-archive", "seed-synthetic")
    wsrc = rng.choice(weather_sources)
    now = datetime.now(timezone.utc)

    cin: Optional[datetime] = None
    cin_conf: Optional[float] = None
    cout: Optional[datetime] = None
    cout_conf: Optional[float] = None

    if status in ("Present", "Late"):
        cin = _clock_in_local(day, rng)
        cin_conf = round(rng.uniform(0.45, 0.99), 6)
        if rng.random() < 0.25:
            leave = cin + timedelta(hours=rng.randint(6, 9), minutes=rng.randint(0, 59))
            cout = leave
            cout_conf = round(rng.uniform(0.45, 0.95), 6)

    payload: dict[str, Any] = {
        lf["sid"]: student_id,
        lf["cid"]: class_id,
        lf["day"]: day_key,
        lf["status"]: status,
        lf["tmax"]: tmax,
        lf["tmin"]: tmin,
        lf["precip"]: prec,
        lf["wsrc"]: wsrc,
        lf["updated"]: now,
        lf["clock_in"]: cin,
        lf["clock_out"]: cout,
        lf["cin_conf"]: cin_conf,
        lf["cout_conf"]: cout_conf,
        seed_field: True,
    }
    if lf.get("legacy_ts"):
        payload[lf["legacy_ts"]] = datetime(day.year, day.month, day.day, 12, 0, 0, tzinfo=timezone.utc)
    return payload


def main() -> None:
    _load_dotenv()
    _init_firebase()
    from firebase_admin import firestore

    ap = argparse.ArgumentParser(description="Seed attendance logs for students over N days.")
    ap.add_argument(
        "--days",
        type=int,
        default=60,
        metavar="NUM_DAYS",
        help="Number of days to generate (default: 60)",
    )
    ap.add_argument(
        "--weekdays-only",
        action="store_true",
        help="Count only Mon–Fri when stepping back (still spans ~calendar range)",
    )
    ap.add_argument(
        "--start-date",
        type=str,
        default="",
        help="Anchor end date YYYY-MM-DD (default: today UTC)",
    )
    ap.add_argument("--seed", type=int, default=None, help="RNG seed for reproducible data")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument(
        "--students-collection",
        default="",
        metavar="NAME",
        help="Override FIRESTORE_STUDENTS_COLLECTION",
    )
    ap.add_argument(
        "--attendance-collection",
        default="",
        metavar="NAME",
        help="Override FIRESTORE_ATTENDANCE_COLLECTION",
    )
    args = ap.parse_args()

    if args.days < 1:
        raise SystemExit("--days must be >= 1")

    rng = random.Random(args.seed)

    db = firestore.client()
    st_col, att_col, _classes_col = _resolve_collections()
    if args.students_collection.strip():
        st_col = args.students_collection.strip()
    if args.attendance_collection.strip():
        att_col = args.attendance_collection.strip()

    lf = _resolve_log_fields()
    class_field = (os.getenv("FIRESTORE_STUDENT_CLASS_ID_FIELD") or SCHEMA["student_class_id_field"]).strip()
    seed_field = SCHEMA["seed_marker_field"]

    print(
        f"Firestore: students={st_col!r}, attendance={att_col!r}; "
        f"log day/status={lf['day']!r}/{lf['status']!r} (IDs only, no denormalized names)"
    )

    if args.start_date.strip():
        end = date.fromisoformat(args.start_date.strip())
    else:
        end = datetime.now(timezone.utc).date()

    students = list(db.collection(st_col).stream())
    if not students:
        print(f"No students in '{st_col}'.")
        print(
            "If your collection is named USER (or different casing), set in .env:\n"
            "  FIRESTORE_STUDENTS_COLLECTION=USER\n"
            "or:  python backend/scripts/seed_attendance_logs.py --students-collection USER\n"
            "Run from repo root (~/FYP) so .env loads, or export variables in this shell."
        )
        return

    day_list = list(_iter_days(end=end, n=args.days, weekdays_only=args.weekdays_only))
    print(f"Generating {len(day_list)} day(s) × {len(students)} student(s) = {len(day_list) * len(students)} log docs.")

    batch = db.batch()
    pending = 0
    total_written = 0

    for snap in students:
        sdata = snap.to_dict() or {}
        student_id = snap.id
        class_id = str(sdata.get(class_field) or "")

        for d in day_list:
            day_key = d.isoformat()
            doc_id = _attendance_document_id(student_id, day_key)
            doc_ref = db.collection(att_col).document(doc_id)
            st = _pick_status(rng)
            payload = _build_log_payload(
                student_id=student_id,
                class_id=class_id,
                day_key=day_key,
                day=d,
                status=st,
                rng=rng,
                lf=lf,
                seed_field=seed_field,
            )
            batch.set(doc_ref, payload)
            pending += 1
            if pending >= 450:
                if not args.dry_run:
                    batch.commit()
                    total_written += pending
                else:
                    total_written += pending
                batch = db.batch()
                pending = 0

    if pending:
        if not args.dry_run:
            batch.commit()
        total_written += pending

    if args.dry_run:
        print(f"[dry-run] would write {total_written} attendance documents.")
    else:
        print(f"Wrote {total_written} attendance documents to '{att_col}'.")
    print("Done.")


if __name__ == "__main__":
    main()
