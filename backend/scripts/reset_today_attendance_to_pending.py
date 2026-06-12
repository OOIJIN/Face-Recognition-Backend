#!/usr/bin/env python3
"""
Set today's attendance ``Status`` to ``Pending`` for every student.

For each student (``role=student`` when using the shared ``USER`` collection):
  - If a log exists for the target date → update ``Status`` to ``Pending`` and clear clock fields.
  - If no log exists → create a minimal log with ``Status`` = ``Pending``.

Uses the same Firestore collection/field env vars as ``seed_attendance_logs.py``.

Usage (from project root)::

    cd ~/FYP
    python backend/scripts/reset_today_attendance_to_pending.py --dry-run
    python backend/scripts/reset_today_attendance_to_pending.py --yes

    # Explicit date (default: today in SEED_ATTENDANCE_TZ, else Asia/Singapore)
    python backend/scripts/reset_today_attendance_to_pending.py --date 2026-06-10 --yes

Requires FIREBASE_SERVICE_ACCOUNT_PATH or GOOGLE_APPLICATION_CREDENTIALS.
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Tuple

try:
    from zoneinfo import ZoneInfo
except ImportError:
    ZoneInfo = None  # type: ignore[misc, assignment]

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

BATCH_MAX = 450
PENDING_STATUS = "Pending"

SCHEMA = {
    "students_collection": "students",
    "users_collection": "users",
    "attendance_collection": "attendance",
    "student_class_id_field": "class",
    "student_role_field": "role",
    "log_student_id_field": "StudentID",
    "log_class_id_field": "ClassID",
    "log_day_key_field": "DateString",
    "log_status_field": "Status",
    "log_clock_in_field": "ClockInTime",
    "log_clock_out_field": "ClockOutTime",
    "log_clock_in_conf_field": "ClockInConfidence",
    "log_clock_out_conf_field": "ClockOutConfidence",
    "log_updated_at_field": "updatedAt",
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


def _school_tz():
    name = (os.getenv("SEED_ATTENDANCE_TZ") or "Asia/Singapore").strip()
    if ZoneInfo is not None:
        try:
            return ZoneInfo(name)
        except Exception:
            pass
    return timezone(timedelta(hours=8))


def _today_local() -> date:
    return datetime.now(_school_tz()).date()


def _resolve_collections(
    *,
    students_override: str = "",
    attendance_override: str = "",
) -> Tuple[str, str, str]:
    students = (
        students_override.strip()
        or os.getenv("FIRESTORE_STUDENTS_COLLECTION")
        or SCHEMA["students_collection"]
    ).strip()
    attendance = (
        attendance_override.strip()
        or os.getenv("FIRESTORE_ATTENDANCE_COLLECTION")
        or SCHEMA["attendance_collection"]
    ).strip()
    users = (os.getenv("FIRESTORE_USERS_COLLECTION") or SCHEMA["users_collection"]).strip()
    return students, attendance, users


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
        "updated": _f("FIRESTORE_LOG_UPDATED_AT_FIELD", SCHEMA["log_updated_at_field"]),
    }


def _student_role_value() -> str:
    return (os.getenv("FIRESTORE_SEED_STUDENT_ROLE") or "student").strip().lower()


def _student_role_field() -> str:
    return (
        os.getenv("FIRESTORE_STUDENT_ROLE_FIELD") or SCHEMA["student_role_field"]
    ).strip()


def _attendance_document_id(student_id: str, day_key: str) -> str:
    order = (os.getenv("FIRESTORE_ATTENDANCE_DOC_ID_ORDER") or "day_student").strip().lower()
    if order in ("student_day", "student_first"):
        return f"{student_id}_{day_key}"
    return f"{day_key}_{student_id}"


def _iter_students(db, students_col: str, users_col: str) -> Iterator[Tuple[str, Dict[str, Any]]]:
    shared_user_collection = students_col.lower() == users_col.lower()
    role_field = _student_role_field()
    student_role = _student_role_value()
    class_field = (
        os.getenv("FIRESTORE_STUDENT_CLASS_ID_FIELD") or SCHEMA["student_class_id_field"]
    ).strip()

    for snap in db.collection(students_col).stream():
        data = snap.to_dict() or {}
        if shared_user_collection:
            role = str(data.get(role_field) or "").strip().lower()
            if role != student_role:
                continue
        yield snap.id, {
            "class_id": str(data.get(class_field) or ""),
            **data,
        }


def _pending_update_payload(*, lf: dict[str, str], now: datetime) -> Dict[str, Any]:
    from firebase_admin import firestore

    return {
        lf["status"]: PENDING_STATUS,
        lf["updated"]: now,
        lf["clock_in"]: firestore.DELETE_FIELD,
        lf["clock_out"]: firestore.DELETE_FIELD,
        lf["cin_conf"]: firestore.DELETE_FIELD,
        lf["cout_conf"]: firestore.DELETE_FIELD,
    }


def _pending_create_payload(
    *,
    student_id: str,
    class_id: str,
    day_key: str,
    lf: dict[str, str],
    now: datetime,
) -> Dict[str, Any]:
    return {
        lf["sid"]: student_id,
        lf["cid"]: class_id,
        lf["day"]: day_key,
        lf["status"]: PENDING_STATUS,
        lf["updated"]: now,
    }


def reset_today_attendance_to_pending(
    db,
    *,
    target_date: date,
    students_col: str,
    attendance_col: str,
    users_col: str,
    dry_run: bool,
) -> Dict[str, int]:
    lf = _resolve_log_fields()
    day_key = target_date.isoformat()
    now = datetime.now(timezone.utc)

    students = list(_iter_students(db, students_col, users_col))
    if not students:
        return {"students": 0, "updated": 0, "created": 0, "unchanged": 0}

    att_col = db.collection(attendance_col)
    updated = 0
    created = 0
    unchanged = 0
    batch = db.batch()
    pending = 0

    def _flush() -> None:
        nonlocal batch, pending
        if pending and not dry_run:
            batch.commit()
        batch = db.batch()
        pending = 0

    for student_id, meta in students:
        class_id = str(meta.get("class_id") or "")
        doc_id = _attendance_document_id(student_id, day_key)
        doc_ref = att_col.document(doc_id)
        snap = doc_ref.get()

        if snap.exists:
            data = snap.to_dict() or {}
            current = str(data.get(lf["status"]) or "").strip()
            if current == PENDING_STATUS:
                unchanged += 1
                continue
            batch.update(doc_ref, _pending_update_payload(lf=lf, now=now))
            updated += 1
        else:
            batch.set(
                doc_ref,
                _pending_create_payload(
                    student_id=student_id,
                    class_id=class_id,
                    day_key=day_key,
                    lf=lf,
                    now=now,
                ),
            )
            created += 1

        pending += 1
        if pending >= BATCH_MAX:
            _flush()

    if pending:
        _flush()

    return {
        "students": len(students),
        "updated": updated,
        "created": created,
        "unchanged": unchanged,
    }


def main() -> None:
    _load_dotenv()
    _init_firebase()
    from firebase_admin import firestore

    ap = argparse.ArgumentParser(
        description="Set today's attendance Status to Pending for all students."
    )
    ap.add_argument("--dry-run", action="store_true", help="Print counts only; no writes")
    ap.add_argument("--yes", action="store_true", help="Skip interactive confirmation")
    ap.add_argument(
        "--date",
        default="",
        help="Target date YYYY-MM-DD (default: today in school timezone)",
    )
    ap.add_argument(
        "--students-collection",
        default="",
        help="Override FIRESTORE_STUDENTS_COLLECTION",
    )
    ap.add_argument(
        "--attendance-collection",
        default="",
        help="Override FIRESTORE_ATTENDANCE_COLLECTION",
    )
    args = ap.parse_args()

    if args.date.strip():
        target_date = date.fromisoformat(args.date.strip())
    else:
        target_date = _today_local()

    students_col, attendance_col, users_col = _resolve_collections(
        students_override=args.students_collection,
        attendance_override=args.attendance_collection,
    )
    lf = _resolve_log_fields()

    print(
        f"Target date: {target_date.isoformat()} | students={students_col!r} | "
        f"attendance={attendance_col!r} | status field={lf['status']!r} → {PENDING_STATUS!r}"
    )

    if not args.dry_run and not args.yes:
        prompt = (
            f"Type YES to set {PENDING_STATUS} for all students on {target_date.isoformat()}: "
        )
        if input(prompt).strip() != "YES":
            print("Aborted.")
            return

    db = firestore.client()
    stats = reset_today_attendance_to_pending(
        db,
        target_date=target_date,
        students_col=students_col,
        attendance_col=attendance_col,
        users_col=users_col,
        dry_run=args.dry_run,
    )

    prefix = "[dry-run] would apply" if args.dry_run else "Applied"
    print(
        f"{prefix}: students={stats['students']} | updated={stats['updated']} | "
        f"created={stats['created']} | already Pending={stats['unchanged']}"
    )
    if args.dry_run:
        print("Dry run finished — no Firestore writes were made.")
    else:
        print("Done.")


if __name__ == "__main__":
    main()
