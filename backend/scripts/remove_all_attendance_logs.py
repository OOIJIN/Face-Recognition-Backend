#!/usr/bin/env python3
"""
Delete **all** documents in the Firestore attendance log collection (full scan + batched deletes).

Uses the same collection id as seed/export scripts::

    FIRESTORE_ATTENDANCE_COLLECTION   (default: attendance; e.g. ATTENDANCE_LOG)

Optional: delete only rows written by the seed scripts (``seeded == true``)::

    --seeded-only

Always use ``--dry-run`` first. Without ``--yes``, you must type YES to confirm.

Usage (from project root)::

    cd ~/FYP
    python backend/scripts/remove_all_attendance_logs.py --dry-run
    python backend/scripts/remove_all_attendance_logs.py --yes

Requires FIREBASE_SERVICE_ACCOUNT_PATH or GOOGLE_APPLICATION_CREDENTIALS.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

BATCH_MAX = 450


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
    cred = credentials.Certificate(str(sa_path))
    firebase_admin.initialize_app(cred)


def _attendance_collection_name() -> str:
    return (
        os.getenv("FIRESTORE_ATTENDANCE_COLLECTION")
        or "attendance"
    ).strip()


def _seed_field_name() -> str:
    return (os.getenv("FIRESTORE_SEED_MARKER_FIELD") or "seeded").strip()


def _student_id_field_name() -> str:
    """Used with --student-id for targeted deletes."""
    return (
        os.getenv("FIRESTORE_LOG_STUDENT_ID_FIELD")
        or "StudentID"
    ).strip()


def delete_attendance_logs(
    db: object,
    *,
    collection: str,
    dry_run: bool,
    seeded_only: bool = False,
    student_id: str | None = None,
) -> int:
    """
    Delete documents in ``collection``. If ``student_id`` is set, only docs matching that field.
    If ``seeded_only``, only docs where the seed marker field is true (in addition to student filter if any).
    """
    seed_f = _seed_field_name()
    sid_f = _student_id_field_name()
    col = db.collection(collection)
    deleted = 0
    batch = db.batch()
    n = 0
    for doc in col.stream():
        data = doc.to_dict() or {}
        if seeded_only and data.get(seed_f) is not True:
            continue
        if student_id is not None:
            if str(data.get(sid_f) or "") != student_id:
                continue
        batch.delete(doc.reference)
        n += 1
        deleted += 1
        if n >= BATCH_MAX:
            if not dry_run:
                batch.commit()
            batch = db.batch()
            n = 0
    if n:
        if not dry_run:
            batch.commit()
    return deleted


def main() -> None:
    _load_dotenv()
    _init_firebase()
    from firebase_admin import firestore

    ap = argparse.ArgumentParser(description="Remove all (or filtered) Firestore attendance log documents.")
    ap.add_argument("--dry-run", action="store_true", help="Count matches only; no deletes")
    ap.add_argument("--yes", action="store_true", help="Skip typing YES")
    ap.add_argument(
        "--seeded-only",
        action="store_true",
        help="Only delete documents where seeded == true (safe for removing seed data only)",
    )
    ap.add_argument(
        "--student-id",
        default="",
        metavar="ID",
        help=f"Only delete logs for this student (field {_student_id_field_name()!r})",
    )
    ap.add_argument(
        "--attendance-collection",
        default="",
        metavar="NAME",
        help="Override FIRESTORE_ATTENDANCE_COLLECTION for this run",
    )
    args = ap.parse_args()

    coll = args.attendance_collection.strip() or _attendance_collection_name()
    sid = args.student_id.strip() or None

    if not args.dry_run and not args.yes:
        msg = f"Type YES to DELETE attendance logs in Firestore collection {coll!r}"
        if args.seeded_only:
            msg += " (seeded only)"
        if sid:
            msg += f" (student {sid!r} only)"
        msg += ": "
        if input(msg).strip() != "YES":
            print("Aborted.")
            return

    db = firestore.client()
    print(
        f"Collection: {coll!r}, seeded_only={args.seeded_only}, "
        f"student filter={sid!r}, dry_run={args.dry_run}"
    )
    n = delete_attendance_logs(
        db,
        collection=coll,
        dry_run=args.dry_run,
        seeded_only=args.seeded_only,
        student_id=sid,
    )
    if args.dry_run:
        print(f"[dry-run] Would delete {n} document(s).")
    else:
        print(f"Deleted {n} document(s).")
    print("Done.")


if __name__ == "__main__":
    main()
