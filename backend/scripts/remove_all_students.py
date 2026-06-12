#!/usr/bin/env python3
"""
Remove student-related data:
  - Firestore: student documents (batched deletes)
  - Firestore: attendance logs linked by studentId or seeded marker
  - Firestore: strips student IDs from each class document's studentIds (etc.)
  - Local face DB: deletes each student's embeddings/labels, or full reset

When students live in the shared ``USER`` collection (``FIRESTORE_STUDENTS_COLLECTION=USER``),
only documents with ``role`` = ``student`` are removed. Parent, teacher, and other USER rows
are kept.

Review SCHEMA and run with --dry-run first. Defaults require typing YES when not using --yes.

Usage:
  python backend/scripts/remove_all_students.py --dry-run
  python backend/scripts/remove_all_students.py --yes
  python backend/scripts/remove_all_students.py --students-collection USER --dry-run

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


SCHEMA = {
    "classes_collection": "classes",
    "students_collection": "students",
    "users_collection": "users",
    "attendance_collection": "attendance",
    "class_student_ids_fields": ["studentIds", "students", "memberIds"],
    "log_student_id_field": "studentId",
    "seed_marker_field": "seeded",
    "student_role_field": "role",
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


def _resolve_collections(students_override: str = "") -> tuple[str, str]:
    students = (
        students_override.strip()
        or os.getenv("FIRESTORE_STUDENTS_COLLECTION")
        or SCHEMA["students_collection"]
    ).strip()
    users = (
        os.getenv("FIRESTORE_USERS_COLLECTION") or SCHEMA["users_collection"]
    ).strip()
    return students, users


def _student_role_value() -> str:
    return (os.getenv("FIRESTORE_SEED_STUDENT_ROLE") or "student").strip().lower()


def _student_role_field() -> str:
    return (
        os.getenv("FIRESTORE_STUDENT_ROLE_FIELD") or SCHEMA["student_role_field"]
    ).strip()


def _collect_student_ids(db, students_col: str, users_col: str) -> tuple[set[str], int]:
    """
    Return Firestore document ids to delete.

    When ``students_col`` is the shared USER collection, only docs with role=student
    are included; parent/teacher/admin rows are skipped.
    """
    shared_user_collection = students_col.lower() == users_col.lower()
    role_field = _student_role_field()
    student_role = _student_role_value()

    student_ids: set[str] = set()
    skipped_non_student = 0

    for snap in db.collection(students_col).stream():
        if shared_user_collection:
            data = snap.to_dict() or {}
            role = str(data.get(role_field) or "").strip().lower()
            if role != student_role:
                skipped_non_student += 1
                continue
        student_ids.add(snap.id)

    return student_ids, skipped_non_student


def _batched_delete_refs(db, refs, dry_run: bool) -> int:
    deleted = 0
    batch = db.batch()
    n = 0
    for ref in refs:
        batch.delete(ref)
        n += 1
        deleted += 1
        if n >= 450:
            if not dry_run:
                batch.commit()
            batch = db.batch()
            n = 0
    if n:
        if not dry_run:
            batch.commit()
    return deleted


def _clear_class_student_arrays(db, student_ids: set[str], dry_run: bool) -> int:
    from firebase_admin import firestore

    classes_col = SCHEMA["classes_collection"]
    field_names = SCHEMA["class_student_ids_fields"]
    touched = 0
    for snap in db.collection(classes_col).stream():
        data = snap.to_dict() or {}
        changed = False
        updates: dict = {}
        for fn in field_names:
            arr = data.get(fn)
            if not isinstance(arr, list):
                continue
            new_arr = [x for x in arr if str(x) not in student_ids]
            if len(new_arr) != len(arr):
                updates[fn] = new_arr
                changed = True
        if changed:
            touched += 1
            if not dry_run:
                snap.reference.update(updates)
    return touched


def _delete_attendance_for_students(db, student_ids: set[str], dry_run: bool) -> int:
    """Delete attendance docs whose studentId is in the set (full scan)."""
    att_col = SCHEMA["attendance_collection"]
    sid_f = SCHEMA["log_student_id_field"]
    seed_f = SCHEMA["seed_marker_field"]

    deleted = 0
    batch = db.batch()
    n = 0

    for doc in db.collection(att_col).stream():
        data = doc.to_dict() or {}
        sid = str(data.get(sid_f) or "")
        if sid in student_ids or data.get(seed_f) is True:
            batch.delete(doc.reference)
            n += 1
            deleted += 1
            if n >= 450:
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

    ap = argparse.ArgumentParser(description="Remove all students, attendance logs, and face labels.")
    ap.add_argument("--dry-run", action="store_true", help="Print counts only; no deletes")
    ap.add_argument("--yes", action="store_true", help="Skip interactive confirmation")
    ap.add_argument(
        "--students-collection",
        default="",
        help="Override student collection (default: FIRESTORE_STUDENTS_COLLECTION or students)",
    )
    ap.add_argument("--skip-face-db", action="store_true", help="Do not modify local face embeddings")
    ap.add_argument(
        "--face-reset",
        action="store_true",
        help="Wipe entire local face DB (embeddings.npz + students.json) instead of per-student delete",
    )
    args = ap.parse_args()

    if not args.dry_run and not args.yes:
        s = input('Type YES to delete ALL students and related data: ')
        if s.strip() != "YES":
            print("Aborted.")
            return

    db = firestore.client()
    students_col, users_col = _resolve_collections(args.students_collection)
    student_ids, skipped_non_student = _collect_student_ids(db, students_col, users_col)

    print(f"Students collection: {students_col!r}")
    if students_col.lower() == users_col.lower():
        print(
            f"Shared USER collection: only role={_student_role_value()!r} docs are removed; "
            f"skipped {skipped_non_student} non-student USER doc(s)."
        )
    print(f"Students to remove: {len(student_ids)}")

    if not args.skip_face_db:
        from backend.api.db_faces import FaceDB

        face_dir = PROJECT_ROOT / "data" / "face_db"
        fdb = FaceDB(face_dir)
        if args.face_reset:
            if args.dry_run:
                print("[dry-run] would reset entire FaceDB at", face_dir)
            else:
                fdb.reset()
                print("FaceDB reset (all labels/embeddings cleared).")
        else:
            removed_embs = 0
            for sid in student_ids:
                if args.dry_run:
                    print(f"  [dry-run] face delete_student({sid})")
                else:
                    removed_embs += fdb.delete_student(sid)
            print(f"FaceDB: removed embeddings rows for students (total rows removed: {removed_embs}).")
    else:
        print("Skipping face DB (--skip-face-db).")

    att_deleted = _delete_attendance_for_students(db, student_ids, args.dry_run)
    print(f"Attendance docs deleted (or would delete): {att_deleted}")

    classes_updated = _clear_class_student_arrays(db, student_ids, args.dry_run)
    print(f"Class documents updated to drop student IDs: {classes_updated}")

    refs = [db.collection(students_col).document(sid) for sid in student_ids]
    st_deleted = _batched_delete_refs(db, refs, args.dry_run)
    print(f"Student docs deleted (or would delete): {st_deleted}")

    if args.dry_run:
        print("Dry run finished — no Firestore writes were made (face DB may still be listed above as dry-run).")
    else:
        print("Done.")


if __name__ == "__main__":
    main()
