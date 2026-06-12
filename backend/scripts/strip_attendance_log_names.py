#!/usr/bin/env python3
"""
Remove denormalized student/class name fields from Firestore attendance log documents.

Logs should store only ``StudentID`` and ``ClassID``; resolve display names from
``USER`` / ``CLASS`` (or your configured student/class collections).

Strips configured env fields plus common legacy variants::

    FIRESTORE_LOG_STUDENT_NAME_FIELD  (default: StudentName)
    FIRESTORE_LOG_CLASS_NAME_FIELD    (default: ClassName)

Also removes if present: studentName, className, student_name, class_name.

Usage (from project root)::

    cd ~/FYP
    python backend/scripts/strip_attendance_log_names.py --dry-run
    python backend/scripts/strip_attendance_log_names.py --yes

Requires FIREBASE_SERVICE_ACCOUNT_PATH or GOOGLE_APPLICATION_CREDENTIALS.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Set

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

BATCH_MAX = 450

# Legacy / alternate keys sometimes written by clients
_EXTRA_NAME_FIELDS = (
    "StudentName",
    "ClassName",
    "studentName",
    "className",
    "student_name",
    "class_name",
)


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


def _attendance_collection_name() -> str:
    return (os.getenv("FIRESTORE_ATTENDANCE_COLLECTION") or "attendance").strip()


def _name_fields_to_strip() -> List[str]:
    configured: Set[str] = set()
    for env_key, default in (
        ("FIRESTORE_LOG_STUDENT_NAME_FIELD", "StudentName"),
        ("FIRESTORE_LOG_CLASS_NAME_FIELD", "ClassName"),
    ):
        v = (os.getenv(env_key) or default).strip()
        if v:
            configured.add(v)
    for f in _EXTRA_NAME_FIELDS:
        configured.add(f)
    return sorted(configured)


def _fields_present(data: Dict[str, Any], name_fields: List[str]) -> List[str]:
    return [f for f in name_fields if f in data]


def strip_attendance_log_names(
    db: Any,
    *,
    collection: str,
    name_fields: List[str],
    dry_run: bool,
) -> tuple[int, int]:
    """
    Scan ``collection`` and delete name fields from documents that still have them.

    Returns (documents_updated, fields_removed_count).
    """
    from firebase_admin import firestore

    col = db.collection(collection)
    docs_updated = 0
    fields_removed = 0
    batch = db.batch()
    n = 0

    for doc in col.stream():
        data = doc.to_dict() or {}
        present = _fields_present(data, name_fields)
        if not present:
            continue
        fields_removed += len(present)
        docs_updated += 1
        if dry_run:
            continue
        updates = {f: firestore.DELETE_FIELD for f in present}
        batch.update(doc.reference, updates)
        n += 1
        if n >= BATCH_MAX:
            batch.commit()
            batch = db.batch()
            n = 0

    if n and not dry_run:
        batch.commit()
    return docs_updated, fields_removed


def main() -> None:
    _load_dotenv()
    _init_firebase()
    from firebase_admin import firestore

    ap = argparse.ArgumentParser(
        description="Remove StudentName/ClassName (and variants) from attendance log documents."
    )
    ap.add_argument("--dry-run", action="store_true", help="Count only; no writes")
    ap.add_argument("--yes", action="store_true", help="Skip typing YES")
    ap.add_argument(
        "--attendance-collection",
        default="",
        metavar="NAME",
        help="Override FIRESTORE_ATTENDANCE_COLLECTION for this run",
    )
    args = ap.parse_args()

    coll = args.attendance_collection.strip() or _attendance_collection_name()
    name_fields = _name_fields_to_strip()

    if not args.dry_run and not args.yes:
        msg = (
            f"Type YES to strip name fields from attendance logs in {coll!r} "
            f"(fields: {', '.join(name_fields)}): "
        )
        if input(msg).strip() != "YES":
            print("Aborted.")
            return

    db = firestore.client()
    print(f"Collection: {coll!r}, dry_run={args.dry_run}")
    print(f"Fields to remove when present: {name_fields}")

    docs_updated, fields_removed = strip_attendance_log_names(
        db,
        collection=coll,
        name_fields=name_fields,
        dry_run=args.dry_run,
    )

    if args.dry_run:
        print(
            f"[dry-run] Would update {docs_updated} document(s), "
            f"removing {fields_removed} field(s) total."
        )
    else:
        print(f"Updated {docs_updated} document(s), removed {fields_removed} field(s).")
    print("Done.")


if __name__ == "__main__":
    main()
