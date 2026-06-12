#!/usr/bin/env python3
"""
Create missing parent USER profiles (linked by ``studentId``) and teacher USER profiles
(one per class without a teacher).

Matches the Flutter / Firestore layout used by ``backend/api/server.py``:
  - Collection ``USER`` (``FIRESTORE_USERS_COLLECTION``)
  - Collection ``CLASS`` (``FIRESTORE_CLASSES_COLLECTION``)
  - Students: ``role`` = student, ``class`` = class document id
  - Parents: ``role`` = parent, ``studentId`` = student document id, ``studentName``, ``relationship``
  - Teachers: ``role`` = teacher, ``class`` = class document id

Usage (from project root, loads ``.env`` automatically):
  python backend/scripts/seed_missing_parents_and_teachers.py --dry-run
  python backend/scripts/seed_missing_parents_and_teachers.py
  python backend/scripts/seed_missing_parents_and_teachers.py --only-parents
  python backend/scripts/seed_missing_parents_and_teachers.py --only-teachers

Requires ``FIREBASE_SERVICE_ACCOUNT_PATH`` or ``GOOGLE_APPLICATION_CREDENTIALS``.
"""

from __future__ import annotations

import argparse
import os
import random
import string
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Set

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

SEED_MARKER = "seeded_missing_link"
RELATIONSHIPS = ("Father", "Mother", "Guardian")
GENDERS = ("Male", "Female")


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
    firebase_admin.initialize_app(credentials.Certificate(str(p)))


def _users_collection() -> str:
    return (os.getenv("FIRESTORE_USERS_COLLECTION") or "USER").strip()


def _classes_collection() -> str:
    return (os.getenv("FIRESTORE_CLASSES_COLLECTION") or "CLASS").strip()


def _student_class_field() -> str:
    return (os.getenv("FIRESTORE_STUDENT_CLASS_ID_FIELD") or "class").strip()


def _norm_role(raw: Any) -> str:
    return str(raw or "").strip().lower()


def _pick_name(data: Dict[str, Any]) -> str:
    for key in ("name", "Name", "studentName", "displayName"):
        v = str((data or {}).get(key) or "").strip()
        if v:
            return v
    return ""


def _random_email(prefix: str) -> str:
    safe = "".join(c for c in prefix.lower() if c.isalnum())[:20] or "user"
    return f"{safe}.parent{random.randint(1000, 9999)}@test.attendtrack.local"


def _random_teacher_email(prefix: str) -> str:
    safe = "".join(c for c in prefix.lower() if c.isalnum())[:20] or "teacher"
    return f"{safe}.teacher{random.randint(1000, 9999)}@test.attendtrack.local"


def _random_phone() -> str:
    return "01" + "".join(random.choice(string.digits) for _ in range(9))


def _random_ic() -> str:
    return "".join(random.choice(string.digits) for _ in range(12))


def _student_link_fields() -> tuple[str, ...]:
    return ("studentId", "StudentID", "student_id", "StudentId", "childId", "ChildID")


def _class_link_fields() -> tuple[str, ...]:
    return ("class", "classId", "ClassID", "className", "ClassName")


def _class_display_name(data: Dict[str, Any], class_id: str) -> str:
    return str(data.get("name") or data.get("Name") or data.get("className") or class_id).strip() or class_id


def _teacher_on_class_doc(data: Dict[str, Any]) -> bool:
    raw = data.get("teacherEmails") or data.get("teacher_emails")
    if isinstance(raw, list) and any(str(x).strip() for x in raw):
        return True
    one = data.get("teacherEmail") or data.get("teacher_email")
    return bool(str(one or "").strip())


def _existing_parent_student_ids(db) -> Set[str]:
    """Student document ids that already have at least one parent USER row."""
    linked: Set[str] = set()
    for snap in db.collection(_users_collection()).stream():
        data = snap.to_dict() or {}
        if _norm_role(data.get("role") or data.get("Role")) not in ("parent", "guardian"):
            continue
        for field in _student_link_fields():
            sid = str(data.get(field) or "").strip()
            if sid:
                linked.add(sid)
    return linked


def _classes_with_teacher(db) -> Set[str]:
    """Class document ids that already have a teacher (on CLASS doc or USER with role=teacher)."""
    has: Set[str] = set()
    for snap in db.collection(_classes_collection()).stream():
        if _teacher_on_class_doc(snap.to_dict() or {}):
            has.add(snap.id)

    for snap in db.collection(_users_collection()).stream():
        data = snap.to_dict() or {}
        if _norm_role(data.get("role") or data.get("Role")) != "teacher":
            continue
        for field in _class_link_fields():
            cid = str(data.get(field) or "").strip()
            if cid:
                has.add(cid)
    return has


def _iter_students(db) -> List[tuple[str, Dict[str, Any]]]:
    out: List[tuple[str, Dict[str, Any]]] = []
    for snap in db.collection(_users_collection()).stream():
        data = snap.to_dict() or {}
        role = _norm_role(data.get("role") or data.get("Role"))
        if role != "student":
            continue
        out.append((snap.id, data))
    return out


def _build_parent_payload(*, student_id: str, student_name: str) -> Dict[str, Any]:
    rel = random.choice(RELATIONSHIPS)
    parent_name = f"{rel} of {student_name}" if student_name else f"Parent {student_id[:8]}"
    now = datetime.now(timezone.utc)
    return {
        "role": "parent",
        "studentId": student_id,
        "studentName": student_name or student_id,
        "name": parent_name,
        "email": _random_email(student_name or student_id),
        "relationship": rel,
        "gender": random.choice(GENDERS),
        "phone": _random_phone(),
        "birthday": "1985-06-15",
        "icNo": _random_ic(),
        "createdAt": now,
        SEED_MARKER: True,
    }


def _build_teacher_payload(*, class_id: str, class_name: str) -> Dict[str, Any]:
    now = datetime.now(timezone.utc)
    label = class_name.replace(" ", "_")[:24] or class_id[:24]
    return {
        "role": "teacher",
        "class": class_id,
        "name": f"Teacher {class_name}",
        "email": _random_teacher_email(label),
        "gender": random.choice(GENDERS),
        "phone": _random_phone(),
        "age": "30",
        "birthday": "1994-01-01",
        "icNo": _random_ic(),
        "address": "Seeded by seed_missing_parents_and_teachers.py",
        "createdAt": now,
        SEED_MARKER: True,
    }


def seed_parents(db, *, dry_run: bool) -> tuple[int, int]:
    linked = _existing_parent_student_ids(db)
    students = _iter_students(db)
    created = 0
    skipped = 0

    for sid, data in students:
        if sid in linked:
            skipped += 1
            continue
        sname = _pick_name(data)
        payload = _build_parent_payload(student_id=sid, student_name=sname)
        if dry_run:
            print(f"  [dry-run] parent for student {sname!r} ({sid}) -> {payload['email']}")
        else:
            ref = db.collection(_users_collection()).document()
            ref.set(payload)
            print(f"  + parent USER/{ref.id} for {sname!r} ({sid}) email={payload['email']}")
        created += 1
        linked.add(sid)

    return created, skipped


def seed_teachers(db, *, dry_run: bool) -> tuple[int, int]:
    classes_col = _classes_collection()
    has_teacher = _classes_with_teacher(db)
    created = 0
    skipped = 0

    for snap in db.collection(classes_col).stream():
        cid = snap.id
        data = snap.to_dict() or {}
        cname = _class_display_name(data, cid)
        if cid in has_teacher:
            skipped += 1
            continue
        payload = _build_teacher_payload(class_id=cid, class_name=cname)
        if dry_run:
            print(f"  [dry-run] teacher for class {cname!r} ({cid}) -> {payload['email']}")
        else:
            ref = db.collection(_users_collection()).document()
            ref.set(payload)
            print(f"  + teacher USER/{ref.id} for class {cname!r} ({cid}) email={payload['email']}")
        created += 1
        has_teacher.add(cid)

    return created, skipped


def main() -> None:
    _load_dotenv()
    _init_firebase()
    from firebase_admin import firestore

    ap = argparse.ArgumentParser(
        description="Create parent USER docs for students without parents, and teacher USER docs for classes without teachers."
    )
    ap.add_argument("--dry-run", action="store_true", help="Print actions only; no writes")
    ap.add_argument("--only-parents", action="store_true", help="Skip teacher creation")
    ap.add_argument("--only-teachers", action="store_true", help="Skip parent creation")
    args = ap.parse_args()

    if args.only_parents and args.only_teachers:
        raise SystemExit("Use at most one of --only-parents / --only-teachers")

    db = firestore.client()
    print(f"Firestore: USER={_users_collection()!r}, CLASS={_classes_collection()!r}")

    if not args.only_teachers:
        print("\n=== Parents for students without a linked parent ===")
        p_created, p_skip = seed_parents(db, dry_run=args.dry_run)
        print(f"Parents: created={p_created}, already_had_parent={p_skip}")

    if not args.only_parents:
        print("\n=== Teachers for classes without a teacher ===")
        t_created, t_skip = seed_teachers(db, dry_run=args.dry_run)
        print(f"Teachers: created={t_created}, already_had_teacher={t_skip}")

    print("\nDone.")
    if args.dry_run:
        print("Re-run without --dry-run to write to Firestore.")


if __name__ == "__main__":
    main()
