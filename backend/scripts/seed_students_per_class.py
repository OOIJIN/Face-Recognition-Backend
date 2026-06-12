#!/usr/bin/env python3
"""
Add seeded students so each class ends up with a random total between MIN_STUDENTS and MAX_STUDENTS
(inclusive). Existing students are counted; additional docs are created until the target is reached.

Firestore layout is configured in SCHEMA below — align names with your Flutter app.
Collection names can be overridden with the same env vars as ``backend/api/server.py``::

    FIRESTORE_CLASSES_COLLECTION   (default: classes; use CLASS if your console shows that name)
    FIRESTORE_STUDENTS_COLLECTION  (default: students; use USER if your app stores students there)

Seeded **USER** documents are written **one document at a time** (one Firestore write per
student). Each new user has **role** ``student`` and **createdAt** set to the current time
(UTC). **name**, **email**, **gender**, **phone**, and **class** are randomized (see SCHEMA).

Usage (from project root):
  python backend/scripts/seed_students_per_class.py
  python backend/scripts/seed_students_per_class.py --min 28 --max 31
  python backend/scripts/seed_students_per_class.py --classes-collection CLASS --students-collection USER
  python backend/scripts/seed_students_per_class.py --fill-to-max --max 35   # add until class reaches --max

Each run picks a **random** integer target in ``[--min, --max]`` and only **adds** students
until ``current == target``. It never removes. If ``current`` is already **greater than** that
random target (e.g. 30 students vs target 29), **no one is added** — run again or use
``--fill-to-max`` / widen ``--max``.

Requires FIREBASE_SERVICE_ACCOUNT_PATH or GOOGLE_APPLICATION_CREDENTIALS (same as backend .env).
"""

from __future__ import annotations

import argparse
import os
import random
import string
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# -----------------------------------------------------------------------------
# Firestore schema — edit to match your app (keep in sync across seed scripts)
# -----------------------------------------------------------------------------
SCHEMA = {
    "classes_collection": "classes",
    "students_collection": "students",
    # Class document: holds an array of student Firestore document IDs
    "class_student_ids_field": "studentIds",
    # Alternative field names some apps use (first match wins when reading)
    "class_student_ids_fields_fallback": ["studentIds", "students", "memberIds"],
    # USER / student profile (match Flutter app: name, class, email, …)
    "student_name_field": "name",
    "student_class_id_field": "class",
    "student_email_field": "email",
    "student_gender_field": "gender",
    "student_phone_field": "phone",
    "student_role_field": "role",
    "student_created_at_field": "createdAt",
    # Stored on seeded docs for cleanup scripts
    "seed_marker_field": "seeded",
}


FIRST_NAMES = (
    "Aiden", "Noah", "Liam", "Oliver", "Elijah", "Mateo", "Lucas", "Levi",
    "Emma", "Olivia", "Ava", "Sophia", "Isabella", "Mia", "Charlotte", "Amelia",
    "Wei", "Jun", "Min", "Yuki", "Haruto", "Siti", "Wei Ling", "Raj",
)

LAST_NAMES = (
    "Tan", "Lee", "Ng", "Lim", "Goh", "Chan", "Chua", "Ho",
    "Smith", "Jones", "Brown", "Davis", "Wilson", "Martin",
)

GENDERS = ("Male", "Female", "Other")


def _seed_student_role() -> str:
    """Seeded users default to ``student`` (set FIRESTORE_SEED_STUDENT_ROLE to override)."""
    return (os.getenv("FIRESTORE_SEED_STUDENT_ROLE") or "student").strip()


def _random_email(local: str) -> str:
    safe = "".join(c for c in local.lower() if c.isalnum())[:24] or "user"
    dom = random.choice(("example.com", "test.edu.sg", "mail.test"))
    return f"{safe}{random.randint(1000, 9999)}@{dom}"


def _random_phone() -> str:
    return "01" + "".join(random.choice(string.digits) for _ in range(9))


def _student_profile_keys() -> dict[str, str]:
    """Firestore field names for USER/student docs (override via FIRESTORE_STUDENT_* env)."""
    return {
        "class": (os.getenv("FIRESTORE_STUDENT_CLASS_ID_FIELD") or SCHEMA["student_class_id_field"]).strip(),
        "name": (os.getenv("FIRESTORE_STUDENT_NAME_FIELD") or SCHEMA["student_name_field"]).strip(),
        "email": (os.getenv("FIRESTORE_STUDENT_EMAIL_FIELD") or SCHEMA["student_email_field"]).strip(),
        "gender": (os.getenv("FIRESTORE_STUDENT_GENDER_FIELD") or SCHEMA["student_gender_field"]).strip(),
        "phone": (os.getenv("FIRESTORE_STUDENT_PHONE_FIELD") or SCHEMA["student_phone_field"]).strip(),
        "role": (os.getenv("FIRESTORE_STUDENT_ROLE_FIELD") or SCHEMA["student_role_field"]).strip(),
        "createdAt": (os.getenv("FIRESTORE_STUDENT_CREATED_AT_FIELD") or SCHEMA["student_created_at_field"]).strip(),
    }


def _build_random_student_payload(
    *,
    class_id: str,
    seed_field: str,
    keys: dict[str, str],
) -> dict:
    first = random.choice(FIRST_NAMES)
    last = random.choice(LAST_NAMES)
    full_name = f"{first} {last}"
    local = f"{first}{last}".replace(" ", "_")
    created_at = datetime.now(timezone.utc)
    return {
        keys["class"]: class_id,
        keys["name"]: full_name,
        keys["email"]: _random_email(local),
        keys["gender"]: random.choice(GENDERS),
        keys["phone"]: _random_phone(),
        keys["role"]: _seed_student_role(),
        keys["createdAt"]: created_at,
        seed_field: True,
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


def _resolve_collections() -> tuple[str, str]:
    """Match server.py naming; Firestore collection IDs are case-sensitive."""
    cls = (
        os.getenv("FIRESTORE_CLASSES_COLLECTION")
        or SCHEMA["classes_collection"]
    ).strip()
    stu = (
        os.getenv("FIRESTORE_STUDENTS_COLLECTION")
        or SCHEMA["students_collection"]
    ).strip()
    return cls, stu


def _student_ids_on_class(class_data: dict) -> list[str]:
    for key in SCHEMA["class_student_ids_fields_fallback"]:
        raw = class_data.get(key)
        if isinstance(raw, list):
            return [str(x) for x in raw]
    return []


def _count_students_for_class(db, class_id: str, student_ids_on_class: list[str], *, students_collection: str, class_field: str) -> int:
    """Prefer explicit ID list; otherwise count by query."""
    if student_ids_on_class:
        return len(student_ids_on_class)
    col = students_collection
    try:
        q = db.collection(col).where(class_field, "==", class_id)
        return sum(1 for _ in q.stream())
    except Exception:
        return 0


def main() -> None:
    _load_dotenv()
    _init_firebase()
    from firebase_admin import firestore

    ap = argparse.ArgumentParser(description="Seed students per class up to a random class size in [min,max].")
    ap.add_argument("--min", dest="min_n", type=int, default=28, help="Minimum students per class (default 28)")
    ap.add_argument("--max", dest="max_n", type=int, default=31, help="Maximum students per class (default 31)")
    ap.add_argument("--dry-run", action="store_true", help="Print actions only; no writes")
    ap.add_argument(
        "--classes-collection",
        default="",
        metavar="NAME",
        help="Firestore classes collection id (overrides FIRESTORE_CLASSES_COLLECTION / default)",
    )
    ap.add_argument(
        "--students-collection",
        default="",
        metavar="NAME",
        help="Firestore students collection id (overrides FIRESTORE_STUDENTS_COLLECTION / default)",
    )
    ap.add_argument(
        "--fill-to-max",
        action="store_true",
        help="Ignore random target; add students until the class reaches --max (no removals)",
    )
    args = ap.parse_args()
    if args.min_n > args.max_n:
        raise SystemExit("--min cannot exceed --max")

    db = firestore.client()
    classes_col, students_col = _resolve_collections()
    if args.classes_collection.strip():
        classes_col = args.classes_collection.strip()
    if args.students_collection.strip():
        students_col = args.students_collection.strip()

    print(f"Firestore: classes collection={classes_col!r}, students collection={students_col!r}")
    sk = _student_profile_keys()
    class_field = sk["class"]  # query + infer class membership
    seed_field = SCHEMA["seed_marker_field"]
    ids_field = SCHEMA["class_student_ids_field"]

    classes = list(db.collection(classes_col).stream())
    if not classes:
        print(f"No documents in collection '{classes_col}'.")
        print(
            "If your Firebase console uses a different name (e.g. CLASS), set in .env:\n"
            "  FIRESTORE_CLASSES_COLLECTION=CLASS\n"
            "or run:  python seed_students_per_class.py --classes-collection CLASS\n"
            "Also ensure at least one class document exists before seeding students."
        )
        return

    random.seed()
    for snap in classes:
        cid = snap.id
        data = snap.to_dict() or {}
        title = str(data.get("name") or data.get("className") or cid)
        existing_ids = _student_ids_on_class(data)
        current = _count_students_for_class(
            db, cid, existing_ids, students_collection=students_col, class_field=class_field
        )
        target = args.max_n if args.fill_to_max else random.randint(args.min_n, args.max_n)
        need = max(0, target - current)
        print(f"Class {title} ({cid}): current={current}, target={target}, to_add={need}")
        if need == 0:
            if args.fill_to_max and current >= args.max_n:
                print(f"  No adds: class already has {current} student(s), at or above --max ({args.max_n}).")
            elif current > target:
                print(
                    f"  No adds: headcount {current} already exceeds target {target}. "
                    "The script only adds students, never removes. "
                    "Use --fill-to-max --max N to grow to N, or raise --min/--max and run again."
                )
            elif not args.fill_to_max:
                print(
                    f"  No adds: random target equals current ({target}). "
                    "Run again for a new target, or use --fill-to-max."
                )
            continue

        new_ids: list[str] = []

        for _ in range(need):
            doc_ref = db.collection(students_col).document()
            sid = doc_ref.id
            payload = _build_random_student_payload(
                class_id=cid,
                seed_field=seed_field,
                keys=sk,
            )
            if args.dry_run:
                print(f"    [dry-run] would create USER doc {sid} role=student createdAt=<now>")
            else:
                doc_ref.set(payload)
                print(f"    + USER/{sid} name={payload.get(sk['name'])} role={payload.get(sk['role'])}")
            new_ids.append(sid)

        if args.dry_run:
            print(f"  [dry-run] would create {len(new_ids)} students and update class {cid}")
            continue

        if new_ids:
            class_ref = db.collection(classes_col).document(cid)
            class_ref.update({ids_field: firestore.ArrayUnion(new_ids)})
        print(f"  added {len(new_ids)} student USER document(s) (one write each).")

    print("Done.")


if __name__ == "__main__":
    main()
