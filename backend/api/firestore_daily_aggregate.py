"""
Aggregate Firestore attendance log documents into NYC-style daily CSV rows:
School DBN, Date, Enrolled, Absent, Present, Released, temp_max, temp_min, precipitation

Field / collection names follow the same environment variables as ``backend/api/server.py``
(``FIRESTORE_ATTENDANCE_COLLECTION``, ``FIRESTORE_LOG_*``), with optional weather field overrides.

Typical Flutter-style layout (set in ``.env``)::

    FIRESTORE_ATTENDANCE_COLLECTION=ATTENDANCE_LOG
    FIRESTORE_LOG_STUDENT_ID_FIELD=StudentID
    FIRESTORE_LOG_CLASS_ID_FIELD=ClassID
    FIRESTORE_LOG_DAY_KEY_FIELD=DateString
    FIRESTORE_LOG_STATUS_FIELD=Status

``present`` and ``late`` statuses count toward **Present**; ``absent`` → **Absent**; ``released`` → **Released**.
Unknown / empty status is treated as **Absent**. One row per student per day is kept (latest ``updatedAt`` wins).
"""

from __future__ import annotations

import os
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Callable, DefaultDict, Dict, Iterator, List, Optional, Tuple, Union

import pandas as pd


@dataclass(frozen=True)
class FirestoreAttendanceFields:
    collection: str
    student_id: str
    class_id: str
    day_key: str
    status: str
    temp_max: str
    temp_min: str
    precipitation: str
    updated_at: str


def attendance_field_map_from_env() -> FirestoreAttendanceFields:
    return FirestoreAttendanceFields(
        collection=(os.getenv("FIRESTORE_ATTENDANCE_COLLECTION") or "attendance").strip(),
        student_id=(os.getenv("FIRESTORE_LOG_STUDENT_ID_FIELD") or "studentId").strip(),
        class_id=(os.getenv("FIRESTORE_LOG_CLASS_ID_FIELD") or "classId").strip(),
        day_key=(os.getenv("FIRESTORE_LOG_DAY_KEY_FIELD") or "dayKey").strip(),
        status=(os.getenv("FIRESTORE_LOG_STATUS_FIELD") or "status").strip(),
        temp_max=(os.getenv("FIRESTORE_LOG_TEMP_MAX_FIELD") or "temp_max").strip(),
        temp_min=(os.getenv("FIRESTORE_LOG_TEMP_MIN_FIELD") or "temp_min").strip(),
        precipitation=(os.getenv("FIRESTORE_LOG_PRECIPITATION_FIELD") or "precipitation").strip(),
        updated_at=(os.getenv("FIRESTORE_LOG_UPDATED_AT_FIELD") or "updatedAt").strip(),
    )


def _parse_day(s: str) -> Optional[str]:
    raw = (s or "").strip()
    if not raw:
        return None
    if len(raw) >= 10:
        raw = raw[:10]
    try:
        date.fromisoformat(raw)
    except ValueError:
        return None
    return raw


def _status_bucket(raw: str) -> str:
    s = (raw or "").strip().lower()
    if s == "present":
        return "present"
    if s in ("late", "tardy"):
        return "present"
    if s in ("absent",):
        return "absent"
    if s in ("released", "early dismissal", "early_dismissal"):
        return "released"
    if not s:
        return "absent"
    return "absent"


def _coerce_ts(value: Any) -> float:
    if value is None:
        return 0.0
    if hasattr(value, "timestamp"):
        try:
            return float(value.timestamp())  # type: ignore[no-any-return]
        except Exception:
            return 0.0
    if isinstance(value, datetime):
        return value.timestamp()
    return 0.0


def _coerce_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        v = float(value)
        if not (v == v):  # NaN
            return None
        return v
    except (TypeError, ValueError):
        return None


def normalize_snap_dict(data: Dict[str, Any], f: FirestoreAttendanceFields) -> Optional[Dict[str, Any]]:
    sid = str(data.get(f.student_id) or "").strip()
    dk = _parse_day(str(data.get(f.day_key) or "").strip())
    if not sid or not dk:
        return None
    return {
        "student_id": sid,
        "day_key": dk,
        "class_id": str(data.get(f.class_id) or "").strip(),
        "status": str(data.get(f.status) or "").strip(),
        "temp_max": _coerce_float(data.get(f.temp_max)),
        "temp_min": _coerce_float(data.get(f.temp_min)),
        "precipitation": _coerce_float(data.get(f.precipitation)),
        "_ts": _coerce_ts(data.get(f.updated_at)),
    }


def dedupe_latest(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Keep one row per (student_id, day_key): highest updatedAt / last in list."""
    best: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for r in rows:
        key = (r["student_id"], r["day_key"])
        cur = best.get(key)
        if cur is None or float(r.get("_ts") or 0) >= float(cur.get("_ts") or 0):
            best[key] = r
    out = list(best.values())
    out.sort(key=lambda x: (x["day_key"], x["student_id"]))
    return out


def aggregate_daily_rows(
    rows: List[Dict[str, Any]],
    *,
    school_dbn: str,
    group_by_class: bool = False,
    start_day: Optional[str] = None,
    end_day: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Turn per-student rows into daily summary dicts (before DataFrame / CSV)."""
    if start_day:
        rows = [r for r in rows if r["day_key"] >= start_day]
    if end_day:
        rows = [r for r in rows if r["day_key"] <= end_day]

    bucket: DefaultDict[Any, Dict[str, Any]]
    if group_by_class:
        bucket = defaultdict(
            lambda: {
                "present_n": 0,
                "absent_n": 0,
                "released_n": 0,
                "temp_max": [],
                "temp_min": [],
                "precipitation": [],
            }
        )
    else:
        bucket = defaultdict(
            lambda: {
                "present_n": 0,
                "absent_n": 0,
                "released_n": 0,
                "temp_max": [],
                "temp_min": [],
                "precipitation": [],
            }
        )

    for r in rows:
        gkey: Union[str, Tuple[str, str]]
        if group_by_class:
            cid = r.get("class_id") or "_unassigned"
            gkey = (r["day_key"], cid)
        else:
            gkey = r["day_key"]

        b = bucket[gkey]
        cat = _status_bucket(r["status"])
        if cat == "present":
            b["present_n"] += 1
        elif cat == "released":
            b["released_n"] += 1
        else:
            b["absent_n"] += 1

        for key, val in (("temp_max", r.get("temp_max")), ("temp_min", r.get("temp_min")), ("precipitation", r.get("precipitation"))):
            if val is not None:
                b[key].append(float(val))

    out_rows: List[Dict[str, Any]] = []
    for gkey, b in bucket.items():
        if group_by_class:
            day_key, class_id = gkey  # type: ignore[misc]
            dbn = f"{school_dbn}|{class_id}"
        else:
            day_key = str(gkey)
            dbn = school_dbn

        p, a, rel = int(b["present_n"]), int(b["absent_n"]), int(b["released_n"])
        enrolled = p + a + rel

        def _mean(xs: List[float]) -> float:
            return float(sum(xs) / len(xs)) if xs else 0.0

        out_rows.append(
            {
                "School DBN": dbn,
                "Date": day_key,
                "Enrolled": enrolled,
                "Absent": a,
                "Present": p,
                "Released": rel,
                "temp_max": _mean(b["temp_max"]),
                "temp_min": _mean(b["temp_min"]),
                "precipitation": _mean(b["precipitation"]),
            }
        )

    out_rows.sort(key=lambda x: (x["Date"], x["School DBN"]))
    return out_rows


def daily_aggregate_to_dataframe(
    rows: List[Dict[str, Any]],
    *,
    school_dbn: str,
    group_by_class: bool = False,
    start_day: Optional[str] = None,
    end_day: Optional[str] = None,
) -> pd.DataFrame:
    data = aggregate_daily_rows(
        rows,
        school_dbn=school_dbn,
        group_by_class=group_by_class,
        start_day=start_day,
        end_day=end_day,
    )
    cols = [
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
    return pd.DataFrame(data, columns=cols)


def write_nyc_style_csv(df: pd.DataFrame, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def stream_attendance_documents(
    coll: Any,
    f: FirestoreAttendanceFields,
    *,
    start_day: Optional[str] = None,
    end_day: Optional[str] = None,
) -> Iterator[Dict[str, Any]]:
    """
    Yield normalized dicts from Firestore. Uses range queries when both bounds are set,
    otherwise streams the full collection (filter in Python).
    """
    if start_day and end_day:
        snaps = (
            coll.where(f.day_key, ">=", start_day)
            .where(f.day_key, "<=", end_day)
            .stream()
        )
    elif start_day:
        snaps = coll.where(f.day_key, ">=", start_day).stream()
    elif end_day:
        snaps = coll.where(f.day_key, "<=", end_day).stream()
    else:
        snaps = coll.stream()

    for snap in snaps:
        row = normalize_snap_dict(snap.to_dict() or {}, f)
        if row is None:
            continue
        if start_day and row["day_key"] < start_day:
            continue
        if end_day and row["day_key"] > end_day:
            continue
        yield row


def collect_from_firestore(
    db: Any,
    f: Optional[FirestoreAttendanceFields] = None,
    *,
    start_day: Optional[str] = None,
    end_day: Optional[str] = None,
    progress_every: int = 0,
    log: Optional[Callable[[str], None]] = None,
) -> List[Dict[str, Any]]:
    """Pull attendance logs, normalize, dedupe by student+day."""
    f = f or attendance_field_map_from_env()
    coll = db.collection(f.collection)
    raw: List[Dict[str, Any]] = []
    n = 0
    for row in stream_attendance_documents(coll, f, start_day=start_day, end_day=end_day):
        raw.append(row)
        n += 1
        if progress_every and log and n % progress_every == 0:
            log(f"… loaded {n} log document(s)")
    return dedupe_latest(raw)
