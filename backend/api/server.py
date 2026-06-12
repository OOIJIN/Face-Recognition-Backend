import asyncio
import base64
import calendar
import hashlib
import hmac
import html
import json
import logging
import os
import time
import tempfile
import urllib.parse
from collections import defaultdict
from datetime import date, timedelta
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests

import cv2
import numpy as np
import onnxruntime as ort
from fastapi import Body, FastAPI, File, Form, Header, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel
try:
    from ultralytics import YOLO  # torch-dependent import; may fail in CPU-only envs
except Exception as _e:
    YOLO = None
    _YOLO_IMPORT_ERROR = _e

# -----------------------------------------------------------------------------
# Ultralytics -> torchvision NMS dependency
# -----------------------------------------------------------------------------
# Some environments end up with an incomplete torchvision build where
# `torchvision.ops.nms` is missing. Ultralytics calls it during postprocess.
# We provide a small fallback NMS implementation using NumPy so recognition
# endpoints keep working.
try:
    import torchvision  # type: ignore
    import types

    if not hasattr(torchvision, "ops") or not hasattr(getattr(torchvision, "ops", None), "nms"):
        import numpy as _np
        import torch as _torch

        def _nms_numpy(boxes, scores, iou_threshold: float):
            # boxes: [N, 4] in xyxy format
            boxes_np = boxes.detach().cpu().numpy().astype(_np.float32)
            scores_np = scores.detach().cpu().numpy().astype(_np.float32)

            x1 = boxes_np[:, 0]
            y1 = boxes_np[:, 1]
            x2 = boxes_np[:, 2]
            y2 = boxes_np[:, 3]

            areas = _np.clip(x2 - x1, 0, None) * _np.clip(y2 - y1, 0, None)
            order = scores_np.argsort()[::-1]

            keep = []
            while order.size > 0:
                i = int(order[0])
                keep.append(i)

                if order.size == 1:
                    break

                rest = order[1:]

                xx1 = _np.maximum(x1[i], x1[rest])
                yy1 = _np.maximum(y1[i], y1[rest])
                xx2 = _np.minimum(x2[i], x2[rest])
                yy2 = _np.minimum(y2[i], y2[rest])

                w = _np.clip(xx2 - xx1, 0, None)
                h = _np.clip(yy2 - yy1, 0, None)
                inter = w * h
                iou = inter / (_np.clip(areas[i] + areas[rest] - inter, 1e-12, None))

                order = rest[iou < float(iou_threshold)]

            return _torch.tensor(keep, device=scores.device, dtype=_torch.long)

        ops = types.SimpleNamespace()
        ops.nms = _nms_numpy
        torchvision.ops = ops  # type: ignore[attr-defined]
except Exception:
    # If torchvision can't import, face endpoints will fail when YOLO runs.
    pass

from backend.api.db_faces import FaceDB
from backend.api.attendance_model import forecast_attendance
from backend.api import school_attendance_store as school_store

try:
    import firebase_admin
    from firebase_admin import auth as firebase_auth
    from firebase_admin import credentials as firebase_credentials
except Exception:  # pragma: no cover
    firebase_admin = None
    firebase_auth = None
    firebase_credentials = None

app = FastAPI()

# =========================
# Paths
# =========================
PROJECT_ROOT = Path(__file__).resolve().parents[2]  # server.py in FYP/backend/api/
MODELS_DIR = PROJECT_ROOT / "models"


def _load_local_env_file() -> None:
    """
    Load KEY=VALUE pairs from PROJECT_ROOT/.env into process env
    only when those keys are not already set.
    """
    env_path = PROJECT_ROOT / ".env"
    if not env_path.exists():
        return

    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


_load_local_env_file()


def _face_rec_model_name() -> str:
    return (os.getenv("FACE_REC_MODEL") or "insightface").strip().lower()


def _default_insightface_onnx() -> Path:
    return Path.home() / ".insightface" / "models" / "buffalo_l" / "w600k_r50.onnx"


def _resolve_face_rec_onnx() -> Path:
    """
    Recognition ONNX path.

    FACE_REC_ONNX  — explicit file path (highest priority)
    FACE_REC_MODEL — insightface (default) | custom
    """
    override = (os.getenv("FACE_REC_ONNX") or "").strip()
    if override:
        return Path(override).expanduser()

    if _face_rec_model_name() in ("custom", "arcface", "scratch"):
        return MODELS_DIR / "arcface_scratch_ir18.onnx"
    return _default_insightface_onnx()


def _resolve_face_db_dir() -> Path:
    """
    Separate galleries per recognition model so toggling does not overwrite embeddings.

    FACE_DB_DIR    — explicit directory (highest priority)
    FACE_REC_MODEL — insightface -> data/face_db, custom -> data/face_db_custom
    """
    override = (os.getenv("FACE_DB_DIR") or "").strip()
    if override:
        return Path(override).expanduser()

    if _face_rec_model_name() in ("custom", "arcface", "scratch"):
        return PROJECT_ROOT / "data" / "face_db_custom"
    return PROJECT_ROOT / "data" / "face_db"


_FIREBASE_INITIALIZED = False


def _init_firebase_admin() -> None:
    """
    Initialize Firebase Admin SDK once.

    Credentials configuration (choose one):
      - Set GOOGLE_APPLICATION_CREDENTIALS to a service account JSON path
      - Or set FIREBASE_SERVICE_ACCOUNT_PATH to a service account JSON path
    """
    global _FIREBASE_INITIALIZED
    if _FIREBASE_INITIALIZED:
        return
    if firebase_admin is None:
        raise RuntimeError("firebase-admin is not installed")

    sa_path = os.getenv("FIREBASE_SERVICE_ACCOUNT_PATH") or os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
    cred = None
    if sa_path:
        p = Path(sa_path)
        if not p.exists():
            raise RuntimeError(f"Firebase service account file not found: {sa_path}")
        cred = firebase_credentials.Certificate(str(p))
    else:
        # Fallback to ADC (e.g., if you configured it in the environment)
        cred = firebase_credentials.ApplicationDefault()

    # Avoid double-init across reloads
    if not getattr(firebase_admin, "_apps", []):
        firebase_admin.initialize_app(cred)
    _FIREBASE_INITIALIZED = True

YOLO_WEIGHTS = MODELS_DIR / "yolov8s-face.pt"
REC_ONNX = _resolve_face_rec_onnx()
DB_DIR = _resolve_face_db_dir()

# =========================
# Config
# =========================
DET_CONF = 0.4
REC_THRESHOLD = 0.55  # tune this
FACE_SIZE = (112, 112)

# Firestore consecutive-absence scan (same defaults as backend/scripts/seed_attendance_logs.py)
FS_ATTENDANCE_COLLECTION = os.getenv("FIRESTORE_ATTENDANCE_COLLECTION", "attendance")
FS_STUDENTS_COLLECTION = os.getenv("FIRESTORE_STUDENTS_COLLECTION", "students")
FS_CLASSES_COLLECTION = os.getenv("FIRESTORE_CLASSES_COLLECTION", "classes")
FS_USERS_COLLECTION = os.getenv("FIRESTORE_USERS_COLLECTION", "users")
FS_LOG_STUDENT_ID_FIELD = os.getenv("FIRESTORE_LOG_STUDENT_ID_FIELD", "studentId")
FS_LOG_CLASS_ID_FIELD = os.getenv("FIRESTORE_LOG_CLASS_ID_FIELD", "classId")
FS_LOG_DAY_KEY_FIELD = os.getenv("FIRESTORE_LOG_DAY_KEY_FIELD", "dayKey")
FS_LOG_STATUS_FIELD = os.getenv("FIRESTORE_LOG_STATUS_FIELD", "status")
CONSECUTIVE_ABSENCE_WEEKDAYS = max(1, int(os.getenv("CONSECUTIVE_ABSENCE_DAYS", "3")))
ABSENCE_SCAN_SECRET = (os.getenv("ABSENCE_SCAN_SECRET") or "").strip()
# Response marker so clients can confirm the per-student email implementation is loaded.
CONSECUTIVE_ABSENCE_EMAIL_MODE = "per_student_with_pdf_v2"
# Cache scan results briefly to avoid repeated full Firestore reads (Flutter double-tap / retries).
CONSECUTIVE_ABSENCE_SCAN_CACHE_SEC = max(
    0, int(os.getenv("CONSECUTIVE_ABSENCE_SCAN_CACHE_SEC", "300"))
)
_ABSENCE_SCAN_GROUPED_CACHE: Dict[str, Tuple[float, Dict[str, Dict[str, Any]]]] = {}
_ABSENCE_SCAN_LOG = logging.getLogger(__name__)
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONSECUTIVE_ABSENCE_SCAN_DISK_CACHE = (
    os.getenv("CONSECUTIVE_ABSENCE_SCAN_DISK_CACHE", "1").strip().lower()
    not in ("0", "false", "no")
)
CONSECUTIVE_ABSENCE_STALE_DISK_ON_QUOTA = (
    os.getenv("CONSECUTIVE_ABSENCE_STALE_DISK_ON_QUOTA", "1").strip().lower()
    not in ("0", "false", "no")
)
_disk_cache_path = (os.getenv("CONSECUTIVE_ABSENCE_DISK_CACHE_PATH") or "data/cache/absence_scan_grouped.json").strip()
ABSENCE_SCAN_DISK_CACHE_PATH = (
    Path(_disk_cache_path) if Path(_disk_cache_path).is_absolute() else _PROJECT_ROOT / _disk_cache_path
)
CONSECUTIVE_ABSENCE_FIRESTORE_RETRIES = max(
    1, int(os.getenv("CONSECUTIVE_ABSENCE_FIRESTORE_RETRIES", "5"))
)


class FirestoreQuotaExceededError(Exception):
    """Raised when Firestore returns 429 / RESOURCE_EXHAUSTED during absence scan."""

# Signed links in consecutive-absence teacher emails → web page to notify parents
PUBLIC_NOTIFICATION_BASE_URL = (os.getenv("PUBLIC_NOTIFICATION_BASE_URL") or "").strip().rstrip("/")
PARENT_FOLLOWUP_LINK_SECRET = (os.getenv("PARENT_FOLLOWUP_LINK_SECRET") or "").strip()
PARENT_FOLLOWUP_TOKEN_MAX_AGE_SEC = max(
    3600, int(os.getenv("PARENT_FOLLOWUP_TOKEN_MAX_AGE_SEC", str(14 * 24 * 3600)))
)

# Bounding-box postprocessing:
# YOLO face boxes are sometimes a bit too tight, which can lead to:
#  - overlay boxes not covering the full face
#  - poorer embedding crop (if we crop from the tight box)
#
# We expand the YOLO box with padding before:
#  - drawing the bbox
#  - cropping for embeddings
BBOX_PAD_RATIO = 0.20  # padding around the YOLO box

# When the returned bbox is still visually too tall on the phone,
# force a more square box by using the *smaller* of width/height as the side.
SQUARE_SIDE_BIAS_PAD = 0.25  # extra padding applied to the chosen side

# If the bbox appears shifted (e.g., too far right/bottom), apply a tiny center shift.
# Coordinate system is image coords: x->right, y->down.
# Set negative values to move left/up.
DISPLAY_SHIFT_X_RATIO = 0.0
DISPLAY_SHIFT_Y_RATIO = 0.0

# =========================
# Load models once
# =========================
assert REC_ONNX.exists(), f"Missing recognition ONNX: {REC_ONNX}"

yolo = None
sess = None
in_name = None
out_name = None


def _ensure_face_models_loaded():
    """
    Lazy-load heavy/torch-dependent models so the API can still start
    for email/analytics-only usage.
    """
    global yolo, sess, in_name, out_name

    if yolo is not None and sess is not None and in_name is not None and out_name is not None:
        return

    assert YOLO_WEIGHTS.exists(), f"Missing YOLO weights: {YOLO_WEIGHTS}"

    if YOLO is None:
        raise RuntimeError(f"ultralytics/torch failed to import: {_YOLO_IMPORT_ERROR}")

    yolo = YOLO(str(YOLO_WEIGHTS))
    sess = ort.InferenceSession(str(REC_ONNX), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name

db = FaceDB(DB_DIR)


def _preprocess(face_bgr_112: np.ndarray) -> np.ndarray:
    img = face_bgr_112.astype(np.float32)
    img = (img - 127.5) / 127.5
    img = np.transpose(img, (2, 0, 1))  # HWC->CHW
    img = np.expand_dims(img, 0)        # NCHW
    return img


def _decode_image(file_bytes: bytes) -> Optional[np.ndarray]:
    # Decode JPEG/PNG bytes into BGR numpy array.
    # Also apply EXIF orientation so the bbox matches what Flutter sees.
    try:
        import io
        from PIL import Image, ImageOps  # type: ignore

        pil = Image.open(io.BytesIO(file_bytes))
        pil = ImageOps.exif_transpose(pil)
        pil = pil.convert("RGB")
        rgb = np.array(pil)
        bgr = rgb[:, :, ::-1].copy()
        return bgr
    except Exception:
        arr = np.frombuffer(file_bytes, np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return img


def _pad_bbox(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    img_w: int,
    img_h: int,
    *,
    pad_ratio: float = BBOX_PAD_RATIO,
) -> tuple[int, int, int, int]:
    """
    Expand bbox by pad_ratio while staying within image bounds.
    """
    w = max(0, x2 - x1)
    h = max(0, y2 - y1)
    pad_x = int(round(w * pad_ratio))
    pad_y = int(round(h * pad_ratio))

    nx1 = max(0, x1 - pad_x)
    ny1 = max(0, y1 - pad_y)
    nx2 = min(img_w - 1, x2 + pad_x)
    ny2 = min(img_h - 1, y2 + pad_y)
    return nx1, ny1, nx2, ny2


def _square_crop_bbox(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    img_w: int,
    img_h: int,
    *,
    extra_ratio: float = 0.05,
) -> tuple[int, int, int, int]:
    """
    Convert bbox to a square crop centered at the original bbox center.
    Useful for face embedding models that expect consistent framing.
    """
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0

    # Square crop should cover the whole face; use the larger dimension as the base.
    side = max(bw, bh)
    side = side * (1.0 + float(extra_ratio))

    nx1 = int(round(cx - side / 2.0))
    ny1 = int(round(cy - side / 2.0))
    nx2 = int(round(cx + side / 2.0))
    ny2 = int(round(cy + side / 2.0))

    nx1 = max(0, nx1)
    ny1 = max(0, ny1)
    nx2 = min(img_w - 1, nx2)
    ny2 = min(img_h - 1, ny2)
    return nx1, ny1, nx2, ny2


def _get_embedding_crop_bbox(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    img_w: int,
    img_h: int,
) -> tuple[int, int, int, int]:
    """
    Compute a robust crop bbox for embedding extraction.
    Returned bbox to Flutter should remain the *raw detection bbox* (no forcing/squaring),
    but embeddings generally benefit from padded/square crops.
    """
    # pad the raw bbox slightly
    px1, py1, px2, py2 = _pad_bbox(
        x1,
        y1,
        x2,
        y2,
        img_w,
        img_h,
        pad_ratio=BBOX_PAD_RATIO,
    )
    # then make it square to normalize framing for the embedding model
    return _square_crop_bbox(px1, py1, px2, py2, img_w, img_h, extra_ratio=0.10)


def _adjust_bbox_for_display(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    img_w: int,
    img_h: int,
) -> tuple[int, int, int, int]:
    """
    Make bbox closer to a square and adjust it for phone overlay accuracy.
    """
    # Step 1: padding
    x1, y1, x2, y2 = _pad_bbox(
        x1,
        y1,
        x2,
        y2,
        img_w,
        img_h,
        pad_ratio=BBOX_PAD_RATIO,
    )

    # Step 2: force square using smaller dimension
    sx1, sy1, sx2, sy2 = _square_crop_bbox(
        x1,
        y1,
        x2,
        y2,
        img_w,
        img_h,
        extra_ratio=SQUARE_SIDE_BIAS_PAD,
    )
    return sx1, sy1, sx2, sy2


def _detect_all_faces(img_bgr: np.ndarray):
    """
    Returns a list of (x1,y1,x2,y2,conf) for ALL faces above DET_CONF threshold.
    """
    _ensure_face_models_loaded()
    res = yolo(img_bgr, verbose=False)[0]
    if res.boxes is None or len(res.boxes) == 0:
        return []

    faces = []
    for b in res.boxes:
        conf = float(b.conf[0])
        if conf >= DET_CONF:
            x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
            faces.append((x1, y1, x2, y2, conf))
    return faces


def _detect_best_face(img_bgr: np.ndarray):
    """
    Returns (x1,y1,x2,y2,conf) for the highest-confidence face, or None.
    """
    faces = _detect_all_faces(img_bgr)
    if not faces:
        return None
    return max(faces, key=lambda f: f[4])


def _embed_face(face_bgr_112: np.ndarray) -> np.ndarray:
    _ensure_face_models_loaded()
    inp = _preprocess(face_bgr_112)
    emb = sess.run([out_name], {in_name: inp})[0][0].astype(np.float32)
    emb /= (np.linalg.norm(emb) + 1e-9)
    return emb


def _recognize_each_face_detection(
    img: np.ndarray,
    dets: List[tuple],
    *,
    collect_timings: bool = False,
) -> Tuple[List[dict], float, float]:
    """
    Embed + match every face in `dets` (each: x1,y1,x2,y2,conf).
    Returns (list of result dicts, emb_ms_total, match_ms_total).
    Timings are zero unless collect_timings=True.
    """
    results: List[dict] = []
    emb_ms_total = 0.0
    match_ms_total = 0.0
    img_h, img_w = img.shape[:2]

    for (x1, y1, x2, y2, det_conf) in dets:
        x1_raw, y1_raw, x2_raw, y2_raw = x1, y1, x2, y2
        bbox_norm = [
            max(0.0, min(1.0, float(x1_raw) / float(img_w))),
            max(0.0, min(1.0, float(y1_raw) / float(img_h))),
            max(0.0, min(1.0, float(x2_raw) / float(img_w))),
            max(0.0, min(1.0, float(y2_raw) / float(img_h))),
        ]
        cx1, cy1, cx2, cy2 = _get_embedding_crop_bbox(
            x1_raw, y1_raw, x2_raw, y2_raw, img_w, img_h
        )
        face_crop = img[max(0, cy1):max(0, cy2), max(0, cx1):max(0, cx2)]
        if face_crop.size == 0:
            results.append(
                {
                    "bbox": bbox_norm,
                    "name": "Unknown",
                    "student_id": None,
                    "score": 0.0,
                    "det_conf": float(det_conf),
                }
            )
            continue

        face_crop = cv2.resize(face_crop, FACE_SIZE, interpolation=cv2.INTER_AREA)
        if collect_timings:
            t0 = time.perf_counter()
            emb = _embed_face(face_crop)
            emb_ms_total += (time.perf_counter() - t0) * 1000.0
            t0 = time.perf_counter()
            sid, best_name, best_score = db.recognize(emb, threshold=REC_THRESHOLD)
            match_ms_total += (time.perf_counter() - t0) * 1000.0
        else:
            emb = _embed_face(face_crop)
            sid, best_name, best_score = db.recognize(emb, threshold=REC_THRESHOLD)

        results.append(
            {
                "bbox": bbox_norm,
                "name": best_name,
                "student_id": sid,
                "score": float(best_score),
                "det_conf": float(det_conf),
            }
        )

    return results, emb_ms_total, match_ms_total


def _extract_embedding_from_image(img_bgr: np.ndarray):
    det = _detect_best_face(img_bgr)
    if det is None:
        return None, None

    # Raw bbox returned to Flutter:
    # We return NORMALIZED pixel corners [x1,y1,x2,y2] in range [0..1]
    # so Flutter draws consistently even if imgW/imgH differ due to EXIF/orientation.
    x1_raw, y1_raw, x2_raw, y2_raw, conf = det

    img_h, img_w = img_bgr.shape[:2]
    cx1, cy1, cx2, cy2 = _get_embedding_crop_bbox(
        x1_raw, y1_raw, x2_raw, y2_raw, img_w, img_h
    )

    face = img_bgr[max(0, cy1):max(0, cy2), max(0, cx1):max(0, cx2)]
    if face.size == 0:
        return None, None

    face = cv2.resize(face, FACE_SIZE, interpolation=cv2.INTER_AREA)
    emb = _embed_face(face)
    bbox_norm = [
        float(x1_raw) / float(img_w),
        float(y1_raw) / float(img_h),
        float(x2_raw) / float(img_w),
        float(y2_raw) / float(img_h),
    ]
    return emb, {"bbox": bbox_norm, "det_conf": conf}


def _unique_by_cosine(embs: List[np.ndarray], cand: np.ndarray, max_sim: float = 0.95) -> bool:
    """
    Returns True if `cand` is sufficiently different from embeddings in `embs`.
    """
    if not embs:
        return True
    cand = cand.astype(np.float32)
    cand /= (np.linalg.norm(cand) + 1e-9)
    for e in embs:
        sim = float(np.dot(e, cand))
        if sim >= max_sim:
            return False
    return True


def _extract_embeddings_from_video_bytes(
    video_bytes: bytes,
    *,
    max_frames: int = 40,
    sample_every_sec: float = 0.6,
    min_det_conf: float = 0.50,
) -> List[np.ndarray]:
    """
    Extract multiple face embeddings from a video clip by sampling frames over time.
    Intended to capture different angles/lighting.
    """
    collected: List[np.ndarray] = []

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=True) as tmp:
        tmp.write(video_bytes)
        tmp.flush()

        cap = cv2.VideoCapture(tmp.name)
        if not cap.isOpened():
            return collected

        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps is None or fps <= 0:
            fps = 25.0

        step = max(1, int(round(fps * sample_every_sec)))
        frame_i = 0
        kept_frames = 0

        while kept_frames < max_frames:
            ok, frame = cap.read()
            if not ok:
                break

            if frame_i % step != 0:
                frame_i += 1
                continue

            det = _detect_best_face(frame)
            if det is None:
                frame_i += 1
                continue

            x1, y1, x2, y2, conf = det
            if float(conf) < float(min_det_conf):
                frame_i += 1
                continue

            img_h, img_w = frame.shape[:2]
            cx1, cy1, cx2, cy2 = _get_embedding_crop_bbox(
                x1, y1, x2, y2, img_w, img_h
            )
            face = frame[max(0, cy1):max(0, cy2), max(0, cx1):max(0, cx2)]
            if face.size == 0:
                frame_i += 1
                continue

            face = cv2.resize(face, FACE_SIZE, interpolation=cv2.INTER_AREA)
            emb = _embed_face(face)

            # keep only "diverse enough" embeddings to avoid duplicates
            if _unique_by_cosine(collected, emb, max_sim=0.97):
                collected.append(emb)
                kept_frames += 1

            frame_i += 1

        cap.release()

    return collected


@app.get("/health")
def health():
    return {
        "ok": True,
        "students": len(db.student_meta),
        "face_rec_model": _face_rec_model_name(),
        "face_rec_onnx": str(REC_ONNX),
        "face_db_dir": str(DB_DIR),
        "rec_threshold": REC_THRESHOLD,
    }


@app.get("/labels")
def list_labels():
    """
    List all known face labels stored in the local FaceDB.
    """
    return {"labels": db.list_students(), "count": len(db.student_meta)}


class DeleteUserRequest(BaseModel):
    user_id: str


@app.post("/delete_user")
async def delete_user(payload: DeleteUserRequest = Body(...)):
    """
    Body: {"user_id": "..."}
    Action: delete the user label + all embeddings for that user.
    """
    removed = db.delete_student(payload.user_id)
    return {"success": True, "user_id": str(payload.user_id), "embeddings_removed": removed}


@app.post("/remove_label")
async def remove_label(user_id: str = Form(...)):
    """
    Remove a face label (user) and ALL stored embeddings for that user.
    """
    removed = db.delete_student(user_id)
    return {"success": True, "user_id": str(user_id), "embeddings_removed": removed}


@app.get("/analytics/attendance_forecast")
async def attendance_forecast(
    days: int = 10,
    start_date: Optional[str] = Query(
        None,
        description=(
            "First calendar day to forecast (YYYY-MM-DD), e.g. first day of the month shown "
            "in the app. If omitted, forecasts begin the day after the last date in the training CSV."
        ),
    ),
    year: Optional[int] = Query(
        None,
        ge=2000,
        le=2100,
        description="If set with month, forecasts that whole calendar month (overrides days/start_date).",
    ),
    month: Optional[int] = Query(None, ge=1, le=12),
    weekdays_only: bool = Query(
        False,
        description=(
            "If true, ``days`` is the number of Mon–Fri forecasts only (no Sat/Sun rows). "
            "Use with start_date when the UI says 'next 7 weekdays' so day 3 (e.g. Friday) "
            "still gets a forecast row; calendar 7-day mode injects zeros on weekends "
            "which breaks strict weekday indexing in some clients."
        ),
    ),
):
    """
    Returns XGBoost-based attendance forecast for `days` calendar days.

    **Why the app shows "--" for forecast:** (1) Response must be read from the **forecast** array
    (not the JSON root). (2) Each cell must match **date** exactly, e.g. `2026-04-03`. (3) Use
    field **pred** for the percentage. (4) Without **start_date** (or **year**+**month**), API
    dates are after the NYC CSV end (~2019), so nothing matches April 2026 → empty UI.

    **Easiest fix for a month grid:** `GET .../attendance_forecast?year=2026&month=4`

    **Weather exog for predictions:** when both ``SCHOOL_WEATHER_LAT`` and ``SCHOOL_WEATHER_LON`` are set in the
    server environment, future rows use Open-Meteo **archive** (before today) + **forecast** (today onward, up to 16 days),
    with weekday means as fallback. Response includes ``futureExogWeatherMode``. Set ``ATTENDANCE_OPEN_METEO_FUTURE_EXOG=0`` to force weekday means only.

    Weekend days use pred=0 (no school). Map the **top** layer to actual attendance and the
    **bottom** layer to `pred` by exact `date` string match.

    Response format:
    {
      "days": 10,
      "history_last_date": "2019-06-28",
      "forecast": [
        {"date": "YYYY-MM-DD", "pred": 94.3, "lower": 92.1, "upper": 96.0},
        ...
      ]
    }
    """
    eff_days = days
    eff_start = start_date
    if year is not None and month is not None:
        eff_start = f"{year:04d}-{month:02d}-01"
        eff_days = calendar.monthrange(year, month)[1]

    if eff_days <= 0 or eff_days > 60:
        return {"error": "days must be between 1 and 60"}

    eff_weekdays_only = weekdays_only if (year is None or month is None) else False

    try:
        payload = forecast_attendance(
            days=eff_days, start_date=eff_start, weekdays_only=eff_weekdays_only
        )
    except FileNotFoundError:
        return {
            "error": "attendance CSV not found",
            "path": str(
                Path(__file__).resolve().parents[2]
                / "data"
                / "data analytic dataset"
                / "2018-2019_Daily_Attendance_20240429.csv"
            ),
        }
    except Exception as e:
        return {"error": "failed_to_forecast", "detail": str(e)}

    return {
        "days": eff_days,
        "start_date": eff_start,
        "year": year,
        "month": month,
        "weekdays_only": eff_weekdays_only,
        "history_last_date": payload.get("history_last_date"),
        "forecast": payload.get("forecast", []),
        "futureExogWeatherMode": payload.get("futureExogWeatherMode"),
        "weekendHistoryMode": payload.get("weekendHistoryMode"),
        "trainWeekdayMeanPct": payload.get("trainWeekdayMeanPct"),
        "forecastRescueBlend": payload.get("forecastRescueBlend"),
        "forecastRescueBelowPct": payload.get("forecastRescueBelowPct"),
    }


class SchoolDayUpsertRequest(BaseModel):
    """One school day for local DB + optional Open-Meteo weather (see module docstring)."""

    day: str  # YYYY-MM-DD
    enrolled: float
    present: float
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    fetchWeather: bool = True
    notes: Optional[str] = None
    # Optional manual weather; when set, Open-Meteo is not called.
    temp_max: Optional[float] = None
    temp_min: Optional[float] = None
    precipitation: Optional[float] = None


class SchoolWeatherSiteRequest(BaseModel):
    """Admin campus / building coordinates (decimal degrees). Prefer 5–7 decimals from a map pin."""

    latitude: float
    longitude: float
    placeLabel: Optional[str] = None


@app.get("/analytics/school/weather_location")
async def analytics_get_school_weather_location():
    """
    Effective Open-Meteo coordinates (used for the next weather fetch) plus optional admin-saved site.

    Priority: per-request lat/lon on ``POST /analytics/school_day`` (not shown here) → saved admin site
    → ``SCHOOL_WEATHER_LAT`` / ``SCHOOL_WEATHER_LON`` if both set → built-in example.
    """
    school_store.init_db()

    def _status() -> Dict[str, Any]:
        elat, elon, src = school_store.resolve_weather_coordinates()
        return {
            "effective": {"latitude": elat, "longitude": elon, "source": src},
            "adminSaved": school_store.get_admin_weather_location(),
            "environmentVariablesPresent": school_store.env_weather_variables_set(),
        }

    return {"ok": True, **(await asyncio.to_thread(_status))}


@app.put("/analytics/school/weather_location")
async def analytics_put_school_weather_location(payload: SchoolWeatherSiteRequest = Body(...)):
    """Save the school's map position for all future Open-Meteo calls (unless overridden per day in POST /school_day)."""

    def _run():
        return school_store.set_admin_weather_location(
            payload.latitude,
            payload.longitude,
            place_label=payload.placeLabel,
        )

    try:
        saved = await asyncio.to_thread(_run)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e

    elat, elon, src = school_store.resolve_weather_coordinates()
    return {
        "ok": True,
        "adminSaved": saved,
        "effective": {"latitude": elat, "longitude": elon, "source": src},
    }


@app.delete("/analytics/school/weather_location")
async def analytics_delete_school_weather_location():
    """Remove admin-saved coordinates (falls back to env vars or built-in default)."""
    await asyncio.to_thread(school_store.clear_admin_weather_location)
    school_store.init_db()
    elat, elon, src = school_store.resolve_weather_coordinates()
    return {"ok": True, "cleared": True, "effective": {"latitude": elat, "longitude": elon, "source": src}}


@app.post("/analytics/school_day")
async def analytics_add_school_day(payload: SchoolDayUpsertRequest = Body(...)):
    """
    Upsert one day of school-wide Enrolled/Present into SQLite (``data/analytics/school_attendance.sqlite``).

    When ``fetchWeather`` is true (default), temperature and precipitation are filled from **Open-Meteo**
    (free, no API key). Coordinates resolve in order: optional body ``latitude``/``longitude`` →
    admin site from ``PUT /analytics/school/weather_location`` → ``SCHOOL_WEATHER_LAT`` / ``SCHOOL_WEATHER_LON``
    if both set in the environment → built-in example.
    """
    try:
        d = date.fromisoformat(str(payload.day).strip()[:10])
    except ValueError as e:
        raise HTTPException(status_code=400, detail=f"invalid day: {payload.day}") from e

    override = None
    if payload.temp_max is not None and payload.temp_min is not None:
        override = {
            "temp_max": float(payload.temp_max),
            "temp_min": float(payload.temp_min),
            "precipitation": float(payload.precipitation or 0.0),
        }

    try:
        row = await asyncio.to_thread(
            school_store.upsert_school_day,
            d,
            float(payload.enrolled),
            float(payload.present),
            latitude=payload.latitude,
            longitude=payload.longitude,
            fetch_weather=payload.fetchWeather,
            notes=payload.notes,
            override_weather=override,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except requests.RequestException as e:
        raise HTTPException(status_code=502, detail=f"weather_http_error: {e}") from e
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e

    return {"ok": True, "record": row}


@app.get("/analytics/school_day/records")
async def analytics_list_school_days(limit: int = Query(500, ge=1, le=5000)):
    school_store.init_db()
    rows = await asyncio.to_thread(school_store.list_school_days, limit)
    return {"ok": True, "count": len(rows), "records": rows}


@app.get("/analytics/school_day/export.csv")
async def analytics_export_school_csv():
    path = await asyncio.to_thread(school_store.export_school_to_csv, None)
    return FileResponse(
        path,
        media_type="text/csv",
        filename="school_daily_export.csv",
    )


@app.get("/analytics/school_day/export.xlsx")
async def analytics_export_school_xlsx():
    try:
        path = await asyncio.to_thread(school_store.export_school_to_excel, None)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e
    return FileResponse(
        path,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        filename="school_daily_export.xlsx",
    )


@app.post("/analytics/school_day/build_merged_training_csv")
async def analytics_build_merged_training_csv(
    school_overrides_nyc: bool = Query(
        True,
        description="If true, school SQLite rows replace NYC aggregate for the same calendar date.",
    ),
):
    """
    Writes ``data/analytics/merged_training_daily.csv`` (NYC aggregate + your school overlay).

    Point ``ATTENDANCE_TRAINING_CSV`` at this file, delete ``data/models/attendance_xgboost.pkl`` (or run the train script),
    then restart the API so the forecaster retrains on first request.
    """
    try:
        path = await asyncio.to_thread(
            school_store.build_merged_training_daily_csv,
            None,
            school_overrides_nyc=school_overrides_nyc,
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    return {
        "ok": True,
        "path": str(path),
        "hint": "Set ATTENDANCE_TRAINING_CSV to this path and remove attendance_xgboost.pkl to retrain on next forecast.",
    }


# ---------------------------------------------------------------------------
# Teacher comment / report motivation LLM — Gemini (cloud) or Ollama (local)
# ---------------------------------------------------------------------------
# Set ATTENDANCE_LLM_PROVIDER=ollama for local inference (no Gemini API key).
# Requires Ollama running (default http://127.0.0.1:11434) and OLLAMA_MODEL (e.g. qwen2.5:1.5b).
_LLM_PROVIDER = (os.getenv("ATTENDANCE_LLM_PROVIDER") or "gemini").strip().lower()
_USE_OLLAMA_FOR_ATTENDANCE_LLM = _LLM_PROVIDER == "ollama"

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")

OLLAMA_BASE_URL = (os.getenv("OLLAMA_BASE_URL") or "http://127.0.0.1:11434").strip().rstrip("/")
OLLAMA_MODEL = (os.getenv("OLLAMA_MODEL") or "").strip()
OLLAMA_TIMEOUT_SEC = float(os.getenv("OLLAMA_TIMEOUT_SEC") or "120")


def _motivation_llm_source_and_model(mot_uses_api: bool) -> Tuple[str, Optional[str]]:
    """motivationSource + model name for JSON responses."""
    if not mot_uses_api:
        return "hardcoded", None
    if _USE_OLLAMA_FOR_ATTENDANCE_LLM:
        return "ollama_api", OLLAMA_MODEL or None
    return "gemini_api", GEMINI_MODEL


class TeacherCommentRequest(BaseModel):
    """
    Context for a short teacher-style attendance comment or parent email body.
    studentId optional; classId/className supported.
    For /analytics/teacher_comment, day counts are not echoed (qualitative comment only).
    For /analytics/attendance_email_body, presentDays/absentDays/lateDays/totalDays/attendancePercent
    are included in the template; teacherSalutation/teacherName/teacherPhone add the closing contact line.
    """

    studentName: str
    studentId: Optional[str] = None
    className: Optional[str] = None
    classId: Optional[str] = None
    presentDays: Optional[int] = None
    absentDays: Optional[int] = None
    lateDays: Optional[int] = None
    totalDays: Optional[int] = None
    summary: Optional[str] = None
    attendancePercent: Optional[float] = None
    periodLabel: Optional[str] = None
    tone: Optional[str] = "professional"
    maxWords: int = 200
    # For attendance email body only: how parents should reach the class teacher
    teacherSalutation: Optional[str] = None  # "Mr" or "Ms" (optional; defaults to Mr)
    teacherName: Optional[str] = None  # full name; first word used as first name in email
    teacherPhone: Optional[str] = None


def _teacher_first_name(full_name: Optional[str]) -> str:
    if not full_name or not str(full_name).strip():
        return ""
    return str(full_name).strip().split()[0]


def _normalize_teacher_salutation(raw: Optional[str]) -> str:
    if not raw or not str(raw).strip():
        return "Mr"
    low = str(raw).strip().lower().rstrip(".")
    if low in ("ms", "mrs", "miss", "mdm", "madam"):
        return "Ms"
    if low == "mr":
        return "Mr"
    return "Mr"


def _teacher_contact_sentence(payload: TeacherCommentRequest) -> Optional[str]:
    """One line for email: Mr/Ms + first name + phone when enough info is present."""
    first = _teacher_first_name(payload.teacherName)
    phone = (payload.teacherPhone or "").strip()
    if not first and not phone:
        return None
    sal = _normalize_teacher_salutation(payload.teacherSalutation)
    if first and phone:
        return f"For any inquiries, feel free to contact {sal} {first} at {phone}."
    if phone:
        return f"For any inquiries, feel free to contact the teacher at {phone}."
    return f"Please contact {sal} {first}."


def _teacher_comment_student_ref(payload: TeacherCommentRequest) -> str:
    if payload.studentId and payload.studentId.strip():
        return f"{payload.studentName} (ID: {payload.studentId.strip()})"
    return payload.studentName


_GENERIC_ATTENDANCE_CLOSING = (
    "Please continue to support regular attendance and communicate any concerns with the school."
)

_ATTENDANCE_REPORT_EMAIL_SIGNATURE = "Best Regards,\nAttendTrack"


def _default_teacher_comment_body(
    payload: TeacherCommentRequest,
    *,
    include_class: bool = False,
    include_student: bool = False,
) -> List[str]:
    parts: List[str] = []
    if include_student:
        parts.append(f"Student: {_teacher_comment_student_ref(payload)}.")
    if include_class and (payload.classId or payload.className):
        cid = payload.classId or ""
        cname = payload.className or ""
        if cid and cname:
            parts.append(f"Class: {cname} ({cid}).")
        elif cname:
            parts.append(f"Class: {cname}.")
        elif cid:
            parts.append(f"Class ID: {cid}.")
    if payload.periodLabel:
        parts.append(f"Period: {payload.periodLabel}.")
    if payload.attendancePercent is not None:
        parts.append(f"Overall attendance is approximately {payload.attendancePercent:.1f}%.")
    if payload.summary:
        parts.append(payload.summary.strip())
    return parts


def _default_teacher_comment(payload: TeacherCommentRequest) -> str:
    parts = _default_teacher_comment_body(payload)
    parts.append(_GENERIC_ATTENDANCE_CLOSING)
    return " ".join(parts)


def _build_teacher_comment_prompt(
    payload: TeacherCommentRequest, *, include_class_context: bool = True
) -> str:
    lines = [
        "You are writing a short, factual comment for a school attendance report.",
        "Do not invent specific incidents; stay generic and supportive.",
        f"Tone: {payload.tone or 'professional'}.",
        f"Maximum length: about {payload.maxWords} words.",
        "",
        f"Student: {_teacher_comment_student_ref(payload)}",
    ]
    if include_class_context:
        if payload.classId:
            lines.append(f"Class ID: {payload.classId}")
        if payload.className:
            lines.append(f"Class name: {payload.className}")
    if payload.periodLabel:
        lines.append(f"Reporting period: {payload.periodLabel}")
    if payload.attendancePercent is not None:
        lines.append(f"Attendance rate (if provided): {payload.attendancePercent:.1f}%")
    if payload.summary:
        lines.append(f"Additional context from the school system:\n{payload.summary}")
    lines.append("")
    lines.append(
        "Do not quote day-by-day counts (present/absent/late days or similar); "
        "keep the comment qualitative and supportive."
    )
    lines.append("Write one paragraph suitable for parents (no markdown, no bullet list).")
    return "\n".join(lines)


def _period_phrase_for_attendance_rate(period_label: Optional[str]) -> str:
    pl = (period_label or "").strip()
    return pl if pl else "this reporting period"


def _hardcoded_attendance_stats_paragraph(
    *,
    student_name: str,
    present_days: Optional[int],
    absent_days: Optional[int],
    late_days: Optional[int],
    attendance_percent: Optional[float],
    period_label: Optional[str],
) -> Optional[str]:
    """
    One fixed-style paragraph with factual stats (not LLM).
    Example: "student1 has attended class for 3 day(s) and has been absent for 2 day(s).
    The attendance rate for this month is 57.0%."
    """
    name = (student_name or "").strip() or "The student"
    p, a = present_days, absent_days
    late_n = late_days
    rate = attendance_percent

    if p is None and a is None and (late_n is None or late_n <= 0) and rate is None:
        return None

    sentences: List[str] = []
    clauses: List[str] = []
    if p is not None:
        clauses.append(f"has attended class for {p} day(s)")
    if a is not None:
        clauses.append(f"has been absent for {a} day(s)")
    if late_n is not None and late_n > 0:
        clauses.append(f"has been recorded late on {late_n} day(s)")

    if clauses:
        if len(clauses) == 1:
            sentences.append(f"{name} {clauses[0]}.")
        else:
            sentences.append(f"{name} " + ", ".join(clauses[:-1]) + f", and {clauses[-1]}.")

    if rate is not None:
        pp = _period_phrase_for_attendance_rate(period_label)
        sentences.append(f"The attendance rate for {pp} is {rate:.1f}%.")

    pls = (period_label or "").strip()
    if pls and sentences and rate is None:
        sentences.append(f"These counts apply to {pls}.")

    return " ".join(sentences) if sentences else None


def _build_gemini_attendance_motivation_prompt(
    *,
    student_name: str,
    present_days: Optional[int],
    absent_days: Optional[int],
    late_days: Optional[int],
    attendance_percent: Optional[float],
    period_label: Optional[str],
) -> str:
    lines = [
        "Write exactly one short paragraph for an email to parents or guardians about a student's school attendance.",
        "Do not repeat specific numbers (days present, absent, late, or percentage); those appear in a separate sentence in the email.",
        "If attendance is strong, offer brief, genuine praise and positive reinforcement.",
        "If attendance could improve, write a warm, motivating message that encourages regular attendance—supportive and hopeful, never harsh or blaming.",
        "Tone: professional and caring. No markdown, no bullet points, no greeting line, one paragraph only.",
        f"Student's name (use naturally in the paragraph): {student_name}",
    ]
    if period_label and str(period_label).strip():
        lines.append(f"Reporting period (context only; do not quote as a statistic): {period_label.strip()}")
    # Hints for the model without echoing exact stats in output
    hints: List[str] = []
    if attendance_percent is not None:
        hints.append("overall rate is relatively high" if attendance_percent >= 85 else "overall rate has room to improve")
    if absent_days is not None and absent_days >= 3:
        hints.append("absences are somewhat frequent")
    if hints:
        lines.append("Internal tone hints (do not mention these phrases literally): " + "; ".join(hints) + ".")
    return "\n".join(lines)


def _default_attendance_motivation_paragraph(attendance_percent: Optional[float]) -> str:
    if attendance_percent is not None and attendance_percent >= 85:
        return (
            "Thank you for helping maintain strong attendance—being present consistently "
            "really supports learning and classroom momentum, and we are glad to see that commitment."
        )
    return (
        "We know schedules can be challenging; regular attendance makes a real difference "
        "to your child's progress, and we encourage prioritizing school days whenever it is feasible."
    )


def _motivation_paragraph_for_attendance_email(
    *,
    student_name: str,
    present_days: Optional[int],
    absent_days: Optional[int],
    late_days: Optional[int],
    attendance_percent: Optional[float],
    period_label: Optional[str],
) -> Tuple[str, bool, Optional[Dict[str, Any]]]:
    """
    Returns (paragraph, uses_llm_api, debug).

    When uses_llm_api is False, debug explains fallback (no key, Ollama down, etc.).
    When uses_llm_api is True, debug is None.
    """
    prompt = _build_gemini_attendance_motivation_prompt(
        student_name=student_name,
        present_days=present_days,
        absent_days=absent_days,
        late_days=late_days,
        attendance_percent=attendance_percent,
        period_label=period_label,
    )
    if _USE_OLLAMA_FOR_ATTENDANCE_LLM:
        if not OLLAMA_MODEL:
            return (
                _default_attendance_motivation_paragraph(attendance_percent),
                False,
                {
                    "reason": "no_ollama_model",
                    "message": "OLLAMA_MODEL is not set.",
                    "hint": "Set OLLAMA_MODEL to a pulled model name (e.g. qwen2.5:1.5b) and run ollama serve.",
                },
            )
        try:
            text = _call_ollama_text(prompt).strip()
            if text:
                return text, True, None
            return (
                _default_attendance_motivation_paragraph(attendance_percent),
                False,
                {
                    "reason": "empty_api_response",
                    "message": "Ollama returned no usable text (empty after trim).",
                    "model": OLLAMA_MODEL,
                },
            )
        except Exception as e:
            return (
                _default_attendance_motivation_paragraph(attendance_percent),
                False,
                {
                    "reason": "api_error",
                    "errorType": type(e).__name__,
                    "message": str(e),
                    "model": OLLAMA_MODEL,
                },
            )

    if not GEMINI_API_KEY:
        return (
            _default_attendance_motivation_paragraph(attendance_percent),
            False,
            {
                "reason": "no_api_key",
                "message": "GEMINI_API_KEY and GOOGLE_API_KEY are not set in the server environment.",
                "hint": "Set GEMINI_API_KEY (or GOOGLE_API_KEY) on the backend to use the Gemini API.",
            },
        )
    try:
        text = _call_gemini_text(prompt).strip()
        if text:
            return text, True, None
        return (
            _default_attendance_motivation_paragraph(attendance_percent),
            False,
            {
                "reason": "empty_api_response",
                "message": "Gemini returned no usable text (empty after trim).",
                "model": GEMINI_MODEL,
            },
        )
    except Exception as e:
        return (
            _default_attendance_motivation_paragraph(attendance_percent),
            False,
            {
                "reason": "api_error",
                "errorType": type(e).__name__,
                "message": str(e),
                "model": GEMINI_MODEL,
            },
        )


def _build_attendance_report_email_core(
    *,
    student_name: str,
    student_id: str,
    class_name: Optional[str] = None,
    class_id: Optional[str] = None,
    present_days: Optional[int] = None,
    absent_days: Optional[int] = None,
    late_days: Optional[int] = None,
    attendance_percent: Optional[float] = None,
    period_label: Optional[str] = None,
    has_pdf_attachment: bool = True,
    contact_line: Optional[str] = None,
    motivation_paragraph: str = "",
) -> str:
    """
    Plain-text body placed after the per-recipient greeting when sending attendance reports.
    Greeting (Dear …,) is added separately in send_attendance_report_email.
    Factual stats are one hard-coded paragraph; motivation/praise is a separate LLM paragraph.
    """
    lines: List[str] = []
    name = (student_name or "").strip() or "the student"
    sid = (student_id or "").strip()
    cname = (class_name or "").strip()
    cid = (class_id or "").strip()

    if sid:
        lines.append(f"Attendance report for {name} (Student ID: {sid}).")
    else:
        lines.append(f"Attendance report for {name}.")

    lines.append("")
    lines.append(f"We are writing regarding {name}'s attendance to keep you informed.")

    stats = _hardcoded_attendance_stats_paragraph(
        student_name=name,
        present_days=present_days,
        absent_days=absent_days,
        late_days=late_days,
        attendance_percent=attendance_percent,
        period_label=period_label,
    )
    if stats:
        lines.append("")
        lines.append(stats)

    mot = (motivation_paragraph or "").strip()
    if mot:
        lines.append("")
        lines.append(mot)

    # if cname and cid:
    #     lines.append("")
    #     lines.append(f"{name} is in class {cname} ({cid}).")
    # elif cname:
    #     lines.append("")
    #     lines.append(f"{name} is in class {cname}.")
    # elif cid:
    #     lines.append("")
    #     lines.append(f"{name} is associated with class ID {cid}.")

    lines.append("")
    if has_pdf_attachment:
        lines.append("Please review the attached attendance report PDF for full details.")
    else:
        lines.append("Please refer to the attendance summary shared with this message for details.")

    cl = (contact_line or "").strip()
    if cl:
        lines.append("")
        lines.append(cl)

    lines.append("")
    lines.extend(_ATTENDANCE_REPORT_EMAIL_SIGNATURE.split("\n"))

    return "\n".join(lines)


def _attendance_report_email_core_from_teacher_request(
    p: TeacherCommentRequest,
    *,
    has_pdf_attachment: bool = True,
    motivation_paragraph: str = "",
) -> str:
    return _build_attendance_report_email_core(
        student_name=p.studentName,
        student_id=(p.studentId or "").strip(),
        class_name=p.className,
        class_id=p.classId,
        present_days=p.presentDays,
        absent_days=p.absentDays,
        late_days=p.lateDays,
        attendance_percent=p.attendancePercent,
        period_label=p.periodLabel,
        has_pdf_attachment=has_pdf_attachment,
        contact_line=_teacher_contact_sentence(p),
        motivation_paragraph=motivation_paragraph,
    )


def _merge_attendance_report_body_text(
    core: str, body_text: Optional[str], contact_line: Optional[str]
) -> str:
    """Append client bodyText when it adds content beyond duplicated contact line."""
    extra = (body_text or "").strip()
    if not extra:
        return core
    c = (contact_line or "").strip()
    if c and " ".join(extra.split()) == " ".join(c.split()):
        return core
    if extra in core or core.endswith(extra):
        return core
    return f"{core}\n\n{extra}"


def _call_gemini_text(prompt: str) -> str:
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY not configured")

    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{GEMINI_MODEL}:generateContent"
    )
    body = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.6,
            "maxOutputTokens": 512,
        },
    }

    r = requests.post(
        url,
        params={"key": GEMINI_API_KEY},
        json=body,
        timeout=60,
    )
    if r.status_code >= 400:
        raise RuntimeError(f"Gemini HTTP {r.status_code}: {r.text[:500]}")

    data = r.json()
    candidates = data.get("candidates") or []
    if not candidates:
        block = data.get("promptFeedback", {})
        raise RuntimeError(f"Gemini returned no candidates: {block}")

    parts_out = candidates[0].get("content", {}).get("parts") or []
    texts = [p.get("text", "") for p in parts_out if isinstance(p, dict)]
    text = "".join(texts).strip()
    if not text:
        raise RuntimeError("Gemini returned empty text")
    return text


def _call_ollama_text(prompt: str) -> str:
    """Non-streaming chat against local Ollama: POST /api/chat."""
    if not OLLAMA_MODEL:
        raise RuntimeError("OLLAMA_MODEL not configured")
    url = f"{OLLAMA_BASE_URL}/api/chat"
    body: Dict[str, Any] = {
        "model": OLLAMA_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "options": {"temperature": 0.6, "num_predict": 512},
    }
    r = requests.post(url, json=body, timeout=OLLAMA_TIMEOUT_SEC)
    if r.status_code >= 400:
        raise RuntimeError(f"Ollama HTTP {r.status_code}: {r.text[:500]}")
    data = r.json()
    msg = data.get("message") or {}
    text = (msg.get("content") or "").strip()
    if not text:
        raise RuntimeError(f"Ollama returned empty text: {str(data)[:300]}")
    return text


@app.post("/analytics/teacher_comment")
async def teacher_comment(payload: TeacherCommentRequest = Body(...)):
    """
    Generate a short teacher/parent-facing attendance comment.

    - **Gemini**: set `GEMINI_API_KEY` (or `GOOGLE_API_KEY`).
    - **Ollama (local)**: set `ATTENDANCE_LLM_PROVIDER=ollama`, `OLLAMA_MODEL`, run `ollama serve`.
    - **Failure / missing config**: returns a safe default comment (`source: fallback`).
    """
    prompt = _build_teacher_comment_prompt(payload, include_class_context=False)
    if _USE_OLLAMA_FOR_ATTENDANCE_LLM:
        if not OLLAMA_MODEL:
            comment = _default_teacher_comment(payload)
            return {
                "comment": comment,
                "text": comment,
                "source": "fallback",
                "usesApi": False,
                "apiDebug": {
                    "reason": "no_ollama_model",
                    "message": "OLLAMA_MODEL is not set.",
                    "hint": "Set OLLAMA_MODEL (e.g. qwen2.5:1.5b) and ensure Ollama is running.",
                },
            }
        try:
            comment = _call_ollama_text(prompt)
            return {
                "comment": comment,
                "text": comment,
                "source": "ollama",
                "usesApi": True,
                "apiDebug": None,
                "model": OLLAMA_MODEL,
            }
        except Exception as e:
            comment = _default_teacher_comment(payload)
            return {
                "comment": comment,
                "text": comment,
                "source": "fallback",
                "usesApi": False,
                "apiDebug": {
                    "reason": "api_error",
                    "errorType": type(e).__name__,
                    "message": str(e),
                    "model": OLLAMA_MODEL,
                },
            }

    if not GEMINI_API_KEY:
        comment = _default_teacher_comment(payload)
        return {
            "comment": comment,
            "text": comment,
            "source": "fallback",
            "usesApi": False,
            "apiDebug": {
                "reason": "no_api_key",
                "message": "GEMINI_API_KEY and GOOGLE_API_KEY are not set in the server environment.",
                "hint": "Set GEMINI_API_KEY (or GOOGLE_API_KEY) on the backend to use the Gemini API.",
            },
        }
    try:
        comment = _call_gemini_text(prompt)
        return {
            "comment": comment,
            "text": comment,
            "source": "gemini",
            "usesApi": True,
            "apiDebug": None,
            "model": GEMINI_MODEL,
        }
    except Exception as e:
        comment = _default_teacher_comment(payload)
        return {
            "comment": comment,
            "text": comment,
            "source": "fallback",
            "usesApi": False,
            "apiDebug": {
                "reason": "api_error",
                "errorType": type(e).__name__,
                "message": str(e),
                "model": GEMINI_MODEL,
            },
        }


@app.post("/analytics/attendance_email_body")
async def attendance_email_body(payload: TeacherCommentRequest = Body(...)):
    """
    Full attendance-report email body (plain text) for preview/edit in the app.

    Does not include the greeting line: send_attendance_report_email prepends
    Dear {name}, per recipient (recipientNames, student email, or local part of address).
    Stats are one fixed paragraph; motivation from Gemini or Ollama (or hardcoded fallback).
    """
    motivation, mot_uses_api, mot_debug = await asyncio.to_thread(
        _motivation_paragraph_for_attendance_email,
        student_name=payload.studentName,
        present_days=payload.presentDays,
        absent_days=payload.absentDays,
        late_days=payload.lateDays,
        attendance_percent=payload.attendancePercent,
        period_label=payload.periodLabel,
    )
    text = _attendance_report_email_core_from_teacher_request(
        payload, has_pdf_attachment=True, motivation_paragraph=motivation
    )
    _ms, _mod = _motivation_llm_source_and_model(mot_uses_api)
    return {
        "comment": text,
        "text": text,
        "source": "template+motivation",
        "statsSource": "hardcoded",
        "motivationUsesApi": mot_uses_api,
        "motivationSource": _ms,
        "motivationDebug": mot_debug,
        "model": _mod,
    }


# =========================
# 1) Register Student
# =========================
@app.post("/register")
async def register_student(
    student_id: str = Form(...),
    name: str = Form(...),
    images: List[UploadFile] = File(...)
):
    """
    Send 10-30 face images for ONE student.
    We will:
    - save student meta
    - extract embedding per image
    - store embeddings in local DB
    """
    db.upsert_student(student_id, name)

    added = 0
    skipped_no_face = 0
    for f in images:
        b = await f.read()
        img = _decode_image(b)
        if img is None:
            continue

        emb, info = _extract_embedding_from_image(img)
        if emb is None:
            skipped_no_face += 1
            continue

        db.add_embedding(student_id, emb)
        added += 1

    return {
        "student_id": student_id,
        "name": name,
        "embeddings_added": added,
        "skipped_no_face": skipped_no_face
    }


# =========================
# 1b) Register User via Videos
# =========================
@app.post("/register_videos")
async def register_videos(
    user_id: str = Form(...),
    name: str = Form(...),
    videos: List[UploadFile] = File(...),
):
    """
    Register a user using multiple short video clips.
    The server samples frames across clips to capture different angles/lighting,
    extracts embeddings, and stores them in the same local FaceDB.

    Multipart:
      - text fields: user_id, name
      - files field: videos (multiple)
    """
    db.upsert_student(user_id, name)

    total_embeddings = 0
    per_video = []
    skipped_decode = 0

    for v in videos:
        b = await v.read()
        if not b:
            skipped_decode += 1
            per_video.append({"filename": v.filename, "embeddings_added": 0, "reason": "empty_file"})
            continue

        embs = _extract_embeddings_from_video_bytes(
            b,
            max_frames=40,
            sample_every_sec=0.6,
            min_det_conf=0.50,
        )

        for emb in embs:
            db.add_embedding(user_id, emb)

        total_embeddings += len(embs)
        per_video.append({"filename": v.filename, "embeddings_added": len(embs)})

    return {
        "user_id": user_id,
        "name": name,
        "videos_received": len(videos),
        "embeddings_added": total_embeddings,
        "skipped_decode": skipped_decode,
        "per_video": per_video,
        "note": "For best results, upload multiple 5-15s clips with different angles and lighting.",
    }


# =========================
# 2) Recognize (live)
# =========================
@app.post("/recognize")
async def recognize(image: UploadFile = File(...)):
    b = await image.read()
    img = _decode_image(b)
    if img is None:
        return {
            "name": "Unknown",
            "student_id": None,
            "score": 0.0,
            "bbox": None,
            "faces": [],
            "reason": "decode_failed",
        }

    t0 = time.perf_counter()

    t_det0 = time.perf_counter()
    all_dets = _detect_all_faces(img)
    t_det = (time.perf_counter() - t_det0) * 1000.0

    if not all_dets:
        total = (time.perf_counter() - t0) * 1000.0
        return {
            "name": "Unknown",
            "student_id": None,
            "score": 0.0,
            "bbox": None,
            "faces": [],
            "reason": "no_face",
            "time_ms": {"total": total, "det": t_det, "emb": 0.0, "match": 0.0},
        }

    # Highest detector confidence first — top-level fields mirror this primary face (Flutter compat).
    all_dets = sorted(all_dets, key=lambda d: d[4], reverse=True)

    face_results, t_emb, t_match = _recognize_each_face_detection(
        img, all_dets, collect_timings=True
    )
    primary = face_results[0]
    total = (time.perf_counter() - t0) * 1000.0

    return {
        "student_id": primary["student_id"],
        "name": primary["name"],
        "score": float(primary["score"]),
        "bbox": primary["bbox"],
        "det_conf": float(primary["det_conf"]),
        "faces": face_results,
        "face_count": len(face_results),
        "threshold": REC_THRESHOLD,
        "time_ms": {"det": t_det, "emb": t_emb, "match": t_match, "total": total},
    }


# =========================
# 5) Detect faces (live preview) — returns ALL faces with name/Unknown labels
# =========================
@app.post("/detect_faces")
async def detect_faces(image: UploadFile = File(...)):
    """
    Designed for live camera preview.
    Detects ALL faces in the frame, runs recognition on each, and returns
    a list of face objects with bbox + label (name or 'Unknown').
    Use this endpoint for drawing bounding boxes on the camera feed.
    """
    b = await image.read()
    img = _decode_image(b)
    if img is None:
        return {"faces": [], "reason": "decode_failed"}

    all_dets = _detect_all_faces(img)
    if not all_dets:
        return {"faces": [], "reason": "no_face"}

    all_dets = sorted(all_dets, key=lambda d: d[4], reverse=True)
    results, _, _ = _recognize_each_face_detection(img, all_dets, collect_timings=False)
    return {"faces": results}


# =========================
# 3) Benchmark latency (N runs)
# =========================
@app.post("/benchmark_latency")
async def benchmark_latency(image: UploadFile = File(...), runs: int = Form(30)):
    """
    Upload ONE image and we run detect+embed+match multiple times
    to get stable latency stats (mean/p95).
    """
    b = await image.read()
    img = _decode_image(b)
    if img is None:
        return {"error": "decode_failed"}

    # Ensures YOLO + ONNX are loaded before benchmark warmup
    _ensure_face_models_loaded()

    # Warmup a bit
    for _ in range(3):
        _ = yolo(img, verbose=False)[0]

    det_times = []
    emb_times = []
    match_times = []
    total_times = []

    for _ in range(max(1, runs)):
        t0 = time.perf_counter()

        td0 = time.perf_counter()
        det = _detect_best_face(img)
        td = (time.perf_counter() - td0) * 1000.0

        if det is None:
            continue

        x1, y1, x2, y2, conf = det
        face = img[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
        if face.size == 0:
            continue
        face = cv2.resize(face, FACE_SIZE)

        te0 = time.perf_counter()
        emb = _embed_face(face)
        te = (time.perf_counter() - te0) * 1000.0

        tm0 = time.perf_counter()
        _ = db.recognize(emb, threshold=REC_THRESHOLD)
        tm = (time.perf_counter() - tm0) * 1000.0

        tt = (time.perf_counter() - t0) * 1000.0

        det_times.append(td)
        emb_times.append(te)
        match_times.append(tm)
        total_times.append(tt)

    def stats(x):
        if len(x) == 0:
            return {"n": 0}
        arr = np.array(x, dtype=np.float32)
        return {
            "n": int(arr.size),
            "mean": float(arr.mean()),
            "p50": float(np.percentile(arr, 50)),
            "p95": float(np.percentile(arr, 95)),
            "min": float(arr.min()),
            "max": float(arr.max()),
        }

    return {
        "det_ms": stats(det_times),
        "emb_ms": stats(emb_times),
        "match_ms": stats(match_times),
        "total_ms": stats(total_times),
        "note": "All times are milliseconds. Run on same machine/network for fair comparison."
    }


# =========================
# 4) Accuracy evaluation (folder upload alternative)
# =========================
@app.post("/evaluate_accuracy")
async def evaluate_accuracy(
    threshold: float = Form(0.55),
):
    """
    Simple offline evaluation based on a local test folder:
      FYP/data/test_faces/<student_id>/*.jpg
    Returns accuracy + confusion-ish counts.
    """
    test_root = PROJECT_ROOT / "data" / "test_faces"
    if not test_root.exists():
        return {"error": f"Missing test folder: {test_root}. Create data/test_faces/<id>/*.jpg"}

    total = 0
    correct = 0
    unknown = 0

    # per-student stats
    per = {}

    for sid_dir in sorted([p for p in test_root.iterdir() if p.is_dir()]):
        sid = sid_dir.name
        per.setdefault(sid, {"total": 0, "correct": 0, "unknown": 0})

        for img_path in sid_dir.glob("*.jpg"):
            img = cv2.imread(str(img_path))
            if img is None:
                continue

            emb, _info = _extract_embedding_from_image(img)
            if emb is None:
                continue

            pred_sid, pred_name, pred_score = db.recognize(emb, threshold=threshold)

            total += 1
            per[sid]["total"] += 1

            if pred_sid is None:
                unknown += 1
                per[sid]["unknown"] += 1
            elif pred_sid == sid:
                correct += 1
                per[sid]["correct"] += 1

    acc = (correct / total) if total > 0 else 0.0

    return {
        "threshold": float(threshold),
        "total_tests": total,
        "correct": correct,
        "unknown": unknown,
        "accuracy": acc,
        "per_student": per
    }


@app.post("/confirm_recognition")
async def confirm_recognition(
    student_id: str = Form(...),
    image: UploadFile = File(...)
):
    """
    Called by Flutter when a recognition is CONFIRMED correct by teacher/admin.
    Extracts the embedding from this new angle/lighting and adds it to the student's profile.
    """
    b = await image.read()
    img = _decode_image(b)
    emb, info = _extract_embedding_from_image(img)
    if emb is None:
        return {"success": False, "reason": "no_face"}
    
    db.add_embedding(student_id, emb)  # FaceDB already has this method!
    return {"success": True, "embeddings_total": len(db.all_embeddings[student_id])}
import smtplib
import ssl
from email.message import EmailMessage

# -------------------------
# Email config (env vars)
# -------------------------
SMTP_HOST = os.getenv("SMTP_HOST", "smtp.gmail.com")
SMTP_PORT = int(os.getenv("SMTP_PORT", "587"))
SMTP_USER = os.getenv("SMTP_USER", "")          # sender email
SMTP_PASS = os.getenv("SMTP_PASS", "")          # app password / smtp password
SMTP_FROM = os.getenv("SMTP_FROM", SMTP_USER)   # from address
# Default under typical mobile HTTP timeouts (~30s) so the API returns 502 JSON instead of the client timing out first.
SMTP_TIMEOUT = int(os.getenv("SMTP_TIMEOUT", "60"))


def _smtp_use_implicit_ssl() -> bool:
    """
    Port 465 expects TLS immediately (SMTP_SSL). Port 587 uses plain connect + STARTTLS.
    Set SMTP_USE_SSL=1 / 0 to override auto (465 -> SSL).
    """
    v = os.getenv("SMTP_USE_SSL", "").strip().lower()
    if v in ("1", "true", "yes"):
        return True
    if v in ("0", "false", "no"):
        return False
    return SMTP_PORT == 465


def _raise_http_for_email_result(result: Dict[str, Any]) -> None:
    if result.get("sent"):
        return
    reason = result.get("reason", "unknown")
    if reason == "no_recipients":
        raise HTTPException(status_code=400, detail=result.get("detail", "No recipient addresses"))
    if reason == "not_configured":
        raise HTTPException(
            status_code=503,
            detail=result.get("detail", "SMTP_USER/SMTP_PASS not configured"),
        )
    raise HTTPException(
        status_code=502,
        detail={
            "error": "smtp_delivery_failed",
            "message": result.get("detail"),
            "error_type": result.get("error_type"),
            "hint": result.get("hint"),
        },
    )


class StudentAbsenceReportPdf(BaseModel):
    """Attendance performance PDF for one student (generated in Flutter, sent as base64)."""

    studentId: str
    pdfBase64: str
    pdfFileName: Optional[str] = None


class ManualFlaggedStudent(BaseModel):
    """Bypass Firestore scan when project read quota is exhausted (testing / emergency)."""

    studentId: str
    classId: Optional[str] = None
    studentName: Optional[str] = None
    absentDays: Optional[List[str]] = None


class ConsecutiveAbsenceScanRequest(BaseModel):
    """
    Scan Firestore for ``Absent`` on the last N **consecutive school weekdays** (Mon–Fri;
    weekends skipped; Fri → Mon counts as consecutive). Default N=3.

    Two-step flow with Flutter:
      1. ``prepareOnly: true`` → returns ``flagged`` / ``pendingStudentReports`` (no email).
      2. App builds one PDF per student, then POST again with ``studentReports`` filled.

    Sends **one teacher email per flagged student** (not one email per class), each with that
    student's PDF and a button linking to notify **that student's parent only**.
    """

    dryRun: bool = False
    prepareOnly: bool = False
    teacherEmailsByClassId: Optional[Dict[str, List[str]]] = None
    endDate: Optional[str] = None  # YYYY-MM-DD (defaults to server local today)
    studentReports: Optional[List[StudentAbsenceReportPdf]] = None
    sendWithoutPdf: bool = False
    manualFlagged: Optional[List[ManualFlaggedStudent]] = None


def _absence_scan_require_secret(x_absence_scan_secret: Optional[str]) -> None:
    if not ABSENCE_SCAN_SECRET:
        return
    if (x_absence_scan_secret or "").strip() != ABSENCE_SCAN_SECRET:
        raise HTTPException(status_code=403, detail="invalid absence scan secret")


def _parse_iso_date_or_today(s: Optional[str]) -> date:
    if not s or not str(s).strip():
        return date.today()
    return date.fromisoformat(str(s).strip())


def _last_k_weekdays_on_or_before(end: date, k: int, *, max_walk: int = 45) -> List[date]:
    """Most recent k Monday–Friday dates <= end, newest first (calendar walk-back, not a streak)."""
    out: List[date] = []
    d = end
    steps = 0
    while len(out) < k and steps < max_walk:
        if d.weekday() < 5:
            out.append(d)
        d -= timedelta(days=1)
        steps += 1
    return out


def _weekdays_between(start: date, end: date) -> List[date]:
    """Monday–Friday dates inclusive, chronological."""
    out: List[date] = []
    d = start
    while d <= end:
        if d.weekday() < 5:
            out.append(d)
        d += timedelta(days=1)
    return out


def _is_consecutive_school_day(prev: date, nxt: date) -> bool:
    """True when ``nxt`` is the school day immediately after ``prev`` (Fri → Mon allowed)."""
    if prev.weekday() == 4 and nxt.weekday() == 0:
        return (nxt - prev).days == 3
    return (nxt - prev).days == 1


def _status_is_absent(raw: str) -> bool:
    """Only explicit ``Absent`` counts (not Present/Late/Pending)."""
    return (raw or "").strip().lower() == "absent"


def _teacher_emails_from_class_data(data: Dict[str, Any]) -> List[str]:
    raw = data.get("teacherEmails") or data.get("teacher_emails")
    if isinstance(raw, list):
        return [str(x).strip() for x in raw if str(x).strip()]
    if isinstance(raw, str) and raw.strip():
        return [raw.strip()]
    one = data.get("teacherEmail") or data.get("teacher_email")
    if one:
        return [str(one).strip()]
    return []


def _dedupe_emails(values: List[str]) -> List[str]:
    out: List[str] = []
    seen: set[str] = set()
    for e in values:
        em = str(e or "").strip()
        if not em:
            continue
        lo = em.lower()
        if lo in seen:
            continue
        seen.add(lo)
        out.append(em)
    return out


def _firestore_where(query_or_coll: Any, field: str, op: str, value: Any) -> Any:
    """Firestore query filter using ``FieldFilter`` (avoids positional-arg deprecation warnings)."""
    from google.cloud.firestore_v1.base_query import FieldFilter

    return query_or_coll.where(filter=FieldFilter(field, op, value))


def _previous_school_day(d: date) -> date:
    """Previous Mon–Fri date strictly before ``d`` (Fri → Thu, Mon → Fri)."""
    prev = d - timedelta(days=1)
    while prev.weekday() >= 5:
        prev -= timedelta(days=1)
    return prev


def _absence_scan_school_weekdays(end: date, k: int) -> List[date]:
    """
    ``k`` consecutive school weekdays ending on the most recent Mon–Fri on or before ``end``,
    oldest → newest. Weekends are excluded from the streak (Fri → Mon is consecutive).
    """
    if k < 1:
        return []
    anchor = end
    while anchor.weekday() >= 5:
        anchor -= timedelta(days=1)
    days_rev = [anchor]
    d = anchor
    while len(days_rev) < k:
        d = _previous_school_day(d)
        days_rev.append(d)
    days_rev.reverse()
    return days_rev


def _absence_scan_cache_key(day_keys: List[str]) -> str:
    return f"{FS_ATTENDANCE_COLLECTION}:{'|'.join(day_keys)}"


def _read_absence_scan_disk_cache(day_keys: List[str]) -> Optional[Dict[str, Dict[str, Any]]]:
    if not CONSECUTIVE_ABSENCE_SCAN_DISK_CACHE or not ABSENCE_SCAN_DISK_CACHE_PATH.is_file():
        return None
    try:
        raw = json.loads(ABSENCE_SCAN_DISK_CACHE_PATH.read_text(encoding="utf-8"))
        if raw.get("dayKeys") != day_keys:
            return None
        grouped = raw.get("grouped")
        return grouped if isinstance(grouped, dict) else None
    except Exception:
        return None


def _write_absence_scan_disk_cache(day_keys: List[str], grouped: Dict[str, Dict[str, Any]]) -> None:
    if not CONSECUTIVE_ABSENCE_SCAN_DISK_CACHE:
        return
    try:
        ABSENCE_SCAN_DISK_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "dayKeys": day_keys,
            "savedAt": time.time(),
            "grouped": grouped,
        }
        tmp = ABSENCE_SCAN_DISK_CACHE_PATH.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        tmp.replace(ABSENCE_SCAN_DISK_CACHE_PATH)
    except Exception as e:
        _ABSENCE_SCAN_LOG.warning("absence_scan_disk_cache_write_failed: %s", e)


def _load_attendance_for_dates_grouped(fs: Any, dates: List[date]) -> Dict[str, Dict[str, Any]]:
    """Load attendance for exact calendar dates only (minimal Firestore reads)."""
    from google.api_core import exceptions as gcp_exceptions

    day_keys = [d.isoformat() for d in dates]
    if not day_keys:
        return {}

    by_student: Dict[str, Dict[str, Any]] = {}
    coll = fs.collection(FS_ATTENDANCE_COLLECTION)
    last_quota: Optional[Exception] = None

    for attempt in range(CONSECUTIVE_ABSENCE_FIRESTORE_RETRIES):
        by_student.clear()
        try:
            for day_key in day_keys:
                query = _firestore_where(coll, FS_LOG_DAY_KEY_FIELD, "==", day_key)
                query = query.select(
                    [
                        FS_LOG_STUDENT_ID_FIELD,
                        FS_LOG_DAY_KEY_FIELD,
                        FS_LOG_STATUS_FIELD,
                        FS_LOG_CLASS_ID_FIELD,
                    ]
                )
                for snap in query.stream():
                    row = snap.to_dict() or {}
                    sid = str(row.get(FS_LOG_STUDENT_ID_FIELD) or "").strip()
                    if not sid:
                        continue
                    dk = str(row.get(FS_LOG_DAY_KEY_FIELD) or "").strip()
                    if not dk:
                        continue
                    st = str(row.get(FS_LOG_STATUS_FIELD) or "").strip()
                    cid = str(row.get(FS_LOG_CLASS_ID_FIELD) or "").strip()
                    ent = by_student.setdefault(sid, {"by_day": {}, "class_id": ""})
                    ent["by_day"][dk] = st
                    if cid:
                        ent["class_id"] = cid
                if attempt + 1 < CONSECUTIVE_ABSENCE_FIRESTORE_RETRIES:
                    time.sleep(0.25)
            _write_absence_scan_disk_cache(day_keys, by_student)
            return by_student
        except gcp_exceptions.ResourceExhausted as e:
            last_quota = e
            wait_s = min(2**attempt, 30)
            _ABSENCE_SCAN_LOG.warning(
                "firestore_quota attempt=%s/%s wait=%ss days=%s",
                attempt + 1,
                CONSECUTIVE_ABSENCE_FIRESTORE_RETRIES,
                wait_s,
                day_keys,
            )
            if attempt + 1 < CONSECUTIVE_ABSENCE_FIRESTORE_RETRIES:
                time.sleep(wait_s)

    if last_quota is not None:
        if CONSECUTIVE_ABSENCE_STALE_DISK_ON_QUOTA:
            stale = _read_absence_scan_disk_cache(day_keys)
            if stale is not None:
                _ABSENCE_SCAN_LOG.warning(
                    "firestore_quota_using_stale_disk_cache days=%s", day_keys
                )
                return stale
        raise FirestoreQuotaExceededError(str(last_quota)) from last_quota
    return by_student


def _load_attendance_for_dates_grouped_cached(
    fs: Any, dates: List[date],
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
    day_keys = [d.isoformat() for d in dates]
    meta: Dict[str, Any] = {"scanSource": "firestore"}
    if CONSECUTIVE_ABSENCE_SCAN_CACHE_SEC > 0:
        key = _absence_scan_cache_key(day_keys)
        now = time.time()
        hit = _ABSENCE_SCAN_GROUPED_CACHE.get(key)
        if hit and (now - hit[0]) < CONSECUTIVE_ABSENCE_SCAN_CACHE_SEC:
            meta["scanSource"] = "memory_cache"
            return hit[1], meta
    data = _load_attendance_for_dates_grouped(fs, dates)
    if CONSECUTIVE_ABSENCE_SCAN_CACHE_SEC > 0:
        _ABSENCE_SCAN_GROUPED_CACHE[_absence_scan_cache_key(day_keys)] = (time.time(), data)
    return data, meta


def _flagged_from_manual_payload(
    manual: List[ManualFlaggedStudent], *, scan_days: List[date]
) -> List[Dict[str, Any]]:
    default_days = [d.isoformat() for d in scan_days]
    out: List[Dict[str, Any]] = []
    for item in manual:
        sid = str(item.studentId or "").strip()
        if not sid:
            continue
        days = [str(x).strip() for x in (item.absentDays or default_days) if str(x).strip()]
        cid = str(item.classId or "").strip() or None
        nm = str(item.studentName or "").strip() or sid
        out.append(
            {
                "studentId": sid,
                "studentName": nm,
                "classId": cid,
                "absentWeekdaysChronological": days,
            }
        )
    return out


def _student_absent_on_all_scan_days(
    by_day: Dict[str, str], *, scan_days: List[date]
) -> Optional[List[str]]:
    """Flag when the student has ``Absent`` on every school weekday in ``scan_days`` (needs a log each day)."""
    if not scan_days:
        return None
    keys = [d.isoformat() for d in scan_days]
    if all(ky in by_day and _status_is_absent(by_day[ky]) for ky in keys):
        return keys
    return None


def _resolve_teacher_emails_for_class(
    fs: Any,
    class_id: str,
    override: Optional[Dict[str, List[str]]],
) -> List[str]:
    def _teacher_email_from_user_data(data: Dict[str, Any]) -> Optional[str]:
        role = str(data.get("role") or "").strip().lower()
        if role and role != "teacher":
            return None
        em = data.get("email") or data.get("Email") or data.get("teacherEmail")
        em_s = str(em or "").strip()
        return em_s or None

    def _teacher_emails_from_users_collection() -> List[str]:
        candidates: List[str] = []
        coll = fs.collection(FS_USERS_COLLECTION)
        for class_field in ("class", "classId", "ClassID", "className", "ClassName"):
            try:
                snaps = _firestore_where(coll, class_field, "==", class_id).stream()
            except Exception:
                continue
            for snap in snaps:
                em = _teacher_email_from_user_data(snap.to_dict() or {})
                if em:
                    candidates.append(em)
        return _dedupe_emails(candidates)

    if override and class_id in override:
        return _dedupe_emails([str(x).strip() for x in override[class_id] if str(x).strip()])
    doc = fs.collection(FS_CLASSES_COLLECTION).document(class_id).get()
    from_class_doc = _teacher_emails_from_class_data(doc.to_dict() or {}) if doc.exists else []
    if from_class_doc:
        return _dedupe_emails(from_class_doc)
    return _teacher_emails_from_users_collection()


def _firestore_student_display_name(fs: Any, student_id: str) -> str:
    sid = str(student_id or "").strip()
    if not sid:
        return student_id

    def _pick_name(data: Dict[str, Any]) -> str:
        for key in (
            "name",
            "Name",
            "studentName",
            "student_name",
            "fullName",
            "displayName",
            "username",
        ):
            v = str((data or {}).get(key) or "").strip()
            if v:
                return v
        return ""

    # Preferred lookup: students collection by document id.
    doc = fs.collection(FS_STUDENTS_COLLECTION).document(sid).get()
    if doc.exists:
        nm = _pick_name(doc.to_dict() or {})
        if nm:
            return nm

    # Fallback 1: users collection by document id (common in this project).
    try:
        udoc = fs.collection(FS_USERS_COLLECTION).document(sid).get()
        if udoc.exists:
            nm = _pick_name(udoc.to_dict() or {})
            if nm:
                return nm
    except Exception:
        pass

    # Fallback 2: query users collection by student-id style fields.
    for id_field in ("studentId", "StudentID", "user_id", "userId", "id"):
        try:
            snaps = _firestore_where(
                fs.collection(FS_USERS_COLLECTION), id_field, "==", sid
            ).stream()
        except Exception:
            continue
        for snap in snaps:
            nm = _pick_name(snap.to_dict() or {})
            if nm:
                return nm

    return sid


def _firestore_class_display_name(fs: Any, class_id: str) -> str:
    doc = fs.collection(FS_CLASSES_COLLECTION).document(class_id).get()
    if doc.exists:
        data = doc.to_dict() or {}
        return (
            str(data.get("name") or data.get("Name") or data.get("className") or class_id).strip()
            or class_id
        )
    return class_id


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _b64url_decode(s: str) -> bytes:
    pad = "=" * (-len(s) % 4)
    return base64.urlsafe_b64decode(s + pad)


def _parent_followup_hmac_secret() -> str:
    if PARENT_FOLLOWUP_LINK_SECRET:
        return PARENT_FOLLOWUP_LINK_SECRET
    if ABSENCE_SCAN_SECRET:
        return ABSENCE_SCAN_SECRET
    return ""


def _encode_parent_followup_token(payload: dict) -> str:
    secret = _parent_followup_hmac_secret()
    if not secret:
        raise ValueError("missing_parent_followup_hmac_secret")
    body = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    sig = hmac.new(secret.encode("utf-8"), body, hashlib.sha256).digest()
    return _b64url_encode(body) + "." + _b64url_encode(sig)


def _decode_parent_followup_token(token: str) -> dict:
    secret = _parent_followup_hmac_secret()
    if not secret:
        raise HTTPException(status_code=503, detail="parent_followup_tokens_not_configured")
    try:
        parts = token.strip().split(".")
        if len(parts) != 2:
            raise ValueError("bad_format")
        body = _b64url_decode(parts[0])
        sig = _b64url_decode(parts[1])
    except Exception as exc:
        raise HTTPException(status_code=400, detail="invalid_token_encoding") from exc
    exp_sig = hmac.new(secret.encode("utf-8"), body, hashlib.sha256).digest()
    if not hmac.compare_digest(sig, exp_sig):
        raise HTTPException(status_code=400, detail="invalid_token_signature")
    try:
        data = json.loads(body.decode("utf-8"))
    except Exception as exc:
        raise HTTPException(status_code=400, detail="invalid_token_payload") from exc
    if data.get("v") != 1:
        raise HTTPException(status_code=400, detail="unsupported_token_version")
    iat = int(data.get("iat") or 0)
    if iat <= 0 or time.time() - iat > PARENT_FOLLOWUP_TOKEN_MAX_AGE_SEC:
        raise HTTPException(status_code=400, detail="token_expired")
    return data


def _parent_emails_from_student_data(data: Dict[str, Any]) -> List[str]:
    raw = (
        data.get("parentEmails")
        or data.get("parent_emails")
        or data.get("guardianEmails")
        or data.get("guardian_emails")
    )
    out: List[str] = []
    if isinstance(raw, list):
        out.extend(str(x).strip() for x in raw if str(x).strip())
    elif isinstance(raw, str) and raw.strip():
        out.append(raw.strip())
    one = (
        data.get("parentEmail")
        or data.get("parent_email")
        or data.get("guardianEmail")
        or data.get("guardian_email")
    )
    if one:
        out.append(str(one).strip())
    return _dedupe_emails(out)


def _parent_email_from_user_data(data: Dict[str, Any]) -> Optional[str]:
    """Email from a USER doc when ``role`` is parent/guardian (or role omitted on parent-only rows)."""
    role = str(data.get("role") or data.get("Role") or "").strip().lower()
    if role and role not in ("parent", "guardian"):
        return None
    em = data.get("email") or data.get("Email")
    em_s = str(em or "").strip()
    return em_s or None


def _parent_emails_from_users_linked_to_student(fs: Any, student_id: str) -> List[str]:
    """
    Parents/guardians in ``USER`` (or ``FIRESTORE_USERS_COLLECTION``) with ``studentId`` (etc.)
    pointing at the student document id — matches the Flutter parent profile layout.
    """
    sid = str(student_id or "").strip()
    if not sid:
        return []
    out: List[str] = []
    coll = fs.collection(FS_USERS_COLLECTION)
    for link_field in (
        "studentId",
        "StudentID",
        "student_id",
        "StudentId",
        "childId",
        "ChildID",
    ):
        try:
            snaps = _firestore_where(coll, link_field, "==", sid).stream()
        except Exception:
            continue
        for snap in snaps:
            em = _parent_email_from_user_data(snap.to_dict() or {})
            if em:
                out.append(em)
    return _dedupe_emails(out)


def _firestore_parent_emails_for_student(fs: Any, student_id: str) -> List[str]:
    sid = str(student_id or "").strip()
    if not sid:
        return []

    out: List[str] = []

    # Embedded parent fields on the student profile doc (if present).
    doc = fs.collection(FS_STUDENTS_COLLECTION).document(sid).get()
    if doc.exists:
        out.extend(_parent_emails_from_student_data(doc.to_dict() or {}))

    # Parent USER docs: role=parent + studentId == student document id.
    out.extend(_parent_emails_from_users_linked_to_student(fs, sid))

    return _dedupe_emails(out)


def _parent_followup_default_email_fields(data: dict) -> Tuple[str, str]:
    cname = str(data.get("className") or data.get("classId") or "your class").strip()
    end_d = str(data.get("endDate") or "").strip()
    k = int(data.get("k") or CONSECUTIVE_ABSENCE_WEEKDAYS)
    students = [s for s in (data.get("students") or []) if isinstance(s, dict)]
    if len(students) == 1:
        s = students[0]
        dk = ", ".join(str(x) for x in (s.get("dates") or []) if x)
        nm = str(s.get("name") or "").strip() or str(s.get("id") or "").strip() or "your child"
        subject = f"Attendance notice — {nm} ({cname})"
        body = (
            "Dear Parent/Guardian,\n\n"
            f"We are writing regarding {nm}'s attendance in class {cname}. "
            f"{nm} was marked absent on each of the last {k} consecutive school weekdays "
            f"(through {end_d}). Absent dates: {dk}.\n\n"
            "Please contact us if you have questions or if there are circumstances we should know.\n\n"
            "Sincerely,\nYour school"
        )
        return subject, body

    lines_students: List[str] = []
    for s in students:
        dk = ", ".join(str(x) for x in (s.get("dates") or []) if x)
        nm = str(s.get("name") or "").strip() or str(s.get("id") or "").strip()
        label = nm or "Student"
        lines_students.append(f"- {label} — absent dates: {dk}")
    subject = f"Attendance notice — {cname}"
    body = (
        "Dear Parent/Guardian,\n\n"
        f"We are writing regarding attendance for class {cname}. "
        f"The following student(s) were marked absent on each of the last {k} school weekdays "
        f"(through {end_d}).\n\n"
        + ("\n".join(lines_students) if lines_students else "(no students listed)")
        + "\n\n"
        "Please contact us if you have questions or if there are circumstances we should know.\n\n"
        "Sincerely,\nYour school"
    )
    return subject, body


def _html_teacher_parent_followup_block(lines_core: List[str], follow_link: str) -> str:
    inner = html.escape("\n".join(lines_core))
    href = html.escape(follow_link, quote=True)
    return (
        '<div style="font-family:system-ui,sans-serif;line-height:1.5;color:#111;font-size:15px;">'
        f'<pre style="white-space:pre-wrap;font-family:inherit;margin:0 0 20px;">{inner}</pre>'
        "<p style=\"margin:0 0 12px;\">Review your choices in the browser: pick which students "
        "to include and edit the email before it is sent to parents.</p>"
        f'<p style="margin:20px 0;"><a href="{href}" '
        'style="display:inline-block;padding:12px 22px;background:#1d4ed8;color:#ffffff;'
        'text-decoration:none;border-radius:10px;font-family:system-ui,-apple-system,sans-serif;font-size:15px;">'
        "Review &amp; send to parents</a></p>"
        '<p style="font-size:13px;color:#444;margin:0;">If the button does not work, copy this link:<br/>'
        f'<span style="word-break:break-all;">{html.escape(follow_link)}</span></p>'
        "</div>"
    )


def _html_teacher_notify_parent_button(
    *,
    follow_link: str,
    student_name: str,
    button_label: str = "Send email to parent",
) -> str:
    href = html.escape(follow_link, quote=True)
    nm = html.escape(student_name)
    return (
        '<div style="font-family:system-ui,sans-serif;line-height:1.5;color:#111;font-size:15px;">'
        f"<p style=\"margin:0 0 12px;\">Optional: notify the parent/guardian for <strong>{nm}</strong> "
        "from your browser (edit the message before sending).</p>"
        f'<p style="margin:20px 0;"><a href="{href}" '
        'style="display:inline-block;padding:12px 22px;background:#1d4ed8;color:#ffffff;'
        'text-decoration:none;border-radius:10px;font-family:system-ui,-apple-system,sans-serif;font-size:15px;">'
        f"{html.escape(button_label)}</a></p>"
        '<p style="font-size:13px;color:#444;margin:0;">If the button does not work, copy this link:<br/>'
        f'<span style="word-break:break-all;">{html.escape(follow_link)}</span></p>'
        "</div>"
    )


def _pdf_attachments_by_student_id(
    reports: Optional[List[StudentAbsenceReportPdf]],
) -> Dict[str, Tuple[bytes, str]]:
    out: Dict[str, Tuple[bytes, str]] = {}
    if not reports:
        return out
    for item in reports:
        sid = str(item.studentId or "").strip()
        if not sid:
            continue
        pdf_bytes = _decode_optional_pdf_attachment(item.pdfBase64)
        if pdf_bytes is None:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid or empty pdfBase64 for studentId={sid}",
            )
        fname = (
            str(item.pdfFileName).strip()
            if item.pdfFileName and str(item.pdfFileName).strip()
            else f"Attendance_Report_{sid[:12]}.pdf"
        )
        out[sid] = (pdf_bytes, fname)
    return out


def _teacher_single_student_absence_plain_body(
    *,
    student_name: str,
    student_id: str,
    class_name: str,
    class_id: str,
    absent_dates: List[str],
    k: int,
    end_d: date,
    follow_link: Optional[str],
    has_pdf: bool,
) -> str:
    dk = ", ".join(absent_dates)
    lines = [
        "Consecutive absence alert",
        "",
        f"Student: {student_name} (ID: {student_id})",
        f"Class: {class_name} ({class_id})",
        "",
        f"This student was marked Absent on {k} consecutive school weekdays "
        f"(most recent qualifying streak on or before {end_d.isoformat()}).",
        f"Absent dates: {dk}",
        "",
    ]
    if has_pdf:
        lines.append(
            "The attendance performance report PDF for this student is attached."
        )
        lines.append("")
    if follow_link:
        lines.extend(
            [
                "To email this student's parent/guardian, open:",
                follow_link,
                "",
            ]
        )
    lines.extend(
        [
            "Please verify records and follow up if needed.",
            "",
            "Regards,",
            "AttendTrack",
        ]
    )
    return "\n".join(lines)


def _parent_followup_link_for_one_student(
    *,
    class_id: str,
    class_name: str,
    end_d: date,
    k: int,
    student_id: str,
    student_name: str,
    absent_dates: List[str],
) -> Optional[str]:
    if not PUBLIC_NOTIFICATION_BASE_URL or not _parent_followup_hmac_secret():
        return None
    try:
        tok_payload = {
            "v": 1,
            "iat": int(time.time()),
            "classId": class_id,
            "className": class_name,
            "endDate": end_d.isoformat(),
            "k": k,
            "students": [
                {
                    "id": student_id,
                    "name": student_name,
                    "dates": absent_dates,
                }
            ],
        }
        tok = _encode_parent_followup_token(tok_payload)
        return (
            f"{PUBLIC_NOTIFICATION_BASE_URL}/notifications/parent-absence-followup?"
            f"t={urllib.parse.quote(tok, safe='')}"
        )
    except ValueError:
        return None


class AttendanceReportEmailRequest(BaseModel):
    studentId: str
    studentName: str
    studentEmail: str
    parentEmails: List[str] = []
    className: Optional[str] = None
    classId: Optional[str] = None
    subject: str
    bodyText: Optional[str] = None
    pdfBase64: Optional[str] = None
    pdfFileName: Optional[str] = None
    # Optional map of email (any casing) -> display name for "Dear {name},"; parents can be named explicitly.
    recipientNames: Optional[Dict[str, str]] = None
    # Stats for the email body (same meaning as teacher_comment / report UI).
    presentDays: Optional[int] = None
    absentDays: Optional[int] = None
    lateDays: Optional[int] = None
    totalDays: Optional[int] = None
    attendancePercent: Optional[float] = None
    periodLabel: Optional[str] = None
    teacherSalutation: Optional[str] = None
    teacherName: Optional[str] = None
    teacherPhone: Optional[str] = None


def _teacher_contact_from_report_payload(payload: AttendanceReportEmailRequest) -> Optional[str]:
    if not (payload.teacherPhone or "").strip() and not (payload.teacherName or "").strip():
        return None
    tc = TeacherCommentRequest(
        studentName=payload.studentName,
        teacherSalutation=payload.teacherSalutation,
        teacherName=payload.teacherName,
        teacherPhone=payload.teacherPhone,
    )
    return _teacher_contact_sentence(tc)


def _attendance_report_core_from_send_payload(
    payload: AttendanceReportEmailRequest,
    *,
    has_pdf: bool,
    motivation_paragraph: str = "",
) -> str:
    return _build_attendance_report_email_core(
        student_name=payload.studentName,
        student_id=payload.studentId,
        class_name=payload.className,
        class_id=payload.classId,
        present_days=payload.presentDays,
        absent_days=payload.absentDays,
        late_days=payload.lateDays,
        attendance_percent=payload.attendancePercent,
        period_label=payload.periodLabel,
        has_pdf_attachment=has_pdf,
        contact_line=_teacher_contact_from_report_payload(payload),
        motivation_paragraph=motivation_paragraph,
    )


def _greeting_line_for_attendance_email(
    recipient_email: str,
    *,
    student_email: str,
    student_name: str,
    recipient_names: Optional[Dict[str, str]],
) -> str:
    e_norm = (recipient_email or "").strip().lower()
    if recipient_names:
        for addr, name in recipient_names.items():
            if (addr or "").strip().lower() == e_norm and (name or "").strip():
                return f"Dear {name.strip()},"
    if student_email and e_norm == student_email.strip().lower():
        return f"Dear {student_name.strip()},"
    local = (recipient_email or "").split("@", 1)[0].replace(".", " ").replace("_", " ").strip()
    if local:
        return f"Dear {local.title()},"
    return "Dear Parent/Guardian,"


class AbsenceAlertEmailRequest(BaseModel):
    studentId: str
    studentName: str
    studentEmail: str
    classId: str
    teacherEmails: List[str] = []
    parentEmails: List[str] = []
    triggerSummary: str
    absencePercent: Optional[float] = None
    consecutiveAbsentDays: Optional[int] = None
    # Same PDF fields as AttendanceReportEmailRequest (generated in Flutter report flow).
    pdfBase64: Optional[str] = None
    pdfFileName: Optional[str] = None


class NewUserCredentialsEmailRequest(BaseModel):
    recipientEmail: str
    username: str
    tempPassword: str


class ForgotPasswordEmailRequest(BaseModel):
    recipientEmail: str


def _decode_optional_pdf_attachment(
    pdf_base64: Optional[str], *, field_name: str = "pdfBase64"
) -> Optional[bytes]:
    if not pdf_base64:
        return None
    try:
        pdf_bytes = base64.b64decode(pdf_base64, validate=True)
    except Exception:
        raise HTTPException(status_code=400, detail=f"Invalid {field_name} payload")
    if not pdf_bytes:
        raise HTTPException(status_code=400, detail="Decoded PDF is empty")
    return pdf_bytes


def _attendance_pdf_filename(
    student_name: str, explicit_name: Optional[str] = None
) -> str:
    if explicit_name and str(explicit_name).strip():
        return str(explicit_name).strip()
    safe = "".join(
        c if c.isalnum() or c in " -_" else "_" for c in (student_name or "Student").strip()
    )
    safe = safe.strip() or "Student"
    return f"{safe}_Attendance_Report.pdf"


def _send_email(
    subject: str,
    body: str,
    to_list: List[str],
    *,
    attachment_bytes: Optional[bytes] = None,
    attachment_name: Optional[str] = None,
    html_alt: Optional[str] = None,
) -> Dict[str, Any]:
    recipients = [x.strip() for x in to_list if x and x.strip()]
    if not recipients:
        return {"sent": False, "reason": "no_recipients", "detail": "No recipient addresses"}

    if not SMTP_USER or not SMTP_PASS:
        return {
            "sent": False,
            "reason": "not_configured",
            "detail": "SMTP_USER/SMTP_PASS not configured",
        }

    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = SMTP_FROM
    msg["To"] = ", ".join(recipients)
    msg.set_content(body)
    if html_alt:
        msg.add_alternative(html_alt, subtype="html")
    if attachment_bytes is not None:
        msg.add_attachment(
            attachment_bytes,
            maintype="application",
            subtype="pdf",
            filename=(attachment_name or "Attendance_Report.pdf"),
        )

    use_ssl = _smtp_use_implicit_ssl()
    ctx = ssl.create_default_context()
    smtp_hint = (
        f"Host {SMTP_HOST!r} port {SMTP_PORT} ({'SSL' if use_ssl else 'STARTTLS'}). "
        "If the connection times out, try SMTP_PORT=465 with SMTP_USE_SSL=1 (or 587 with SMTP_USE_SSL=0), "
        "confirm firewall/VPN allows outbound SMTP, and verify credentials for your provider."
    )

    try:
        if use_ssl:
            with smtplib.SMTP_SSL(
                SMTP_HOST, SMTP_PORT, timeout=SMTP_TIMEOUT, context=ctx
            ) as s:
                s.login(SMTP_USER, SMTP_PASS)
                s.send_message(msg)
        else:
            with smtplib.SMTP(SMTP_HOST, SMTP_PORT, timeout=SMTP_TIMEOUT) as s:
                s.ehlo()
                s.starttls(context=ctx)
                s.ehlo()
                s.login(SMTP_USER, SMTP_PASS)
                s.send_message(msg)
    except Exception as e:
        return {
            "sent": False,
            "reason": "smtp_failed",
            "detail": str(e),
            "error_type": type(e).__name__,
            "hint": smtp_hint,
        }

    return {"sent": True, "recipients": recipients, "count": len(recipients)}


def _send_personalized_emails_one_session(
    subject: str,
    per_recipient: List[Tuple[str, str]],
    *,
    attachment_bytes: Optional[bytes] = None,
    attachment_name: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Send multiple personalized plain-text emails over one SMTP connection
    (one message per recipient). Faster and more reliable than N separate TCP+TLS handshakes.
    """
    if not per_recipient:
        return {"sent": False, "reason": "no_recipients", "detail": "No recipient addresses"}

    if not SMTP_USER or not SMTP_PASS:
        return {
            "sent": False,
            "reason": "not_configured",
            "detail": "SMTP_USER/SMTP_PASS not configured",
        }

    use_ssl = _smtp_use_implicit_ssl()
    ctx = ssl.create_default_context()
    smtp_hint = (
        f"Host {SMTP_HOST!r} port {SMTP_PORT} ({'SSL' if use_ssl else 'STARTTLS'}). "
        "If the connection times out, try SMTP_PORT=465 with SMTP_USE_SSL=1 (or 587 with SMTP_USE_SSL=0), "
        "confirm firewall/VPN allows outbound SMTP, and verify credentials for your provider."
    )

    sent_list: List[str] = []
    try:
        if use_ssl:
            sctx = smtplib.SMTP_SSL(
                SMTP_HOST, SMTP_PORT, timeout=SMTP_TIMEOUT, context=ctx
            )
        else:
            sctx = smtplib.SMTP(SMTP_HOST, SMTP_PORT, timeout=SMTP_TIMEOUT)
        with sctx as s:
            if not use_ssl:
                s.ehlo()
                s.starttls(context=ctx)
                s.ehlo()
            s.login(SMTP_USER, SMTP_PASS)
            for to_addr, body in per_recipient:
                msg = EmailMessage()
                msg["Subject"] = subject
                msg["From"] = SMTP_FROM
                msg["To"] = to_addr
                msg.set_content(body)
                if attachment_bytes is not None:
                    msg.add_attachment(
                        attachment_bytes,
                        maintype="application",
                        subtype="pdf",
                        filename=(attachment_name or "Attendance_Report.pdf"),
                    )
                s.send_message(msg)
                sent_list.append(to_addr)
    except Exception as e:
        return {
            "sent": False,
            "reason": "smtp_failed",
            "detail": str(e),
            "error_type": type(e).__name__,
            "hint": smtp_hint,
        }

    return {"sent": True, "recipients": sent_list, "count": len(sent_list)}


@app.post("/notifications/email/attendance_report")
async def send_attendance_report_email(payload: AttendanceReportEmailRequest):
    """
    Called by Flutter after teacher chooses 'Send' from report flow.
    Sends one message per recipient so the opening line can be personalized:
    "Dear {name}," where name comes from recipientNames[email], studentName for the
    student email, or a title-cased local part of the address for parents.

    The message body is built from student/class IDs, optional attendance stats
    (presentDays, absentDays, lateDays, totalDays, attendancePercent, periodLabel),
    PDF wording, optional teacher contact fields, then optional bodyText for extra notes.
    """
    recipients: List[str] = []
    if payload.studentEmail:
        recipients.append(payload.studentEmail)
    recipients.extend(payload.parentEmails or [])
    recipients = sorted(set(recipients))

    pdf_bytes = _decode_optional_pdf_attachment(payload.pdfBase64)
    has_pdf = pdf_bytes is not None
    contact = _teacher_contact_from_report_payload(payload)
    motivation, mot_uses_api, mot_debug = await asyncio.to_thread(
        _motivation_paragraph_for_attendance_email,
        student_name=payload.studentName,
        present_days=payload.presentDays,
        absent_days=payload.absentDays,
        late_days=payload.lateDays,
        attendance_percent=payload.attendancePercent,
        period_label=payload.periodLabel,
    )
    core = _attendance_report_core_from_send_payload(
        payload, has_pdf=has_pdf, motivation_paragraph=motivation
    )
    body = _merge_attendance_report_body_text(core, payload.bodyText, contact)

    per_recipient: List[Tuple[str, str]] = []
    for email in recipients:
        dear = _greeting_line_for_attendance_email(
            email,
            student_email=payload.studentEmail or "",
            student_name=payload.studentName,
            recipient_names=payload.recipientNames,
        )
        personalized_body = f"{dear}\n\n{body}"
        per_recipient.append((email, personalized_body))

    result = await asyncio.to_thread(
        partial(
            _send_personalized_emails_one_session,
            payload.subject,
            per_recipient,
            attachment_bytes=pdf_bytes,
            attachment_name=payload.pdfFileName,
        )
    )
    _raise_http_for_email_result(result)
    sent_to = list(result.get("recipients") or [])

    _ms, _mod = _motivation_llm_source_and_model(mot_uses_api)
    return {
        "ok": True,
        "type": "attendance_report",
        "sent": True,
        "recipients": sent_to,
        "count": len(sent_to),
        "statsSource": "hardcoded",
        "motivationUsesApi": mot_uses_api,
        "motivationSource": _ms,
        "motivationDebug": mot_debug,
        "model": _mod,
    }


@app.post("/notifications/email/absence_alert")
async def send_absence_alert_email(payload: AbsenceAlertEmailRequest):
    """
    Called by Flutter auto/manual absence check (e.g. 3+ consecutive weekday absences).
    Sends to student + teachers in class + optional ``parentEmails`` from the client only.

    Parent outreach for consecutive absences is normally teacher-driven via the link in
    ``/notifications/jobs/consecutive_absence_teacher_email`` → ``/notifications/parent-absence-followup``.

    When ``pdfBase64`` is provided (same attendance performance report PDF as the report
    send flow), it is attached to every recipient's email.
    """
    recipients = []
    if payload.studentEmail:
        recipients.append(payload.studentEmail)
    recipients.extend(payload.teacherEmails or [])
    recipients.extend(payload.parentEmails or [])
    recipients = sorted(set(recipients))

    pdf_bytes = _decode_optional_pdf_attachment(payload.pdfBase64)
    pdf_name = _attendance_pdf_filename(payload.studentName, payload.pdfFileName)

    lines = [
        "Absence alert",
        f"Student: {payload.studentName} ({payload.studentId})",
        f"Class: {payload.classId}",
        f"Trigger: {payload.triggerSummary}",
    ]
    if payload.absencePercent is not None:
        lines.append(f"Absence %: {payload.absencePercent:.1f}")
    if payload.consecutiveAbsentDays is not None:
        lines.append(f"Consecutive absent days: {payload.consecutiveAbsentDays}")
    if pdf_bytes is not None:
        lines.append("")
        lines.append(
            "Please review the attached attendance performance report PDF for full details."
        )

    subject = f"Absence alert - {payload.studentName}"
    body = "\n".join(lines)

    result = await asyncio.to_thread(
        partial(
            _send_email,
            subject,
            body,
            recipients,
            attachment_bytes=pdf_bytes,
            attachment_name=pdf_name if pdf_bytes is not None else None,
        )
    )
    _raise_http_for_email_result(result)
    return {
        "ok": True,
        "type": "absence_alert",
        "pdfAttached": pdf_bytes is not None,
        **result,
    }


@app.post("/notifications/jobs/consecutive_absence_teacher_email")
async def consecutive_absence_teacher_email_job(
    payload: ConsecutiveAbsenceScanRequest = Body(default_factory=ConsecutiveAbsenceScanRequest),
    x_absence_scan_secret: Optional[str] = Header(None, alias="X-Absence-Scan-Secret"),
):
    """
    Scan Firestore for students ``Absent`` on each of the last N **consecutive school weekdays**
    (Mon–Fri; weekends excluded; default N=3 ending on the most recent school day on or before today).

    **Prepare (Flutter):** ``{"prepareOnly": true}`` → returns ``pendingStudentReports``; app builds
    one PDF per student, then POST again with ``studentReports``.

    **Send:** one email **per flagged student** to that class's teacher(s), each with that student's
    PDF and a button to open the parent-notify page for **that student only**.

    Secrecy: optional header ``X-Absence-Scan-Secret`` when ``ABSENCE_SCAN_SECRET`` is set.
    """
    _absence_scan_require_secret(x_absence_scan_secret)
    _init_firebase_admin()
    try:
        from firebase_admin import firestore as fb_firestore
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"firestore_unavailable: {e}") from e

    fs = fb_firestore.client()
    end_d = _parse_iso_date_or_today(payload.endDate)
    k = CONSECUTIVE_ABSENCE_WEEKDAYS
    scan_days = _absence_scan_school_weekdays(end_d, k)
    start_d = scan_days[0] if scan_days else end_d
    scan_meta: Dict[str, Any] = {}

    if payload.manualFlagged:
        grouped: Dict[str, Dict[str, Any]] = {}
        flagged = _flagged_from_manual_payload(payload.manualFlagged, scan_days=scan_days)
        scan_meta["scanSource"] = "manualFlagged"
    else:
        try:
            grouped, scan_meta = await asyncio.to_thread(
                _load_attendance_for_dates_grouped_cached, fs, scan_days
            )
        except FirestoreQuotaExceededError as e:
            _ABSENCE_SCAN_LOG.error(
                "consecutive_absence_scan quota_exceeded days=%s",
                [d.isoformat() for d in scan_days],
            )
            raise HTTPException(
                status_code=503,
                detail={
                    "error": "firestore_quota_exceeded",
                    "message": (
                        "Your Firebase project has hit its Firestore read limit (429). "
                        "Even a 3-weekday scan cannot run until quota resets (often after midnight Pacific) "
                        "or you enable Blaze billing. Stop retrying this endpoint for now — each attempt "
                        "still counts against limits. "
                        "Workarounds: wait and retry tomorrow; upgrade Firebase; or POST with "
                        "manualFlagged (see backend/command) to test emails without a Firestore scan."
                    ),
                    "scanSchoolWeekdays": [d.isoformat() for d in scan_days],
                    "scanCalendarDays": [d.isoformat() for d in scan_days],
                    "hint": str(e),
                    "diskCachePath": str(ABSENCE_SCAN_DISK_CACHE_PATH),
                },
            ) from e

        flagged = []
        for sid, meta in grouped.items():
            streak_days = _student_absent_on_all_scan_days(meta["by_day"], scan_days=scan_days)
            if not streak_days:
                continue
            cid = (meta.get("class_id") or "").strip()
            if not cid:
                flagged.append(
                    {
                        "studentId": sid,
                        "studentName": sid,
                        "classId": None,
                        "absentWeekdaysChronological": streak_days,
                        "warning": "missing_class_id_on_attendance_logs",
                    }
                )
                continue

            name = await asyncio.to_thread(_firestore_student_display_name, fs, sid)
            flagged.append(
                {
                    "studentId": sid,
                    "studentName": name,
                    "classId": cid,
                    "absentWeekdaysChronological": streak_days,
                }
            )

    by_class: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in flagged:
        cid = (row.get("classId") or "").strip()
        if cid:
            by_class[cid].append(row)

    result_base: Dict[str, Any] = {
        "ok": True,
        "type": "consecutive_absence_teacher_email",
        "endDate": end_d.isoformat(),
        "consecutiveSchoolWeekdaysRequired": k,
        "consecutiveCalendarDaysRequired": k,
        "scanSchoolWeekdays": [d.isoformat() for d in scan_days],
        "scanCalendarDays": [d.isoformat() for d in scan_days],
        "windowStart": start_d.isoformat(),
        "flaggedCount": len(flagged),
        "flagged": flagged,
        "dryRun": payload.dryRun,
        "scanConfig": {
            "attendanceCollection": FS_ATTENDANCE_COLLECTION,
            "studentIdField": FS_LOG_STUDENT_ID_FIELD,
            "classIdField": FS_LOG_CLASS_ID_FIELD,
            "dayKeyField": FS_LOG_DAY_KEY_FIELD,
            "statusField": FS_LOG_STATUS_FIELD,
            "usersCollection": FS_USERS_COLLECTION,
            "classesCollection": FS_CLASSES_COLLECTION,
            "statusCountedAsAbsent": "Absent",
            "scanMode": "consecutive_school_weekdays",
        },
        "studentsWithLogsInWindow": len(grouped),
        "scanWindowStart": start_d.isoformat(),
        "scanWindowEnd": end_d.isoformat(),
        "scanCacheSeconds": CONSECUTIVE_ABSENCE_SCAN_CACHE_SEC,
        **scan_meta,
    }
    pending_reports = [
        {
            "studentId": r["studentId"],
            "studentName": r.get("studentName"),
            "classId": r.get("classId"),
            "absentWeekdaysChronological": r.get("absentWeekdaysChronological"),
        }
        for r in flagged
        if r.get("classId")
    ]
    result_base["pendingStudentReports"] = pending_reports
    result_base["prepareOnly"] = payload.prepareOnly
    result_base["emailMode"] = CONSECUTIVE_ABSENCE_EMAIL_MODE

    if payload.dryRun or payload.prepareOnly:
        result_base["message"] = (
            "Scan complete. Build one PDF per entry in pendingStudentReports in Flutter, "
            "then POST again with studentReports (prepareOnly and dryRun must be false)."
        )
        return result_base

    if not payload.studentReports:
        raise HTTPException(
            status_code=400,
            detail={
                "error": "student_reports_required",
                "emailMode": CONSECUTIVE_ABSENCE_EMAIL_MODE,
                "message": (
                    "This endpoint no longer sends one combined class email. "
                    "It sends one email per flagged student, each with that student's PDF. "
                    "Step 1: POST with prepareOnly=true to get pendingStudentReports. "
                    "Step 2: Flutter builds one pdfBase64 per studentId, then POST with "
                    "studentReports: [{studentId, pdfBase64, pdfFileName}, ...]. "
                    "Restart uvicorn if you still see old combined emails."
                ),
                "pendingStudentReports": pending_reports,
                "flaggedCount": len(flagged),
            },
        )

    pdf_by_student = _pdf_attachments_by_student_id(payload.studentReports)
    teacher_recipients_by_class: Dict[str, List[str]] = {}
    per_student_results: List[Dict[str, Any]] = []
    emails_sent = 0
    smtp_messages = 0
    errors: List[str] = []

    sendable = [r for r in flagged if (r.get("classId") or "").strip()]
    sendable_ids = {str(r["studentId"] or "").strip() for r in sendable}
    missing_pdf_ids = sorted(sendable_ids - set(pdf_by_student.keys()))
    if missing_pdf_ids and not payload.sendWithoutPdf:
        raise HTTPException(
            status_code=400,
            detail={
                "error": "incomplete_student_reports",
                "emailMode": CONSECUTIVE_ABSENCE_EMAIL_MODE,
                "message": (
                    "studentReports must include a PDF for every flagged student, "
                    "or set sendWithoutPdf=true to email without attachments."
                ),
                "missingPdfForStudentIds": missing_pdf_ids,
                "pendingStudentReports": pending_reports,
            },
        )

    for r in sendable:
        sid = str(r["studentId"] or "").strip()
        cid = str(r["classId"] or "").strip()
        dates = list(r.get("absentWeekdaysChronological") or [])
        sname = str(r.get("studentName") or "").strip() or sid

        teachers = _resolve_teacher_emails_for_class(fs, cid, payload.teacherEmailsByClassId)
        teacher_recipients_by_class.setdefault(cid, teachers)
        if not teachers:
            errors.append(f"studentId={sid}: no teacher email for class_id={cid}")
            per_student_results.append(
                {"studentId": sid, "sent": False, "reason": "no_teacher_email"}
            )
            continue

        pdf_entry = pdf_by_student.get(sid)
        if pdf_entry is None and not payload.sendWithoutPdf:
            errors.append(
                f"studentId={sid}: missing studentReports PDF "
                f"(use prepareOnly first, or sendWithoutPdf=true)"
            )
            per_student_results.append(
                {"studentId": sid, "sent": False, "reason": "missing_pdf"}
            )
            continue

        cname = await asyncio.to_thread(_firestore_class_display_name, fs, cid)
        follow_link = _parent_followup_link_for_one_student(
            class_id=cid,
            class_name=cname,
            end_d=end_d,
            k=k,
            student_id=sid,
            student_name=sname,
            absent_dates=dates,
        )
        pdf_bytes: Optional[bytes] = None
        pdf_fname: Optional[str] = None
        if pdf_entry is not None:
            pdf_bytes, pdf_fname = pdf_entry

        body_plain = _teacher_single_student_absence_plain_body(
            student_name=sname,
            student_id=sid,
            class_name=cname,
            class_id=cid,
            absent_dates=dates,
            k=k,
            end_d=end_d,
            follow_link=follow_link,
            has_pdf=pdf_bytes is not None,
        )
        html_alt: Optional[str] = None
        if follow_link:
            html_alt = _html_teacher_notify_parent_button(
                follow_link=follow_link,
                student_name=sname,
            )

        subject = f"[Attendance] {k} consecutive absences — {sname} ({cname})"
        send_result = await asyncio.to_thread(
            partial(
                _send_email,
                subject,
                body_plain,
                teachers,
                attachment_bytes=pdf_bytes,
                attachment_name=pdf_fname,
                html_alt=html_alt,
            )
        )
        if send_result.get("sent"):
            emails_sent += 1
            smtp_messages += int(send_result.get("count") or len(teachers))
            per_student_results.append(
                {
                    "studentId": sid,
                    "sent": True,
                    "teacherRecipients": list(send_result.get("recipients") or teachers),
                    "pdfAttached": pdf_bytes is not None,
                    "parentNotifyLink": follow_link,
                }
            )
        else:
            detail = send_result.get("detail", send_result)
            errors.append(f"studentId={sid}: {detail}")
            per_student_results.append(
                {"studentId": sid, "sent": False, "reason": "smtp_failed", "detail": detail}
            )

    result_base["emailsSent"] = emails_sent
    result_base["studentEmailsSent"] = emails_sent
    result_base["smtpMessagesSent"] = smtp_messages
    result_base["perStudentResults"] = per_student_results
    result_base["classesThatWouldNotify"] = sorted(teacher_recipients_by_class.keys())
    result_base["teacherRecipientsByClass"] = teacher_recipients_by_class
    result_base["errors"] = errors
    return result_base


def _simple_notification_html_page(title: str, body_inner_html: str) -> str:
    safe_title = html.escape(title)
    return (
        "<!DOCTYPE html><html lang=\"en\"><head><meta charset=\"utf-8\"/>"
        f"<title>{safe_title}</title>"
        "<style>"
        "body{font-family:system-ui,-apple-system,sans-serif;max-width:760px;margin:40px auto;"
        "padding:0 18px;line-height:1.55;color:#111;font-size:15px}"
        "input[type=text],textarea{width:100%;max-width:560px;box-sizing:border-box;font:inherit}"
        "button{padding:10px 18px;font-size:15px;border-radius:8px;border:none;background:#1d4ed8;"
        "color:#fff;cursor:pointer}"
        "</style></head><body>"
        f"<h1 style=\"font-size:1.35rem;margin-bottom:0.75rem\">{safe_title}</h1>"
        f"{body_inner_html}"
        "</body></html>"
    )


@app.get("/notifications/parent-absence-followup", response_class=HTMLResponse)
async def parent_absence_followup_page(t: str = Query(..., alias="t")):
    """
    Landing page linked from consecutive-absence teacher emails: choose students (toggle)
    and edit subject/body before sending to parent addresses from Firestore student docs.
    Requires ``PARENT_FOLLOWUP_LINK_SECRET`` or ``ABSENCE_SCAN_SECRET`` for token verification.
    """
    data = _decode_parent_followup_token(t)
    _init_firebase_admin()
    try:
        from firebase_admin import firestore as fb_firestore
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"firestore_unavailable: {e}") from e

    fs = fb_firestore.client()
    parent_by_student: Dict[str, List[str]] = {}
    for s in data.get("students") or []:
        if not isinstance(s, dict):
            continue
        sid = str(s.get("id") or "").strip()
        if not sid:
            continue
        parent_by_student[sid] = await asyncio.to_thread(_firestore_parent_emails_for_student, fs, sid)

    default_subject, default_body = _parent_followup_default_email_fields(data)
    esc_token = html.escape(t, quote=True)
    esc_subject_attr = html.escape(default_subject, quote=True)

    check_lines: List[str] = []
    for s in data.get("students") or []:
        if not isinstance(s, dict):
            continue
        sid = str(s.get("id") or "").strip()
        if not sid:
            continue
        nm = str(s.get("name") or "").strip() or sid
        parents = parent_by_student.get(sid, [])
        hint = ", ".join(parents[:3]) if parents else "No parent email on file"
        checked = " checked" if parents else ""
        sid_attr = html.escape(sid, quote=True)
        check_lines.append(
            "<label style=\"display:block;margin:10px 0\">"
            f"<input type=\"checkbox\" name=\"student_id\" value=\"{sid_attr}\"{checked}/> "
            f"<strong>{html.escape(nm)}</strong>"
            f' <span style="color:#555;font-size:13px">— {html.escape(hint)}</span>'
            "</label>"
        )

    inner = (
        "<p>Select which students to include, edit the email if needed, then send. "
        "Each distinct parent address receives one copy of the message.</p>"
        f'<p style="color:#444;font-size:14px">Class: <strong>{html.escape(str(data.get("className") or data.get("classId") or ""))}</strong></p>'
        '<form method="post" action="/notifications/parent-absence-followup/send">'
        f'<input type="hidden" name="token" value="{esc_token}"/>'
        "<fieldset style=\"border:none;padding:0;margin:0 0 18px\">"
        "<legend style=\"font-weight:600;margin-bottom:6px\">Students</legend>"
        + "".join(check_lines)
        + "</fieldset>"
        "<p><label>Subject<br/>"
        f'<input name="subject" type="text" value="{esc_subject_attr}"/></label></p>'
        "<p><label>Message<br/>"
        f"<textarea name=\"body_text\" rows=\"16\">{html.escape(default_body)}</textarea></label></p>"
        "<p><button type=\"submit\">Send to parents</button></p>"
        "</form>"
    )
    return HTMLResponse(_simple_notification_html_page("Notify parents", inner))


@app.post("/notifications/parent-absence-followup/send", response_class=HTMLResponse)
async def parent_absence_followup_send(
    token: str = Form(...),
    subject: str = Form(...),
    body_text: str = Form(...),
    student_id: List[str] = Form(default=[]),
):
    data = _decode_parent_followup_token(token)
    allowed = {
        str(s.get("id") or "").strip()
        for s in (data.get("students") or [])
        if isinstance(s, dict) and str(s.get("id") or "").strip()
    }
    chosen = [x.strip() for x in student_id if x.strip() in allowed]
    if not chosen:
        inner = "<p>No valid students selected. Use your browser back button and select at least one student.</p>"
        return HTMLResponse(_simple_notification_html_page("Nothing sent", inner), status_code=400)

    subject_clean = (subject or "").strip()[:400]
    body_clean = (body_text or "").strip()[:50000]
    if not subject_clean:
        inner = "<p>Subject is required.</p>"
        return HTMLResponse(_simple_notification_html_page("Nothing sent", inner), status_code=400)

    _init_firebase_admin()
    try:
        from firebase_admin import firestore as fb_firestore
    except Exception as e:
        inner = f"<p>Firestore unavailable: {html.escape(str(e))}</p>"
        return HTMLResponse(_simple_notification_html_page("Send failed", inner), status_code=503)

    fs = fb_firestore.client()
    recipients_ordered: List[str] = []
    seen_low: set[str] = set()
    skipped: List[str] = []

    for sid in chosen:
        emails = await asyncio.to_thread(_firestore_parent_emails_for_student, fs, sid)
        if not emails:
            skipped.append(sid)
            continue
        for em in emails:
            lo = em.lower()
            if lo not in seen_low:
                seen_low.add(lo)
                recipients_ordered.append(em)

    if not recipients_ordered:
        inner = (
            "<p>No parent email addresses were found for the selected students.</p>"
            "<p>Update parent USER records (e.g. <code>role</code>=parent, <code>studentId</code>, "
            "<code>email</code>) or student <code>parentEmail</code> fields, then try again.</p>"
        )
        if skipped:
            inner += f"<p>Students without parent emails on file: {html.escape(', '.join(skipped))}</p>"
        return HTMLResponse(_simple_notification_html_page("Nothing sent", inner), status_code=400)

    per_recipient: List[Tuple[str, str]] = [(em, body_clean) for em in recipients_ordered]
    result = await asyncio.to_thread(partial(_send_personalized_emails_one_session, subject_clean, per_recipient))

    if not result.get("sent"):
        detail = html.escape(str(result.get("detail") or result))
        inner = f"<p>Email could not be sent: {detail}</p>"
        return HTMLResponse(_simple_notification_html_page("Send failed", inner), status_code=502)

    ok_note = (
        f"<p>Successfully queued email to <strong>{len(recipients_ordered)}</strong> "
        "unique parent address(es).</p>"
    )
    if skipped:
        ok_note += (
            "<p style=\"font-size:14px;color:#555\">Skipped students with no parent email on file: "
            f"{html.escape(', '.join(skipped))}</p>"
        )
    inner = ok_note + '<p><a href="/docs">API docs</a></p>'
    return HTMLResponse(_simple_notification_html_page("Sent", inner))


@app.post("/notifications/email/new_user_credentials")
async def send_new_user_credentials_email(payload: NewUserCredentialsEmailRequest):
    """
    Send temporary credentials to a newly created user.

    Expected JSON body:
      {
        "recipientEmail": "...",
        "username": "...",
        "tempPassword": "..."
      }
    """
    recipients = [payload.recipientEmail]

    subject = "Your New Account Credentials"
    body = (
        "Hello,\n\n"
        f"Your account has been created.\n\n"
        f"Username: {payload.username}\n"
        f"Temporary password: {payload.tempPassword}\n\n"
        "Please log in and change your password after sign-in.\n\n"
        "Regards,\n"
        "Attendance System"
    )

    result = await asyncio.to_thread(partial(_send_email, subject, body, recipients))
    _raise_http_for_email_result(result)

    return {"ok": True, "type": "new_user_credentials", **result}


@app.post("/notifications/email/forgot_password")
async def send_forgot_password_email(payload: ForgotPasswordEmailRequest):
    """
    Backend route to generate + send Firebase password reset email link.

    Body:
      {"recipientEmail": "..."}

    Requires:
      - firebase-admin credentials configured via GOOGLE_APPLICATION_CREDENTIALS
        or FIREBASE_SERVICE_ACCOUNT_PATH (service account JSON file path)
    """
    _init_firebase_admin()

    try:
        reset_link = firebase_auth.generate_password_reset_link(payload.recipientEmail)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"failed_to_generate_reset_link: {e}")

    subject = "Reset Your Password"
    body = (
        "Hello,\n\n"
        "We received a request to reset your password.\n"
        "Please use the link below to set a new password:\n\n"
        f"{reset_link}\n\n"
        "If you did not request this, you can ignore this email.\n\n"
        "Regards,\n"
        "Attendance System"
    )

    result = await asyncio.to_thread(
        partial(_send_email, subject, body, [payload.recipientEmail])
    )
    _raise_http_for_email_result(result)

    return {"ok": True, "type": "forgot_password", **result}