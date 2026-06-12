import json
import random
from pathlib import Path

import cv2
import mxnet as mx
import numpy as np
from mxnet import recordio
from tqdm import tqdm

import insightface


# =========================
# CONFIG
# =========================
REC_DIR = Path("data/casia-webface")      # <-- change if needed
REC_PATH = REC_DIR / "train.rec"
IDX_PATH = REC_DIR / "train.idx"

OUT_DIR = Path("data/outputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_EMB = OUT_DIR / "casia_embeddings.npz"
OUT_MAP = OUT_DIR / "casia_label_map.json"

# For first test run keep smaller; later set MAX_IDENTITIES=None for all
MAX_IDENTITIES = 2000            # None = all
MAX_SAMPLES_PER_ID = 20          # per identity
SEED = 42

# InsightFace
CTX_ID = 0    # 0 = GPU, -1 = CPU
DET_SIZE = (640, 640)
DET_THRESHOLD = 0.5

# CASIA faces are usually aligned; still resize to 112x112
FACE_SIZE = (112, 112)


def ensure_bgr_112(img_bgr: np.ndarray) -> np.ndarray:
    if img_bgr is None:
        return None
    if img_bgr.shape[0] != FACE_SIZE[1] or img_bgr.shape[1] != FACE_SIZE[0]:
        img_bgr = cv2.resize(img_bgr, FACE_SIZE, interpolation=cv2.INTER_AREA)
    return img_bgr


def main():
    random.seed(SEED)
    np.random.seed(SEED)

    if not REC_PATH.exists():
        raise FileNotFoundError(f"Missing: {REC_PATH}")
    if not IDX_PATH.exists():
        raise FileNotFoundError(f"Missing: {IDX_PATH}")

    # Load RecordIO index
    rec = recordio.MXIndexedRecordIO(str(IDX_PATH), str(REC_PATH), "r")
    keys = list(rec.keys)
    keys.sort()
    print(f"Total record keys: {len(keys)}")

    # Load InsightFace (downloads models automatically first time)
    app = insightface.app.FaceAnalysis(name="buffalo_l")
    app.prepare(ctx_id=CTX_ID, det_size=DET_SIZE)
    print("Loaded InsightFace FaceAnalysis: buffalo_l")

    per_id_count = {}
    chosen_labels = set()

    def allow_label(lbl: int) -> bool:
        if MAX_IDENTITIES is None:
            return True
        if lbl in chosen_labels:
            return True
        if len(chosen_labels) < MAX_IDENTITIES:
            chosen_labels.add(lbl)
            return True
        return False

    embeddings = []
    labels = []

    bad_empty = 0
    bad_decode = 0
    no_face = 0

    for k in tqdm(keys, desc="Reading RecordIO"):
        s = rec.read_idx(k)
        if s is None:
            continue

        # ✅ Use unpack_img (safe) instead of mx.image.imdecode(img_bytes)
        try:
            header, img = recordio.unpack_img(s)  # img is MXNet NDArray (H,W,3) RGB
        except Exception:
            bad_decode += 1
            continue

        # Some records are headers/empty -> img can be None
        if img is None:
            bad_empty += 1
            continue

        # Get label
        lbl = header.label
        if isinstance(lbl, (list, tuple, np.ndarray)):
            lbl = lbl[0]
        try:
            lbl = int(lbl)
        except Exception:
            continue

        if not allow_label(lbl):
            continue

        cnt = per_id_count.get(lbl, 0)
        if cnt >= MAX_SAMPLES_PER_ID:
            continue

        # Convert to numpy RGB -> BGR
        # img may already be numpy or MXNet NDArray
        if isinstance(img, np.ndarray):
            img_rgb = img
        else:
            img_rgb = img.asnumpy()

        if img_rgb is None or img_rgb.size == 0:
            bad_empty += 1
            continue


        img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        img_bgr = ensure_bgr_112(img_bgr)
        if img_bgr is None:
            continue

        # Detect + embedding
        faces = app.get(img_bgr)
        if len(faces) == 0:
            no_face += 1
            continue

        # Choose best face
        best = max(faces, key=lambda f: getattr(f, "det_score", 0.0))
        if getattr(best, "det_score", 1.0) < DET_THRESHOLD:
            no_face += 1
            continue

        emb = best.embedding.astype(np.float32)
        emb /= (np.linalg.norm(emb) + 1e-9)

        embeddings.append(emb)
        labels.append(lbl)
        per_id_count[lbl] = cnt + 1

    if len(embeddings) == 0:
        raise RuntimeError(
            "No embeddings extracted. Try lowering DET_THRESHOLD (e.g., 0.2) "
            "or check that images in train.rec are valid faces."
        )

    embeddings = np.stack(embeddings, axis=0)
    labels = np.array(labels, dtype=np.int64)

    print("\n===== SUMMARY =====")
    print("Saved samples:", embeddings.shape[0])
    print("Unique identities used:", len(set(labels.tolist())))
    print("Skipped (empty/img None):", bad_empty)
    print("Skipped (decode errors):", bad_decode)
    print("Skipped (no face):", no_face)

    # Save embeddings
    np.savez_compressed(OUT_EMB, embeddings=embeddings, labels=labels)

    # Create label map to contiguous indices
    uniq = sorted(set(labels.tolist()))
    label_to_index = {str(l): i for i, l in enumerate(uniq)}
    index_to_label = {str(i): l for i, l in enumerate(uniq)}

    with open(OUT_MAP, "w") as f:
        json.dump({"label_to_index": label_to_index, "index_to_label": index_to_label}, f, indent=2)

    print(f"\n✅ Wrote: {OUT_EMB}")
    print(f"✅ Wrote: {OUT_MAP}")


if __name__ == "__main__":
    main()
