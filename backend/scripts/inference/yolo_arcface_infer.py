import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from ultralytics import YOLO
import onnxruntime as ort

# =========================
# PATHS (robust)
# =========================
PROJECT_ROOT = Path(__file__).resolve().parents[3]  # .../FYP
OUT_DIR = PROJECT_ROOT / "data" / "outputs"

YOLO_WEIGHTS = PROJECT_ROOT / "models" / "yolov8s-face.pt"   # <-- make sure file exists
HEAD_PATH = OUT_DIR / "arcface_head.pth"
MAP_FILE  = OUT_DIR / "casia_label_map.json"

# InsightFace buffalo_l recognition ONNX (downloaded automatically earlier)
REC_ONNX = Path.home() / ".insightface" / "models" / "buffalo_l" / "w600k_r50.onnx"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# =========================
# Torch head
# =========================
class LinearHead(nn.Module):
    def __init__(self, num_classes, emb_dim=512):
        super().__init__()
        self.W = nn.Parameter(torch.empty(num_classes, emb_dim), requires_grad=False)

    def forward(self, x):
        x = nn.functional.normalize(x, dim=1)
        W = nn.functional.normalize(self.W, dim=1)
        return torch.matmul(x, W.t())


def crop_square(img, x1, y1, x2, y2, margin=0.25):
    h, w = img.shape[:2]
    bw = x2 - x1
    bh = y2 - y1
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2
    side = max(bw, bh) * (1 + margin)

    nx1 = int(max(0, cx - side / 2))
    ny1 = int(max(0, cy - side / 2))
    nx2 = int(min(w, cx + side / 2))
    ny2 = int(min(h, cy + side / 2))
    return img[ny1:ny2, nx1:nx2]


def arcface_preprocess(face_bgr_112: np.ndarray) -> np.ndarray:
    """
    InsightFace recognition model expects:
    - BGR image 112x112
    - normalized to [-1, 1] via (img - 127.5) / 127.5
    - NCHW float32
    """
    img = face_bgr_112.astype(np.float32)
    img = (img - 127.5) / 127.5
    img = np.transpose(img, (2, 0, 1))  # HWC -> CHW
    img = np.expand_dims(img, axis=0)   # 1CHW
    return img


def main():
    # --- sanity checks ---
    print("PROJECT_ROOT:", PROJECT_ROOT)
    print("YOLO_WEIGHTS:", YOLO_WEIGHTS)
    print("HEAD_PATH   :", HEAD_PATH)
    print("MAP_FILE    :", MAP_FILE)
    print("REC_ONNX    :", REC_ONNX)

    assert YOLO_WEIGHTS.exists(), f"YOLO weights not found: {YOLO_WEIGHTS}"
    assert HEAD_PATH.exists(), f"Head not found: {HEAD_PATH}"
    assert MAP_FILE.exists(), f"Label map not found: {MAP_FILE}"
    assert REC_ONNX.exists(), f"Recognition ONNX not found: {REC_ONNX}"

    # --- load label map ---
    with open(MAP_FILE, "r") as f:
        maps = json.load(f)
    index_to_label = maps["index_to_label"]
    num_classes = len(maps["label_to_index"])

    # --- load YOLO face detector ---
    yolo = YOLO(str(YOLO_WEIGHTS))

    # --- load ArcFace recognition ONNX (CPU is fine) ---
    # If you later install onnxruntime-gpu, you can switch provider.
    sess = ort.InferenceSession(str(REC_ONNX), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    output_name = sess.get_outputs()[0].name

    # --- load trained head ---
    ckpt = torch.load(HEAD_PATH, map_location=DEVICE)
    W = ckpt["state_dict"]["weight"].detach().to(DEVICE)  # (num_classes, 512)

    head = LinearHead(num_classes=num_classes, emb_dim=W.shape[1]).to(DEVICE)
    head.W.copy_(W)
    head.eval()

    cap = cv2.VideoCapture(0)
    print("Press Q to quit.")

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        # YOLO detection
        results = yolo(frame, verbose=False)[0]
        boxes = results.boxes

        for b in boxes:
            x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
            conf = float(b.conf[0])
            if conf < 0.4:
                continue

            face = crop_square(frame, x1, y1, x2, y2, margin=0.3)
            if face.size == 0:
                continue

            face = cv2.resize(face, (112, 112), interpolation=cv2.INTER_AREA)

            # get embedding with ONNX
            inp = arcface_preprocess(face)
            emb = sess.run([output_name], {input_name: inp})[0][0].astype(np.float32)  # (512,)
            emb /= (np.linalg.norm(emb) + 1e-9)

            xb = torch.tensor(emb, dtype=torch.float32, device=DEVICE).unsqueeze(0)
            logits = head(xb)

            pred_idx = int(torch.argmax(logits, dim=1).item())
            score = float(torch.max(logits).item())
            label = index_to_label[str(pred_idx)]

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"id:{label} s:{score:.2f}", (x1, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        cv2.imshow("YOLO + ArcFace(ONNX) + Head", frame)
        if cv2.waitKey(1) & 0xFF in [ord('q'), ord('Q')]:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
