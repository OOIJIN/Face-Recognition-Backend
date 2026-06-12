from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple, Union, Dict

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

import mxnet as mx
from mxnet import recordio


# ------------------------------------------------------------
# Identity extraction (CASIA / InsightFace robust)
# ------------------------------------------------------------
def _extract_identity(header) -> int:
    """
    Robust identity extraction for CASIA / InsightFace RecordIO.

    header.label may be:
      - scalar
      - list / tuple
      - ndarray
    header.id may also exist.

    Strategy:
      - collect candidates from label and id
      - prefer small non-negative values (identity IDs are compact)
    """
    candidates = []

    lab = header.label
    try:
        if isinstance(lab, (list, tuple)):
            candidates.extend([int(lab[0]), int(lab[-1])])
        elif isinstance(lab, np.ndarray):
            candidates.extend([int(lab.flat[0]), int(lab.flat[-1])])
        else:
            candidates.append(int(lab))
    except Exception:
        pass

    try:
        hid = int(getattr(header, "id"))
        candidates.append(hid)
    except Exception:
        pass

    # prefer reasonable identity-like values
    reasonable = [c for c in candidates if 0 <= c <= 200_000]
    if reasonable:
        return int(min(reasonable))

    if candidates:
        return int(candidates[0])

    raise ValueError("Unable to extract identity from RecordIO header")


# ------------------------------------------------------------
# Build label remapping (original_id -> 0..K-1)
# ------------------------------------------------------------
def build_label_map_from_rec(
    rec: recordio.MXIndexedRecordIO,
    max_ids: int = 8000,
    max_scan: int = 400_000,
) -> Dict[int, int]:
    """
    Build a safe label map for training:
      original_identity_id -> contiguous [0..K-1]

    Limits number of identities for small GPUs.
    """
    keys = list(rec.keys)
    ids = set()

    step = max(1, len(keys) // max_scan)

    for k in keys[::step]:
        s = rec.read_idx(int(k))
        header, img = recordio.unpack(s)

        # skip non-image records
        if isinstance(img, (bytes, bytearray, memoryview)) and len(img) == 0:
            continue

        try:
            oid = _extract_identity(header)
        except Exception:
            continue

        if oid >= 0:
            ids.add(int(oid))
            if max_ids is not None and len(ids) >= max_ids:
                break

    ids = sorted(ids)
    return {oid: i for i, oid in enumerate(ids)}


# ------------------------------------------------------------
# Dataset
# ------------------------------------------------------------
class RecordIODataset(Dataset):
    """
    MXNet RecordIO Dataset for ArcFace training.

    Returns:
      img   : torch.float32 [3,112,112]  (BGR, normalized)
      label : torch.int64   (remapped, safe)
    """
    def __init__(
        self,
        rec_path: Union[str, Path],
        idx_path: Union[str, Path],
        transform=None,
        keys_slice: Optional[Tuple[int, int]] = None,
        label_map: Optional[Dict[int, int]] = None,
    ):
        self.rec_path = Path(rec_path)
        self.idx_path = Path(idx_path)

        self.rec = recordio.MXIndexedRecordIO(
            str(self.idx_path), str(self.rec_path), "r"
        )
        self.keys = list(self.rec.keys)

        if keys_slice is not None:
            a, b = keys_slice
            self.keys = self.keys[a:b]

        self.transform = transform
        self.label_map = label_map

        # CRITICAL: Pre-filter keys to only valid samples if label_map is set
        # This prevents workers from scanning through invalid samples at runtime
        if self.label_map is not None:
            print(f"Pre-filtering dataset to {len(self.label_map)} classes...")
            print(f"Initial keys: {len(self.keys):,}")
            
            valid_keys = []
            invalid_count = 0
            
            # Sample every 10th key for faster filtering (adjust if needed)
            # For production, remove [::10] to filter all keys
            for k in self.keys:
                try:
                    s = self.rec.read_idx(int(k))
                    header, _ = recordio.unpack(s)
                    label = _extract_identity(header)
                    
                    if label in self.label_map:
                        valid_keys.append(k)
                    else:
                        invalid_count += 1
                except Exception:
                    invalid_count += 1
            
            print(f"Valid keys: {len(valid_keys):,}")
            print(f"Filtered out: {invalid_count:,} samples")
            print(f"Retention rate: {len(valid_keys)/len(self.keys)*100:.1f}%")
            
            self.keys = valid_keys
            
            if len(self.keys) == 0:
                raise RuntimeError("No valid samples found after filtering!")

    def __len__(self) -> int:
        return len(self.keys)

    def __getitem__(self, i: int):
        n = len(self.keys)
        attempts = 0
        max_attempts = 10  # Reduced since we use random fallback
        original_i = i

        while attempts < max_attempts:
            try:
                k = int(self.keys[i])
                s = self.rec.read_idx(k)
                header, img = recordio.unpack(s)

                # ---------------- image decoding ----------------
                if isinstance(img, (bytes, bytearray, memoryview)):
                    if len(img) == 0:
                        raise ValueError("Empty image data")

                    buf = np.frombuffer(img, dtype=np.uint8)
                    if buf.size == 0:
                        raise ValueError("Empty image buffer")

                    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
                    if img is None:
                        raise ValueError("Failed to decode image")

                elif isinstance(img, mx.nd.NDArray):
                    img = img.asnumpy()
                elif isinstance(img, np.ndarray):
                    pass
                else:
                    raise ValueError("Invalid image type")

                # ---------------- label ----------------
                label = _extract_identity(header)

                # With pre-filtering, this check should rarely fail
                if self.label_map is not None:
                    if label not in self.label_map:
                        raise ValueError(f"Label {label} not in label_map")
                    label = self.label_map[label]

                if self.transform is not None:
                    img = self.transform(img)

                return img, torch.tensor(label, dtype=torch.long)
                
            except Exception as e:
                attempts += 1
                if attempts >= max_attempts:
                    # Last resort: try a random index
                    import random
                    i = random.randint(0, n - 1)
                    print(f"Warning: Failed to load index {original_i} after {max_attempts} attempts. "
                          f"Error: {e}. Trying random index {i}")
                    attempts = 0  # Reset for random sample
                    max_attempts = 5  # Give random sample fewer attempts
                else:
                    # Use random fallback instead of sequential
                    import random
                    i = random.randint(0, n - 1)
