"""
Extract images from RecordIO (.rec) file to visible image files

This script reads a RecordIO file and saves all images as JPG files,
organized by person ID.
"""

import cv2
import mxnet as mx
import numpy as np
from mxnet import recordio
from pathlib import Path
from tqdm import tqdm


# =========================
# CONFIG
# =========================
REC_DIR = Path("/home/ooijinshen/FYP/data/casia-webface")
REC_PATH = REC_DIR / "train.rec"
IDX_PATH = REC_DIR / "train.idx"

# Output directory
OUTPUT_DIR = Path("/home/ooijinshen/FYP/data/extracted_images")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Limit extraction for testing (set to None to extract all)
MAX_IDENTITIES = 100      # Extract first N identities (None = all)
MAX_SAMPLES_PER_ID = 50   # Max images per identity


def main():
    if not REC_PATH.exists():
        raise FileNotFoundError(f"Missing: {REC_PATH}")
    if not IDX_PATH.exists():
        raise FileNotFoundError(f"Missing: {IDX_PATH}")

    # Load RecordIO index
    print(f"Opening RecordIO file: {REC_PATH}")
    rec = recordio.MXIndexedRecordIO(str(IDX_PATH), str(REC_PATH), "r")
    keys = list(rec.keys)
    keys.sort()
    print(f"Total record keys: {len(keys)}")

    per_id_count = {}
    chosen_labels = set()
    
    def should_process_label(lbl: int) -> bool:
        """Check if we should process this label based on limits"""
        if MAX_IDENTITIES is None:
            return True
        if lbl in chosen_labels:
            return True
        if len(chosen_labels) < MAX_IDENTITIES:
            chosen_labels.add(lbl)
            return True
        return False

    total_saved = 0
    bad_empty = 0
    bad_decode = 0

    print("\nExtracting images...")
    for k in tqdm(keys, desc="Processing records"):
        s = rec.read_idx(k)
        if s is None:
            continue

        # Unpack the record
        try:
            header, img = recordio.unpack_img(s)
        except Exception as e:
            bad_decode += 1
            continue

        # Skip empty images
        if img is None:
            bad_empty += 1
            continue

        # Get label (person ID)
        lbl = header.label
        if isinstance(lbl, (list, tuple, np.ndarray)):
            lbl = lbl[0]
        try:
            lbl = int(lbl)
        except Exception:
            continue

        # Check if we should process this label
        if not should_process_label(lbl):
            continue

        # Check per-identity limit
        cnt = per_id_count.get(lbl, 0)
        if cnt >= MAX_SAMPLES_PER_ID:
            continue

        # Convert to numpy array
        if isinstance(img, np.ndarray):
            img_rgb = img
        else:
            img_rgb = img.asnumpy()

        if img_rgb is None or img_rgb.size == 0:
            bad_empty += 1
            continue

        # Convert RGB to BGR for OpenCV
        img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

        # Create directory for this person
        person_dir = OUTPUT_DIR / f"person_{lbl:06d}"
        person_dir.mkdir(exist_ok=True)

        # Save image
        img_filename = person_dir / f"{cnt:04d}.jpg"
        cv2.imwrite(str(img_filename), img_bgr)

        per_id_count[lbl] = cnt + 1
        total_saved += 1

    print("\n===== EXTRACTION SUMMARY =====")
    print(f"Total images saved: {total_saved}")
    print(f"Unique identities: {len(per_id_count)}")
    print(f"Skipped (empty): {bad_empty}")
    print(f"Skipped (decode errors): {bad_decode}")
    print(f"\n✅ Images saved to: {OUTPUT_DIR}")
    
    # Show some example directories
    if per_id_count:
        print("\nExample person directories created:")
        person_dirs = sorted(OUTPUT_DIR.glob("person_*"))[:5]
        for pdir in person_dirs:
            num_imgs = len(list(pdir.glob("*.jpg")))
            print(f"  {pdir.name}: {num_imgs} images")


if __name__ == "__main__":
    main()
