import os
import cv2
import random
import math
from pathlib import Path

# =========================
# CONFIG (edit these)
# =========================
INPUT_ROOT = Path("../data/processed/video")
OUTPUT_ROOT = Path("../data/processed/dataset/face")

BEST_FRAMES_PER_VIDEO = 20      # final output per video
RANDOM_CANDIDATES = 120         # how many frames to randomly test per video
MIN_FRAME_GAP = 3               # avoid picking near-duplicate frames (in frames)
MIN_SHARPNESS = 50.0            # drop very blurry frames (increase if needed)
MAX_FRAMES_LIMIT = 200000       # safety limit

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv"}

# =========================
# Helpers
# =========================
def laplacian_sharpness(bgr):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var()

def safe_mkdir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def get_total_frames(cap):
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    return max(total, 0)

def read_frame_at(cap, frame_idx):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
    ok, frame = cap.read()
    return ok, frame

def sample_frame_indices(total_frames, n_candidates):
    if total_frames <= 0:
        return []
    n = min(n_candidates, total_frames)
    # sample unique indices
    return sorted(random.sample(range(total_frames), n))

def enforce_min_gap(selected_idxs, min_gap):
    # selected_idxs is sorted
    filtered = []
    last = -10**9
    for idx in selected_idxs:
        if idx - last >= min_gap:
            filtered.append(idx)
            last = idx
    return filtered

# =========================
# Main
# =========================
def process_video(video_path: Path, out_dir: Path):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"❌ Cannot open: {video_path}")
        return 0

    total_frames = get_total_frames(cap)
    if total_frames <= 0:
        print(f"⚠️ No frames detected: {video_path}")
        cap.release()
        return 0

    # Randomly pick candidate frames
    candidate_idxs = sample_frame_indices(total_frames, RANDOM_CANDIDATES)

    scored = []
    for idx in candidate_idxs:
        ok, frame = read_frame_at(cap, idx)
        if not ok or frame is None:
            continue
        score = laplacian_sharpness(frame)
        if score >= MIN_SHARPNESS:
            scored.append((score, idx, frame))

    cap.release()

    if not scored:
        print(f"⚠️ No good frames (too blurry?) in: {video_path.name}")
        return 0

    # Sort by sharpness desc, pick best frames
    scored.sort(key=lambda x: x[0], reverse=True)

    # Take a bit more than needed then apply min-gap filtering by frame index
    # (to reduce near-duplicates)
    top = scored[: max(BEST_FRAMES_PER_VIDEO * 3, BEST_FRAMES_PER_VIDEO)]
    top.sort(key=lambda x: x[1])  # sort by frame index for gap filtering

    selected = []
    last_idx = -10**9
    for score, idx, frame in top:
        if idx - last_idx >= MIN_FRAME_GAP:
            selected.append((score, idx, frame))
            last_idx = idx
        if len(selected) >= BEST_FRAMES_PER_VIDEO:
            break

    # If gap filtering made us short, just fill from sharpest list
    if len(selected) < BEST_FRAMES_PER_VIDEO:
        selected = scored[:BEST_FRAMES_PER_VIDEO]

    safe_mkdir(out_dir)

    base = video_path.stem
    saved = 0
    for rank, (score, idx, frame) in enumerate(selected, start=1):
        # filename includes video + frame index + sharpness score
        out_name = f"{base}_f{idx:06d}_s{score:.1f}_{rank:03d}.jpg"
        out_path = out_dir / out_name
        cv2.imwrite(str(out_path), frame)
        saved += 1

    print(f"✅ {video_path.name}: saved {saved} frames to {out_dir}")
    return saved

def main():
    random.seed(42)

    total_saved = 0
    people_dirs = [p for p in INPUT_ROOT.iterdir() if p.is_dir()]

    for person_dir in sorted(people_dirs):
        person_id = person_dir.name
        out_person_dir = OUTPUT_ROOT / person_id
        safe_mkdir(out_person_dir)

        videos = []
        for root, _, files in os.walk(person_dir):
            for fn in files:
                ext = Path(fn).suffix.lower()
                if ext in VIDEO_EXTS:
                    videos.append(Path(root) / fn)

        if not videos:
            print(f"⚠️ No videos in {person_dir}")
            continue

        for vp in sorted(videos):
            total_saved += process_video(vp, out_person_dir)
            if total_saved > MAX_FRAMES_LIMIT:
                print("🛑 Safety stop: too many frames.")
                return

    print(f"\n🎉 DONE. Total frames saved: {total_saved}")
    print(f"Output folder: {OUTPUT_ROOT.resolve()}")

if __name__ == "__main__":
    main()
