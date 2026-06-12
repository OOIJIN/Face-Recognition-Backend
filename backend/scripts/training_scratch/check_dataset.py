#!/usr/bin/env python3
"""Quick diagnostic script to check dataset loading performance."""

from pathlib import Path
import time
import sys

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

from mxnet import recordio
from recordio_dataset import build_label_map_from_rec, RecordIODataset
from transforms import ArcFace112Transform

def main():
    project_root = Path(__file__).resolve().parents[3]
    rec_path = project_root / "data/casia-webface/train.rec"
    idx_path = project_root / "data/casia-webface/train.idx"
    
    print("=" * 60)
    print("DATASET DIAGNOSTIC")
    print("=" * 60)
    
    # Check files exist
    print(f"\n1. Checking files...")
    print(f"   REC file: {rec_path} ({rec_path.stat().st_size / 1e9:.2f} GB)")
    print(f"   IDX file: {idx_path} ({idx_path.stat().st_size / 1e6:.2f} MB)")
    
    # Open RecordIO
    print(f"\n2. Opening RecordIO...")
    start = time.time()
    rec = recordio.MXIndexedRecordIO(str(idx_path), str(rec_path), "r")
    total_samples = len(rec.keys)
    print(f"   Total samples: {total_samples:,}")
    print(f"   Time: {time.time() - start:.2f}s")
    
    # Build label map
    print(f"\n3. Building label map (max_ids=8000)...")
    start = time.time()
    label_map = build_label_map_from_rec(rec, max_ids=8000)
    num_classes = len(label_map)
    print(f"   Classes: {num_classes}")
    print(f"   Time: {time.time() - start:.2f}s")
    
    # Test dataset loading
    print(f"\n4. Testing dataset loading...")
    ds = RecordIODataset(
        rec_path=rec_path,
        idx_path=idx_path,
        transform=ArcFace112Transform(size=112, flip_prob=0.5),
        label_map=label_map,
    )
    print(f"   Dataset size: {len(ds):,}")
    
    # Test loading speed
    print(f"\n5. Testing loading speed (first 10 samples)...")
    start = time.time()
    for i in range(min(10, len(ds))):
        img, label = ds[i]
    elapsed = time.time() - start
    print(f"   Time for 10 samples: {elapsed:.2f}s")
    print(f"   Average: {elapsed/10:.3f}s per sample")
    
    # Calculate expected epoch time
    iterations_per_epoch = len(ds) // 32  # batch size 32
    time_per_iteration = (elapsed / 10) * 32  # time to load 32 samples
    expected_epoch_time = iterations_per_epoch * time_per_iteration
    
    print(f"\n6. Performance estimates (batch_size=32):")
    print(f"   Iterations per epoch: {iterations_per_epoch:,}")
    print(f"   Est. time per iteration: {time_per_iteration:.2f}s (data loading only)")
    print(f"   Est. epoch time (data only): {expected_epoch_time/3600:.1f} hours")
    
    print("\n" + "=" * 60)
    print("DIAGNOSTIC COMPLETE")
    print("=" * 60)

if __name__ == "__main__":
    main()
