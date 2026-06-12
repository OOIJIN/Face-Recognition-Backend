#!/usr/bin/env python3
"""Quick check of latest training results"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import torch

print("=" * 70)
print("LATEST TRAINING CHECK")
print("=" * 70)

# Check outputs_limited
ckpt_dir = Path("/home/ooijinshen/FYP/data/outputs_limited")

if not ckpt_dir.exists():
    print(f"\n❌ Directory not found: {ckpt_dir}")
    print("\nMaybe training hasn't started yet?")
    sys.exit(1)

checkpoints = sorted(ckpt_dir.glob("arcface_ir18_epoch*.pth"))

if not checkpoints:
    print(f"\n❌ No checkpoints found in {ckpt_dir}")
    sys.exit(1)

print(f"\nFound {len(checkpoints)} checkpoints")

# Get latest
latest = checkpoints[-1]
epoch_num = int(latest.stem.split("epoch")[1])

print(f"\nLatest: {latest.name} (Epoch {epoch_num})")

ckpt = torch.load(latest, map_location='cpu', weights_only=False)

print(f"\n{'Metric':<20} {'Value'}")
print("-" * 40)
print(f"{'Num Classes':<20} {ckpt.get('num_classes', 'N/A')}")
print(f"{'Embedding Dim':<20} {ckpt.get('emb_dim', 'N/A')}")

metrics = ckpt.get('val_metrics', {})
if metrics:
    print(f"\n{'Validation Metrics':<20} {'Epoch ' + str(epoch_num)}")
    print("-" * 40)
    print(f"{'Accuracy':<20} {metrics.get('accuracy', 0):.4f}")
    print(f"{'Top-5 Accuracy':<20} {metrics.get('accuracy_top5', 0):.4f}")
    print(f"{'F1 Score':<20} {metrics.get('f1', 0):.4f}")
    print(f"{'Loss':<20} {metrics.get('loss', 0):.4f}")
    
    # Quick diagnosis
    acc = metrics.get('accuracy', 0)
    if acc > 0.5:
        print(f"\n✅ Model is learning well! ({acc*100:.1f}% accuracy)")
    elif acc > 0.2:
        print(f"\n⚠️  Model learning but slow ({acc*100:.1f}% accuracy)")
    elif acc > 0.05:
        print(f"\n⚠️  Model struggling ({acc*100:.1f}% accuracy)")
    else:
        print(f"\n🚨 Model STILL broken! ({acc*100:.1f}% accuracy)")
        print("\nThis suggests a deeper problem than just num_classes.")
else:
    print("\n⚠️  No validation metrics found in checkpoint")

print("\n" + "=" * 70)

# Show all epochs if more than 1
if len(checkpoints) > 1:
    print(f"\nProgress over {len(checkpoints)} epochs:")
    print(f"{'Epoch':<8} {'Accuracy':<10} {'F1':<10} {'Loss'}")
    print("-" * 40)
    
    for ckpt_path in checkpoints:
        try:
            ep = int(ckpt_path.stem.split("epoch")[1])
            c = torch.load(ckpt_path, map_location='cpu', weights_only=False)
            m = c.get('val_metrics', {})
            print(f"{ep:<8} {m.get('accuracy', 0):<10.4f} {m.get('f1', 0):<10.4f} {m.get('loss', 0):.2f}")
        except:
            pass
