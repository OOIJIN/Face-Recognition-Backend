#!/usr/bin/env python3
"""Check training metrics from checkpoints"""
import sys
from pathlib import Path

# Add to path
sys.path.insert(0, str(Path(__file__).parent))

try:
    import torch
    
    print("=" * 60)
    print("TRAINING METRICS ANALYSIS")
    print("=" * 60)
    
    ckpt_dir = Path("/home/ooijinshen/FYP/data/outputs_speed_test")
    
    if not ckpt_dir.exists():
        print(f"ERROR: Directory not found: {ckpt_dir}")
        sys.exit(1)
    
    checkpoints = sorted(ckpt_dir.glob("arcface_ir18_epoch*.pth"))
    
    if not checkpoints:
        print(f"ERROR: No checkpoints found in {ckpt_dir}")
        sys.exit(1)
    
    print(f"\nFound {len(checkpoints)} checkpoints\n")
    print(f"{'Epoch':<7} {'Acc':<8} {'Top-5':<8} {'F1':<8} {'Loss':<8} {'Status'}")
    print("-" * 60)
    
    best_f1 = -1
    best_epoch = 0
    no_improvement_count = 0
    
    for ckpt_path in checkpoints:
        try:
            epoch_num = int(ckpt_path.stem.split("epoch")[1])
            ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
            
            metrics = ckpt.get('val_metrics', {})
            acc = metrics.get('accuracy', 0.0)
            acc_top5 = metrics.get('accuracy_top5', 0.0)
            f1 = metrics.get('f1', 0.0)
            loss = metrics.get('loss', 0.0)
            
            # Track improvement
            status = ""
            if f1 > best_f1:
                best_f1 = f1
                best_epoch = epoch_num
                no_improvement_count = 0
                status = "✓ BEST"
            else:
                no_improvement_count += 1
                status = f"({no_improvement_count}/10 patience)"
            
            print(f"{epoch_num:<7} {acc:<8.4f} {acc_top5:<8.4f} {f1:<8.4f} {loss:<8.2f} {status}")
            
        except Exception as e:
            print(f"ERROR loading {ckpt_path.name}: {e}")
    
    print("-" * 60)
    print(f"\nBest F1 Score: {best_f1:.4f} at epoch {best_epoch}")
    
    if no_improvement_count >= 10:
        print(f"\n⚠️  Early stopping triggered: {no_improvement_count} epochs without improvement")
    
    print("\n" + "=" * 60)
    
    # Check what happened
    if best_f1 < 0.1:
        print("🚨 CRITICAL: Very low F1 score - model not learning!")
        print("\nPossible causes:")
        print("  1. Learning rate too high/low")
        print("  2. Label mapping issue")
        print("  3. Data loading problem")
        print("  4. Model initialization issue")
    elif best_f1 < 0.3:
        print("⚠️  WARNING: Low F1 score - poor performance")
        print("\nPossible causes:")
        print("  1. Need more epochs")
        print("  2. Learning rate needs tuning")
        print("  3. Insufficient data augmentation")
    elif no_improvement_count >= 10:
        print("ℹ️  Training stopped due to early stopping (patience=10)")
        print(f"   Best model saved at epoch {best_epoch}")
    
except ImportError:
    print("ERROR: PyTorch not installed. Run this from conda environment:")
    print("  conda activate backend_env")
    print("  python check_training_metrics.py")
except Exception as e:
    print(f"ERROR: {e}")
    import traceback
    traceback.print_exc()
