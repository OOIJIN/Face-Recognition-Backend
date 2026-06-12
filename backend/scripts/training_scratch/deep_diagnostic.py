#!/usr/bin/env python3
"""
Deep diagnostic to find why training is completely failing (0% accuracy)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import torch
import numpy as np
from mxnet import recordio

print("=" * 70)
print("DEEP DIAGNOSTIC: Why is model at 0% accuracy?")
print("=" * 70)

# Load latest checkpoint
ckpt_path = Path("/home/ooijinshen/FYP/data/outputs_speed_test/arcface_ir18_epoch10.pth")
ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)

print("\n1. CHECKING MODEL ARCHITECTURE")
print("-" * 70)

# Check model dimensions
backbone_state = ckpt['backbone']
head_state = ckpt['head']

# Get embedding dimension from backbone
fc_weight = backbone_state.get('fc.weight', backbone_state.get('bottleneck.weight'))
if fc_weight is not None:
    emb_dim = fc_weight.shape[0]
    print(f"✓ Backbone embedding dimension: {emb_dim}")
else:
    # Try to get from checkpoint metadata
    emb_dim = ckpt.get('emb_dim', 512)
    print(f"⚠️  Could not find in backbone, using from metadata: {emb_dim}")

# Get number of classes from head
head_weight = head_state['weight']
num_classes = head_weight.shape[0]
emb_dim_head = head_weight.shape[1]

print(f"✓ ArcFace head: {num_classes} classes, {emb_dim_head} embedding dim")

if emb_dim != emb_dim_head:
    print(f"🚨 CRITICAL: Dimension mismatch! Backbone: {emb_dim}, Head: {emb_dim_head}")

# Check expected vs actual
print(f"\nExpected from checkpoint metadata:")
print(f"  num_classes: {ckpt.get('num_classes', 'N/A')}")
print(f"  emb_dim: {ckpt.get('emb_dim', 'N/A')}")

if ckpt.get('num_classes') != num_classes:
    print(f"🚨 CRITICAL: Class count mismatch!")

print("\n2. CHECKING LABEL DISTRIBUTION")
print("-" * 70)

# Load a batch from validation
try:
    from recordio_dataset import RecordIODataset, build_label_map_from_rec
    from transforms import ArcFace112Transform
    
    project_root = Path("/home/ooijinshen/FYP")
    rec_path = project_root / "data/casia-webface/train.rec"
    idx_path = project_root / "data/casia-webface/train.idx"
    
    # Build label map same way as training
    rec = recordio.MXIndexedRecordIO(str(idx_path), str(rec_path), "r")
    label_map = build_label_map_from_rec(rec, max_ids=None)  # None = use all classes
    print(f"✓ Label map built: {len(label_map)} classes")
    
    if len(label_map) != num_classes:
        print(f"🚨 CRITICAL: Label map has {len(label_map)} classes but model has {num_classes}!")
        print(f"   This means predictions will ALWAYS be wrong!")
    
    # Sample some data
    ds = RecordIODataset(
        rec_path=rec_path,
        idx_path=idx_path,
        transform=ArcFace112Transform(size=112, flip_prob=0.0),
        label_map=label_map,
    )
    
    print(f"✓ Dataset size: {len(ds):,} samples")
    
    # Check label range
    sample_labels = []
    for i in range(min(100, len(ds))):
        try:
            _, label = ds[i]
            sample_labels.append(label.item())
        except:
            pass
    
    if sample_labels:
        print(f"✓ Sample labels (100 samples):")
        print(f"   Min: {min(sample_labels)}, Max: {max(sample_labels)}")
        print(f"   Unique: {len(set(sample_labels))}")
        
        if max(sample_labels) >= num_classes:
            print(f"🚨 CRITICAL: Label {max(sample_labels)} >= num_classes {num_classes}!")
            print(f"   Model can't predict labels outside its class range!")

except Exception as e:
    print(f"❌ Error checking labels: {e}")

print("\n3. CHECKING MODEL PREDICTIONS")
print("-" * 70)

try:
    from iresnet import IResNet
    from arcface_head import ArcFaceHead
    
    # Load model
    backbone = IResNet(layers=(3, 4, 6, 3), embedding_size=emb_dim, dropout=0.0)
    head = ArcFaceHead(embedding_size=emb_dim, num_classes=num_classes)
    
    backbone.load_state_dict(ckpt['backbone'])
    head.load_state_dict(ckpt['head'])
    backbone.eval()
    head.eval()
    
    # Test with random input
    dummy_input = torch.randn(4, 3, 112, 112)
    
    with torch.no_grad():
        emb = backbone(dummy_input)
        print(f"✓ Embeddings shape: {emb.shape}")
        print(f"  Norm: {torch.norm(emb, dim=1).mean():.3f} (should be ~1.0)")
        
        logits = head(emb, labels=None)
        print(f"✓ Logits shape: {logits.shape}")
        print(f"  Range: [{logits.min():.2f}, {logits.max():.2f}]")
        print(f"  Mean: {logits.mean():.2f}")
        
        preds = torch.argmax(logits, dim=1)
        print(f"✓ Predictions: {preds.tolist()}")
        print(f"  Unique: {len(torch.unique(preds))} out of 4")
        
        if len(torch.unique(preds)) == 1:
            print(f"🚨 WARNING: Model predicts same class for all inputs!")
        
        # Check if predictions are in valid range
        if preds.max() >= num_classes:
            print(f"🚨 CRITICAL: Prediction {preds.max()} >= num_classes {num_classes}!")

except Exception as e:
    print(f"❌ Error testing model: {e}")
    import traceback
    traceback.print_exc()

print("\n4. DIAGNOSIS SUMMARY")
print("=" * 70)

issues_found = []

if len(label_map) != num_classes:
    issues_found.append("❌ LABEL MAP MISMATCH: This is the likely cause!")
    issues_found.append(f"   Label map: {len(label_map)} classes")
    issues_found.append(f"   Model head: {num_classes} classes")
    issues_found.append("   FIX: Retrain with consistent class count")

if emb_dim != emb_dim_head:
    issues_found.append("❌ EMBEDDING DIMENSION MISMATCH")
    issues_found.append("   FIX: Rebuild model with correct dimensions")

if max(sample_labels) >= num_classes:
    issues_found.append("❌ LABELS OUT OF RANGE")
    issues_found.append("   Some labels are >= model's num_classes")
    issues_found.append("   FIX: Rebuild label map correctly")

if issues_found:
    print("\n🚨 CRITICAL ISSUES FOUND:\n")
    for issue in issues_found:
        print(issue)
else:
    print("\n✓ No obvious issues found. Problem might be:")
    print("  - Learning rate too high (check training logs)")
    print("  - Batch size too large (gradient averaging issue)")
    print("  - Data augmentation problem")

print("\n" + "=" * 70)
