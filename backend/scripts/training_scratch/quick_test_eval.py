"""
Quick script to run test evaluation on saved checkpoint without re-training
"""
import sys
sys.path.insert(0, '/home/ooijinshen/FYP/backend/scripts/training_scratch')

import torch
from pathlib import Path
from torch.utils.data import DataLoader
from mxnet import recordio

from recordio_dataset import RecordIODataset, build_label_map_from_rec
from transforms import ArcFace112Transform
from iresnet import IResNet
from arcface_head import ArcFaceHead
from train_arcface_scratch import compute_metrics

# Paths
project_root = Path('/home/ooijinshen/FYP')
rec_path = project_root / 'data/casia-webface/train.rec'
idx_path = project_root / 'data/casia-webface/train.idx'
checkpoint_path = project_root / 'data/outputs_scratch/arcface_ir18_best.pth'

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Device: {device}")
print(f"Loading checkpoint: {checkpoint_path}")

# Load checkpoint to get config
if not checkpoint_path.exists():
    print(f"ERROR: Checkpoint not found: {checkpoint_path}")
    print("\nAvailable checkpoints:")
    import os
    for f in os.listdir(project_root / 'data/outputs_scratch'):
        if f.endswith('.pth'):
            print(f"  - {f}")
    sys.exit(1)

checkpoint = torch.load(checkpoint_path, map_location=device)
num_classes = checkpoint['num_classes']
emb_dim = checkpoint['emb_dim']

print(f"Num classes: {num_classes}")
print(f"Embedding dim: {emb_dim}")
print(f"Checkpoint epoch: {checkpoint.get('epoch', 'unknown')}")

# Build label map
rec_for_map = recordio.MXIndexedRecordIO(str(idx_path), str(rec_path), 'r')
label_map = build_label_map_from_rec(rec_for_map, max_ids=None)

# Create test dataset (you'll need to recreate the test split - simplified version here)
# For quick test, just use a subset
test_ds = RecordIODataset(
    rec_path=rec_path,
    idx_path=idx_path,
    transform=ArcFace112Transform(size=112, flip_prob=0.0),
    label_map=label_map,
)

# Use first 10000 samples as quick test
test_ds.keys = list(test_ds.keys)[:10000]

test_dl = DataLoader(
    test_ds,
    batch_size=96,  # 2x larger since no gradients
    shuffle=False,
    num_workers=4,
    pin_memory=(device == 'cuda'),
)

# Create model
backbone = IResNet(
    layers=(3, 4, 6, 3),  # IResNet34
    embedding_size=emb_dim,
    dropout=0.3,
).to(device)

head = ArcFaceHead(
    embedding_size=emb_dim,
    num_classes=num_classes,
    s=32.0,
    m=0.35,
).to(device)

# Load weights
backbone.load_state_dict(checkpoint['backbone'])
head.load_state_dict(checkpoint['head'])

print("\nRunning test evaluation...")
criterion = torch.nn.CrossEntropyLoss()

# Evaluate with limited batches to avoid OOM
test_metrics = compute_metrics(
    backbone, head, criterion, test_dl, device, max_batches=100
)

print("\n" + "="*60)
print("Test Set Results (100 batches sample)")
print("="*60)
print(f"  Loss:            {test_metrics['loss']:.4f}")
print(f"  Top-1 Accuracy:  {test_metrics['accuracy']:.4f}")
print(f"  Top-5 Accuracy:  {test_metrics['accuracy_top5']:.4f}")
print(f"  Precision:       {test_metrics['precision']:.4f}")
print(f"  Recall:          {test_metrics['recall']:.4f}")
print(f"  F1 Score:        {test_metrics['f1']:.4f}")
print("="*60)
