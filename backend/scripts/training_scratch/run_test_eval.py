#!/usr/bin/env python3
"""
Run test evaluation on best checkpoint - completely separate from training.
This ensures fresh memory state and avoids OOM issues.

Usage:
    python run_test_eval.py --checkpoint data/outputs_scratch/arcface_ir18_best.pth
"""
import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from mxnet import recordio

from recordio_dataset import RecordIODataset, build_label_map_from_rec, _extract_identity
from transforms import ArcFace112Transform
from iresnet import IResNet
from arcface_head import ArcFaceHead
from train_arcface_scratch import compute_metrics


def parse_args():
    p = argparse.ArgumentParser("Run test evaluation on saved checkpoint")
    p.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint file")
    p.add_argument("--rec", type=str, default="data/casia-webface/train.rec")
    p.add_argument("--idx", type=str, default="data/casia-webface/train.idx")
    p.add_argument("--batch", type=int, default=96, help="Batch size for evaluation")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--max_batches", type=int, default=None, help="Limit batches for quick test")
    p.add_argument("--full_test", action="store_true", help="Evaluate on full test set (may OOM)")
    return p.parse_args()


def main():
    args = parse_args()
    
    project_root = Path(__file__).resolve().parents[3]
    rec_path = project_root / args.rec
    idx_path = project_root / args.idx
    checkpoint_path = project_root / args.checkpoint
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    print("="*60)
    print("Test Set Evaluation")
    print("="*60)
    print(f"Device: {device}")
    print(f"Checkpoint: {checkpoint_path}")
    
    if not checkpoint_path.exists():
        print(f"ERROR: Checkpoint not found: {checkpoint_path}")
        sys.exit(1)
    
    # Load checkpoint
    print("\nLoading checkpoint...")
    checkpoint = torch.load(checkpoint_path, map_location='cpu')  # Load to CPU first
    num_classes = checkpoint['num_classes']
    emb_dim = checkpoint['emb_dim']
    best_epoch = checkpoint.get('epoch', 'unknown')
    
    print(f"  Epoch: {best_epoch}")
    print(f"  Num classes: {num_classes}")
    print(f"  Embedding dim: {emb_dim}")
    
    # Build label map
    print("\nBuilding label map...")
    rec_for_map = recordio.MXIndexedRecordIO(str(idx_path), str(rec_path), 'r')
    label_map = build_label_map_from_rec(rec_for_map, max_ids=None)
    print(f"  Label map size: {len(label_map)}")
    
    # Recreate test split (same logic as training script)
    print("\nRecreating test split...")
    temp_rec = recordio.MXIndexedRecordIO(str(idx_path), str(rec_path), "r")
    all_keys = list(temp_rec.keys)
    
    from collections import defaultdict
    label_to_keys = defaultdict(list)
    
    for k in all_keys:
        try:
            s = temp_rec.read_idx(int(k))
            header, _ = recordio.unpack(s)
            label = _extract_identity(header)
            
            if label in label_map:
                mapped_label = label_map[label]
                label_to_keys[mapped_label].append(k)
        except Exception:
            continue
    
    temp_rec.close()
    
    # Stratified split: 60/20/20
    test_keys = []
    for label, keys in label_to_keys.items():
        n = len(keys)
        if n < 3:
            continue
        
        import random
        random.shuffle(keys)
        
        train_size = max(1, int(0.6 * n))
        val_size = max(1, int(0.2 * n))
        
        if train_size + val_size + 1 > n:
            train_size = max(1, n - 2)
            val_size = 1
        
        test_keys.extend(keys[train_size + val_size:])
    
    # Shuffle test keys
    import random
    random.shuffle(test_keys)
    
    print(f"  Test samples: {len(test_keys):,}")
    
    # Create test dataset
    test_ds = RecordIODataset(
        rec_path=rec_path,
        idx_path=idx_path,
        transform=ArcFace112Transform(size=112, flip_prob=0.0),
        label_map=label_map,
    )
    test_ds.keys = test_keys
    
    test_dl = DataLoader(
        test_ds,
        batch_size=args.batch,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=(device == 'cuda'),
        drop_last=False,
    )
    
    # Create model
    print("\nCreating model...")
    backbone = IResNet(
        layers=(2, 2, 2, 2),  # IResNet18
        embedding_size=emb_dim,
        dropout=0.3,
    )
    
    head = ArcFaceHead(
        embedding_size=emb_dim,
        num_classes=num_classes,
        s=32.0,
        m=0.35,
    )
    
    # Load weights
    backbone.load_state_dict(checkpoint['backbone'])
    head.load_state_dict(checkpoint['head'])
    
    # Move to device AFTER loading weights
    backbone = backbone.to(device)
    head = head.to(device)
    
    # Clear checkpoint from memory
    del checkpoint
    if device == 'cuda':
        torch.cuda.empty_cache()
    
    print("✓ Model loaded")
    
    # Run evaluation
    print("\nRunning test evaluation...")
    criterion = nn.CrossEntropyLoss()
    
    max_batches = None if args.full_test else (args.max_batches or 100)
    if max_batches:
        print(f"  Limiting to {max_batches} batches to avoid OOM")
    
    test_metrics = compute_metrics(
        backbone, head, criterion, test_dl, device, max_batches=max_batches
    )
    
    # Print results
    print("\n" + "="*60)
    print("Test Set Results")
    print("="*60)
    print(f"  Loss:            {test_metrics['loss']:.4f}")
    print(f"  Top-1 Accuracy:  {test_metrics['accuracy']:.4f}")
    print(f"  Top-5 Accuracy:  {test_metrics['accuracy_top5']:.4f}")
    print(f"  Precision:       {test_metrics['precision']:.4f}")
    print(f"  Recall:          {test_metrics['recall']:.4f}")
    print(f"  F1 Score:        {test_metrics['f1']:.4f}")
    print("="*60)
    
    # Save results
    output_dir = checkpoint_path.parent
    results_path = output_dir / 'test_results.pth'
    torch.save({
        'test_metrics': test_metrics,
        'checkpoint_path': str(checkpoint_path),
        'epoch': best_epoch,
    }, results_path)
    print(f"\n✓ Results saved to: {results_path}")


if __name__ == '__main__':
    main()
