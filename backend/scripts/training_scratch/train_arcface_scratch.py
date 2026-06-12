from __future__ import annotations

import argparse
import os
from pathlib import Path
from datetime import datetime

# Torch can try to import optional inductor/triton components at import-time.
# In some environments these components are missing/mismatched.
# Disabling inductor here prevents `ModuleNotFoundError: triton.backends` during import.
os.environ.setdefault("TORCHINDUCTOR_DISABLE", "1")
# Optional: force CPU behavior if you run into CUDA library issues.
# Set FORCE_CPU=1 to disable GPUs. Default keeps GPU behavior unchanged.
if os.getenv("FORCE_CPU", "0") == "1":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

# Some torch builds expect a newer Triton package layout that includes
# `triton.backends.compiler`. If your installed Triton doesn't provide it,
# torch can crash when it tries to create the optimizer.
# We inject a minimal stub to satisfy torch's import-time checks.
try:
    import sys
    import types

    import triton  # noqa: F401

    if "triton.backends.compiler" not in sys.modules:
        backends_mod = types.ModuleType("triton.backends")
        compiler_mod = types.ModuleType("triton.backends.compiler")

        class AttrsDescriptor:
            def __init__(self, property_values=None):
                self.property_values = property_values or {}

            @classmethod
            def from_dict(cls, d):
                arg_props = d.get("arg_properties", {}) or {}
                return cls(property_values=arg_props)

        compiler_mod.AttrsDescriptor = AttrsDescriptor
        backends_mod.compiler = compiler_mod

        sys.modules["triton.backends"] = backends_mod
        sys.modules["triton.backends.compiler"] = compiler_mod

        # Ensure attribute exists on the parent `triton` package.
        if not hasattr(triton, "backends"):
            setattr(triton, "backends", backends_mod)
except Exception:
    # If Triton isn't installed or something unexpected happens, ignore;
    # the training might still work in that environment.
    pass

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import gc

from mxnet import recordio

from recordio_dataset import (
    RecordIODataset,
    build_label_map_from_rec,
    _extract_identity,  # Needed for stratified split
)
from transforms import ArcFace112Transform
from iresnet import IResNet
from arcface_head import ArcFaceHead

# For validation metrics
from sklearn.metrics import precision_recall_fscore_support


# ------------------------------------------------------------
# Args
# ------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser("Train ArcFace from scratch on CASIA-WebFace")
    p.add_argument("--rec", type=str, default="data/casia-webface/train.rec")
    p.add_argument("--idx", type=str, default="data/casia-webface/train.idx")
    p.add_argument("--out", type=str, default="data/outputs_scratch")

    p.add_argument("--epochs", type=int, default=35)
    p.add_argument("--batch", type=int, default=48)  # Balanced for RTX 3050 with IResNet18
    p.add_argument("--workers", type=int, default=8)

    # Validation controls (the training loop expects these args)
    # On CPU/WSL, validation can dominate runtime and sometimes triggers OOM,
    # so defaults are intentionally conservative.
    p.add_argument("--val_every", type=int, default=2, help="Run validation every N epochs")
    p.add_argument(
        "--val_max_batches",
        type=int,
        default=20,
        help="Max validation batches per validation run (reduce to avoid OOM)",
    )

    p.add_argument("--emb", type=int, default=512)
    p.add_argument("--dropout", type=float, default=0.1)  # Reduced for less aggressive regularization

    p.add_argument("--s", type=float, default=48.0)  # Reduced for stability with many classes
    p.add_argument("--m", type=float, default=0.35)  # Reduced margin for easier optimization

    p.add_argument("--lr", type=float, default=0.01)  # Lower LR for 8000 classes
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--momentum", type=float, default=0.9)

    p.add_argument("--max_ids", type=int, default=None)  # Increased for better model quality
    p.add_argument("--amp", action="store_true")
    p.add_argument("--pretrained", action="store_true", help="Use ImageNet pretrained weights")

    return p.parse_args()


# ------------------------------------------------------------
# Validation Metrics
# ------------------------------------------------------------
def compute_metrics(backbone, head, criterion, dataloader, device, max_batches=None):
    """
    Compute validation metrics: accuracy, precision, recall, F1, loss.
    
    Args:
        backbone: IResNet model
        head: ArcFaceHead model
        criterion: Loss function
        dataloader: Validation dataloader
        device: Device to run on
        max_batches: Limit validation batches for speed (None = all batches)
    
    Returns:
        dict with keys: accuracy, precision, recall, f1, loss
    """
    backbone.eval()
    head.eval()
    
    all_preds = []
    all_top5_preds = []
    all_labels = []
    total_loss = 0.0
    num_batches = 0
    
    with torch.no_grad():
        for i, (imgs, labels) in enumerate(dataloader):
            if max_batches and i >= max_batches:
                break
                
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            
            emb = backbone(imgs)
            
            # For validation/inference: DO NOT apply ArcFace margin!
            # Pass labels=None to get clean cosine similarity logits
            logits = head(emb, labels=None)  # No margin for validation
            
            # Calculate loss with margin (for monitoring only)
            logits_with_margin = head(emb, labels)
            loss = criterion(logits_with_margin, labels)
            
            # Top-1 predictions (from clean logits without margin)
            preds = torch.argmax(logits, dim=1)
            
            # Top-5 predictions
            _, top5_preds = torch.topk(logits, k=5, dim=1)
            
            all_preds.append(preds.cpu())
            all_top5_preds.append(top5_preds.cpu())
            all_labels.append(labels.cpu())
            total_loss += loss.item()
            num_batches += 1
    
    all_preds = torch.cat(all_preds)
    all_top5_preds = torch.cat(all_top5_preds)
    all_labels = torch.cat(all_labels)
    
    # DEBUG: Print sample predictions and labels
    print(f"\n[DEBUG] Validation samples:")
    print(f"  First 10 predictions: {all_preds[:10].tolist()}")
    print(f"  First 10 labels:      {all_labels[:10].tolist()}")
    print(f"  Pred range: [{all_preds.min().item()}, {all_preds.max().item()}]")
    print(f"  Label range: [{all_labels.min().item()}, {all_labels.max().item()}]")
    print(f"  Unique preds: {len(torch.unique(all_preds))}")
    print(f"  Unique labels: {len(torch.unique(all_labels))}")
    
    # Calculate top-1 accuracy
    correct_top1 = (all_preds == all_labels).sum().item()
    total = len(all_labels)
    accuracy_top1 = correct_top1 / total
    
    # Calculate top-5 accuracy (FIXED: convert tensors to items)
    correct_top5 = 0
    for label, top5 in zip(all_labels, all_top5_preds):
        if label.item() in top5.tolist():
            correct_top5 += 1
    accuracy_top5 = correct_top5 / total
    
    # Calculate precision, recall, F1 (macro averaging for multiclass)
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels.numpy(), 
        all_preds.numpy(), 
        average='macro',
        zero_division=0
    )
    
    avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
    
    return {
        'accuracy': accuracy_top1,
        'accuracy_top5': accuracy_top5,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'loss': avg_loss
    }


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------
def main():
    args = parse_args()

    project_root = Path(__file__).resolve().parents[3]
    rec_path = project_root / args.rec
    idx_path = project_root / args.idx
    out_dir = project_root / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("Device:", device)
    print("rec:", rec_path)
    print("idx:", idx_path)

    # ---------------- build label map ----------------
    rec_for_map = recordio.MXIndexedRecordIO(
        str(idx_path), str(rec_path), "r"
    )

    label_map = build_label_map_from_rec(
        rec_for_map,
        max_ids=args.max_ids,
    )
    num_classes = len(label_map)

    print("num_classes (remapped):", num_classes)
    if num_classes < 2:
        raise RuntimeError("Label map construction failed.")

    # ---------------- stratified train/val/test split by class (60/20/20) ----------------
    print("Creating stratified train/validation/test split...")
    
    # First, get all keys and their labels
    temp_rec = recordio.MXIndexedRecordIO(str(idx_path), str(rec_path), "r")
    all_keys = list(temp_rec.keys)
    
    # Map each key to its label
    print("Grouping samples by class...")
    from collections import defaultdict
    label_to_keys = defaultdict(list)
    
    for k in all_keys:
        try:
            s = temp_rec.read_idx(int(k))
            header, _ = recordio.unpack(s)
            label = _extract_identity(header)
            
            # Only include if in label_map
            if label in label_map:
                mapped_label = label_map[label]
                label_to_keys[mapped_label].append(k)
        except Exception:
            continue
    
    temp_rec.close()
    
    # Stratified split: 60/20/20 for each class
    train_keys = []
    val_keys = []
    test_keys = []
    
    skipped_classes = 0
    for label, keys in label_to_keys.items():
        n = len(keys)
        
        # Skip classes with too few samples (need at least 3 for 1/1/1 split)
        if n < 3:
            skipped_classes += 1
            continue
        
        # Shuffle keys for this class
        import random
        random.shuffle(keys)
        
        # Calculate split sizes - ensure at least 1 sample in val and test
        train_size = max(1, int(0.6 * n))
        val_size = max(1, int(0.2 * n))
        
        # Adjust if we don't have enough samples
        if train_size + val_size + 1 > n:
            # For small n, ensure at least 1 in each split
            train_size = max(1, n - 2)
            val_size = 1
            # test gets the remainder (at least 1)
        
        train_keys.extend(keys[:train_size])
        val_keys.extend(keys[train_size:train_size + val_size])
        test_keys.extend(keys[train_size + val_size:])
    
    if skipped_classes > 0:
        print(f"Skipped {skipped_classes} classes with < 3 samples")
    
    # CRITICAL: Shuffle keys so validation sees all classes even with max_batches limit!
    import random
    random.shuffle(train_keys)
    random.shuffle(val_keys)
    random.shuffle(test_keys)
    
    print(f"Stratified split (60/20/20):")
    print(f"  Train:      {len(train_keys):,}")
    print(f"  Validation: {len(val_keys):,}")
    print(f"  Test:       {len(test_keys):,}")
    print(f"  Classes: {len(label_to_keys)} (each split 60/20/20)")
    
    # Training dataset (with augmentation)
    train_ds = RecordIODataset(
        rec_path=rec_path,
        idx_path=idx_path,
        transform=ArcFace112Transform(size=112, flip_prob=0.5, use_imagenet_norm=args.pretrained),
        label_map=label_map,
    )
    # Override keys with stratified train keys
    train_ds.keys = train_keys
    
    # Validation dataset (no augmentation)
    val_ds = RecordIODataset(
        rec_path=rec_path,
        idx_path=idx_path,
        transform=ArcFace112Transform(size=112, flip_prob=0.0, use_imagenet_norm=args.pretrained),  # No flip for validation
        label_map=label_map,
    )
    # Override keys with stratified val keys
    val_ds.keys = val_keys
    
    # Test dataset (no augmentation)
    test_ds = RecordIODataset(
        rec_path=rec_path,
        idx_path=idx_path,
        transform=ArcFace112Transform(size=112, flip_prob=0.0, use_imagenet_norm=args.pretrained),  # No flip for test
        label_map=label_map,
    )
    # Override keys with stratified test keys
    test_ds.keys = test_keys

    train_dl = DataLoader(
        train_ds,
        batch_size=args.batch,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=(device == "cuda"),
        drop_last=True,
        persistent_workers=(args.workers > 0),
        prefetch_factor=2,  # Reduced from 4 to save RAM
    )
    
    # Validation: fewer workers, no persistent workers to save RAM during training
    val_dl = DataLoader(
        val_ds,
        batch_size=args.batch * 2,
        shuffle=False,
        num_workers=4,  # Reduced from 8 to save RAM
        pin_memory=False,  # Disable pinned memory to save RAM
        drop_last=False,
        persistent_workers=False,  # Don't keep val workers alive — frees RAM between epochs
        prefetch_factor=2,
    )
    
    # NOTE: test_dl is NOT created here — it's created only during final evaluation
    # This saves 8 persistent worker processes (significant RAM) for the whole training run

    # ---------------- model ----------------
    # Use IResNet18 for memory efficiency (RTX 3050 with 8000 classes)
    backbone = IResNet(
        layers=(3,4,6,3),  # IResNet50 - heavier, fits in memory
        embedding_size=args.emb,
        dropout=args.dropout,
    ).to(device)
    
    # Load pretrained weights if requested
    if args.pretrained:
        print("Loading ImageNet pretrained ResNet34 weights...")
        import torchvision.models as models
        pretrained_resnet = models.resnet34(pretrained=True)
        
        # Transfer compatible weights (conv layers, BN layers)
        pretrained_dict = pretrained_resnet.state_dict()
        model_dict = backbone.state_dict()
        
        # Map pretrained keys to IResNet keys
        transfer_dict = {}
        for k, v in pretrained_dict.items():
            # Skip fc layer (we have custom bottleneck)
            if 'fc' in k:
                continue
            # Map conv1, bn1, layer1-4 (compatible between ResNet and IResNet)
            if k in model_dict and model_dict[k].shape == v.shape:
                transfer_dict[k] = v
        
        # Load transferred weights
        model_dict.update(transfer_dict)
        backbone.load_state_dict(model_dict)
        print(f"✓ Loaded {len(transfer_dict)} pretrained layers")
    
    head = ArcFaceHead(
        embedding_size=args.emb,
        num_classes=num_classes,
        s=args.s,
        m=args.m,
    ).to(device)

    # CRITICAL: No label smoothing with ArcFace! It interferes with margin-based learning
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.SGD(
        list(backbone.parameters()) + list(head.parameters()),
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.wd,
    )

    # Learning rate scheduler: warmup + cosine annealing
    # Warmup from lr*0.01 to lr over 500 iterations, then cosine decay
    warmup_iters = min(500, len(train_dl) // 2)
    total_iters = args.epochs * len(train_dl)
    
    warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=0.01,  # Start at 1% of lr
        total_iters=warmup_iters
    )
    
    main_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=total_iters - warmup_iters,
        eta_min=1e-5
    )
    
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, main_scheduler],
        milestones=[warmup_iters]
    )

    use_amp = args.amp and device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # Cache parameter list for gradient clipping (avoid recreating each iteration)
    all_params = list(backbone.parameters()) + list(head.parameters())
    
    # Better model initialization
    def init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_normal_(m.weight, gain=1.0)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)
    
    backbone.apply(init_weights)
    head.apply(init_weights)

    print(f"AMP: {use_amp} | batch={args.batch} | epochs={args.epochs}")
    print(f"Warmup iters: {warmup_iters} | Total iters: {total_iters}")

    # ---------------- early stopping setup ----------------
    best_f1 = 0.0
    best_epoch = 0
    patience = 10
    patience_counter = 0
    min_delta = 0.001

    # ---------------- training loop ----------------
    best_loss = None
    
    # Record training start time
    training_start_time = datetime.now()
    print(f"\n{'='*60}")
    print(f"Training started at: {training_start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*60}\n")

    for epoch in range(1, args.epochs + 1):
        backbone.train()
        head.train()

        pbar = tqdm(train_dl, desc=f"Epoch {epoch}/{args.epochs}")

        ema_loss = None
        ema_acc = None
        batch_times = []
        
        # IMPORTANT: calling `torch.cuda.synchronize()` every batch can drastically
        # slow training because it blocks until the GPU finishes work.
        # Only enable timing when explicitly requested.
        use_timing = (device == "cuda" and os.getenv("ARC_FACE_TIMING", "0") == "1")
        if use_timing:
            batch_start = torch.cuda.Event(enable_timing=True)
            batch_end = torch.cuda.Event(enable_timing=True)

        for batch_idx, (imgs, labels) in enumerate(pbar):
            if use_timing:
                batch_start.record()
            
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            autocast_device = "cuda" if device == "cuda" else "cpu"
            with torch.amp.autocast(autocast_device, enabled=use_amp):
                emb = backbone(imgs)
                logits = head(emb, labels)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(all_params, 5.0)
            scaler.step(optimizer)
            scaler.update()
            
            # Step scheduler per-iteration (not per-epoch) for warmup + cosine
            scheduler.step()

            with torch.no_grad():
                # Align training "accuracy" with validation:
                # validation computes preds using clean cosine logits (labels=None).
                # Using margin logits for argmax can make early top-1 accuracy
                # stay at ~0 even while the model is learning (loss decreases).
                logits_clean = head(emb, labels=None)
                pred = torch.argmax(logits_clean, dim=1)
                acc = (pred == labels).float().mean().item()

            l = loss.item()
            ema_loss = l if ema_loss is None else 0.9 * ema_loss + 0.1 * l
            ema_acc = acc if ema_acc is None else 0.9 * ema_acc + 0.1 * acc

            # Calculate batch time
            if use_timing:
                batch_end.record()
                torch.cuda.synchronize()
                batch_time = batch_start.elapsed_time(batch_end) / 1000.0  # Convert to seconds
                batch_times.append(batch_time)
                
                # Keep only last 10 batch times for moving average
                if len(batch_times) > 10:
                    batch_times.pop(0)
                
                avg_batch_time = sum(batch_times) / len(batch_times)
                samples_per_sec = args.batch / avg_batch_time
                
                pbar.set_postfix(
                    loss=f"{ema_loss:.4f}",
                    acc=f"{ema_acc:.4f}",
                    lr=f"{scheduler.get_last_lr()[0]:.4g}",
                    samp_s=f"{samples_per_sec:.1f}",
                )
            else:
                pbar.set_postfix(
                    loss=f"{ema_loss:.4f}",
                    acc=f"{ema_acc:.4f}",
                    lr=f"{scheduler.get_last_lr()[0]:.4g}",
                )

        # ---------------- validation ----------------
        # On CPU this can dominate runtime, so we make it configurable.
        if (epoch % args.val_every) == 0:
            print("\n" + "="*60)
            print(f"Validation - Epoch {epoch}/{args.epochs}")
            print("="*60)

            val_metrics = compute_metrics(
                backbone,
                head,
                criterion,
                val_dl,
                device,
                max_batches=args.val_max_batches,
            )

            # Aggressively free RAM after validation (prediction tensors can be large)
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()

            print(f"Training   - Loss: {ema_loss:.4f} | Acc: {ema_acc:.4f}")
            print(f"Validation - Loss: {val_metrics['loss']:.4f}")
            print(f"           - Top-1 Accuracy:  {val_metrics['accuracy']:.4f}")
            print(f"           - Top-5 Accuracy:  {val_metrics['accuracy_top5']:.4f}")
            print(f"           - Precision: {val_metrics['precision']:.4f}")
            print(f"           - Recall:    {val_metrics['recall']:.4f}")
            print(f"           - F1 Score:  {val_metrics['f1']:.4f}")
        else:
            # Keep variables so checkpoint logic below can still reference val_metrics.
            # We reuse last val_metrics when skipping validation.
            if epoch == 1:
                val_metrics = {"loss": float("inf"), "accuracy": 0.0, "accuracy_top5": 0.0,
                               "precision": 0.0, "recall": 0.0, "f1": 0.0}

        # ---------------- checkpoint saving ----------------
        # Only build and save checkpoint when we find a new best (saves RAM)
        if val_metrics['f1'] > best_f1 + min_delta:
            best_f1 = val_metrics['f1']
            best_epoch = epoch
            patience_counter = 0
            
            ckpt = {
                "epoch": epoch,
                "backbone": backbone.state_dict(),
                "head": head.state_dict(),
                "num_classes": num_classes,
                "emb_dim": args.emb,
                "val_metrics": val_metrics,
            }
            torch.save(ckpt, out_dir / "arcface_ir18_best.pth")
            del ckpt  # Free immediately after saving
            print(f"✓ New best F1: {best_f1:.4f} - Saved best checkpoint!")
        else:
            patience_counter += 1
            print(f"  No improvement. Patience: {patience_counter}/{patience} (Best F1: {best_f1:.4f} @ epoch {best_epoch})")

        # ---------------- early stopping ----------------
        if patience_counter >= patience:
            print("\n" + "="*60)
            print(f"Early stopping triggered after {epoch} epochs")
            print(f"Best F1: {best_f1:.4f} at epoch {best_epoch}")
            print("="*60)
            break
        
        print("="*60 + "\n")

    # Record training end time and calculate total runtime
    training_end_time = datetime.now()
    total_runtime = training_end_time - training_start_time
    
    print("\n" + "="*60)
    print("Training Complete!")
    print("="*60)
    print(f"Start Time:    {training_start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"End Time:      {training_end_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Total Runtime: {total_runtime}")
    print(f"               ({total_runtime.total_seconds() / 3600:.2f} hours)")
    print("="*60 + "\n")
    
    # ---------------- final test evaluation ----------------
    print("\n" + "="*60)
    print("Final Test Set Evaluation")
    print("="*60)
    
    # CRITICAL: Aggressive memory cleanup to avoid OOM during test evaluation
    # After training, optimizer states + gradients + activations consume significant memory
    print("Clearing GPU memory...")
    
    # Delete optimizer and scheduler first (largest memory consumers)
    del optimizer
    del scheduler
    del scaler
    
    # Delete training and validation dataloaders to free pinned memory
    del train_dl
    del val_dl
    
    # Clear cached parameters
    del all_params
    
    gc.collect()
    
    # Clear CUDA cache
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    
    print(f"✓ GPU memory cleared")
    
    # Load best model to CPU first, then move to GPU
    best_ckpt_path = out_dir / "arcface_ir18_best.pth"
    if best_ckpt_path.exists():
        print(f"Loading best model from epoch {best_epoch}...")
        best_ckpt = torch.load(best_ckpt_path, map_location='cpu')  # Load to CPU first
        backbone.load_state_dict(best_ckpt['backbone'])
        head.load_state_dict(best_ckpt['head'])
        del best_ckpt  # Free checkpoint memory immediately
        gc.collect()
    else:
        print("Using final model (best checkpoint not found)")
    
    # Evaluate on test set with reduced batch size to avoid OOM
    # Use smaller batch size than validation since memory is tight
    print("Creating test dataloader with reduced batch size...")
    test_dl_eval = DataLoader(
        test_ds,
        batch_size=args.batch,  # Use training batch size (not 2x)
        shuffle=False,
        num_workers=2,  # Reduce workers to save memory
        pin_memory=False,  # Disable pinned memory to save RAM
        drop_last=False,
    )
    
    # Evaluate on test set (limit batches to avoid OOM)
    test_metrics = compute_metrics(
        backbone, head, criterion, test_dl_eval, device, max_batches=100  # Limit to avoid OOM
    )
    
    # Clean up test dataloader
    del test_dl_eval
    
    print(f"\nTest Set Results:")
    print(f"  Loss:      {test_metrics['loss']:.4f}")
    print(f"  Accuracy:  {test_metrics['accuracy']:.4f}")
    print(f"  Precision: {test_metrics['precision']:.4f}")
    print(f"  Recall:    {test_metrics['recall']:.4f}")
    print(f"  F1 Score:  {test_metrics['f1']:.4f}")
    print("="*60)
    
    # Save test results
    test_results = {
        "test_metrics": test_metrics,
        "best_epoch": best_epoch,
        "best_f1": best_f1,
    }
    torch.save(test_results, out_dir / "test_results.pth")
    print(f"\nTest results saved to: {out_dir / 'test_results.pth'}")


if __name__ == "__main__":
    main()
