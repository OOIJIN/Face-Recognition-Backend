#!/usr/bin/env python3
"""
GPU Memory Profiling: Find optimal batch size for ArcFace training
Tests different batch sizes to find maximum GPU can handle with mixed precision.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import torch
import torch.nn as nn
from iresnet import IResNet
from arcface_head import ArcFaceHead

def profile_batch_size(batch_size, num_classes=8000, emb_size=512, use_amp=True):
    """
    Test if a given batch size fits in GPU memory.
    
    Returns:
        dict with keys: success, peak_memory_mb, error_msg
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    if device == "cpu":
        return {"success": False, "peak_memory_mb": 0, "error_msg": "No CUDA device"}
    
    # Clear cache
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    
    try:
        # Create models
        backbone = IResNet(
            layers=(3, 4, 6, 3),  # IResNet34
            embedding_size=emb_size,
            dropout=0.0
        ).to(device)
        
        head = ArcFaceHead(
            embedding_size=emb_size,
            num_classes=num_classes,
            s=64.0,
            m=0.5
        ).to(device)
        
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.SGD(
            list(backbone.parameters()) + list(head.parameters()),
            lr=0.1,
            momentum=0.9,
            weight_decay=5e-4
        )
        
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        
        # Simulate training step
        backbone.train()
        head.train()
        
        # Create dummy batch
        imgs = torch.randn(batch_size, 3, 112, 112, device=device)
        labels = torch.randint(0, num_classes, (batch_size,), device=device)
        
        # Forward + backward pass
        optimizer.zero_grad(set_to_none=True)
        
        with torch.amp.autocast("cuda", enabled=use_amp):
            emb = backbone(imgs)
            logits = head(emb, labels)
            loss = criterion(logits, labels)
        
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        
        # Measure peak memory
        peak_memory = torch.cuda.max_memory_allocated() / (1024 ** 2)  # MB
        
        # Cleanup
        del backbone, head, criterion, optimizer, scaler, imgs, labels, emb, logits, loss
        torch.cuda.empty_cache()
        
        return {
            "success": True,
            "peak_memory_mb": peak_memory,
            "error_msg": None
        }
        
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            # Cleanup on OOM
            torch.cuda.empty_cache()
            return {
                "success": False,
                "peak_memory_mb": 0,
                "error_msg": "OOM"
            }
        else:
            return {
                "success": False,
                "peak_memory_mb": 0,
                "error_msg": str(e)
            }
    except Exception as e:
        return {
            "success": False,
            "peak_memory_mb": 0,
            "error_msg": str(e)
        }


def main():
    print("=" * 80)
    print("GPU Memory Profiling: Finding Optimal Batch Size")
    print("=" * 80)
    
    if not torch.cuda.is_available():
        print("❌ No CUDA device available!")
        return
    
    device_name = torch.cuda.get_device_name(0)
    total_memory = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)  # GB
    
    print(f"\n📊 GPU Info:")
    print(f"  Device: {device_name}")
    print(f"  Total Memory: {total_memory:.2f} GB")
    
    # Test configuration
    num_classes = 8000
    emb_size = 512
    use_amp = True
    
    print(f"\n⚙️  Test Configuration:")
    print(f"  Model: IResNet34")
    print(f"  Classes: {num_classes:,}")
    print(f"  Embedding: {emb_size}")
    print(f"  AMP: {use_amp}")
    
    # Batch sizes to test (exponential growth)
    batch_sizes = [8, 16, 24, 32, 48, 64, 96, 128, 192, 256]
    
    print(f"\n🧪 Testing batch sizes: {batch_sizes}")
    print("-" * 80)
    
    results = []
    max_working_batch = None
    
    for batch_size in batch_sizes:
        print(f"\nTesting batch_size={batch_size}...", end=" ", flush=True)
        
        result = profile_batch_size(
            batch_size=batch_size,
            num_classes=num_classes,
            emb_size=emb_size,
            use_amp=use_amp
        )
        
        result['batch_size'] = batch_size
        results.append(result)
        
        if result['success']:
            max_working_batch = batch_size
            print(f"✅ OK - Peak memory: {result['peak_memory_mb']:.0f} MB")
        else:
            if result['error_msg'] == "OOM":
                print(f"❌ OOM")
                # Stop testing larger batches after OOM
                break
            else:
                print(f"❌ Error: {result['error_msg']}")
    
    print("\n" + "=" * 80)
    print("📋 Summary")
    print("=" * 80)
    
    if max_working_batch:
        print(f"\n✅ Maximum working batch size: {max_working_batch}")
        
        # Find memory usage for max batch
        max_result = next(r for r in results if r['batch_size'] == max_working_batch)
        print(f"   Peak memory: {max_result['peak_memory_mb']:.0f} MB ({max_result['peak_memory_mb']/1024:.2f} GB)")
        
        # Recommend 80% of max for safety
        recommended_batch = max_working_batch
        if max_working_batch >= 64:
            recommended_batch = 64  # Good balance for ArcFace
        elif max_working_batch >= 48:
            recommended_batch = 48
        elif max_working_batch >= 32:
            recommended_batch = 32
        
        print(f"\n💡 Recommended batch size: {recommended_batch}")
        print(f"   Reason: Balance between memory safety and training stability")
        
        if recommended_batch < 32:
            print(f"\n⚠️  WARNING: Batch size \u003c 32 may cause ArcFace training collapse!")
            print(f"   With {num_classes:,} classes, you need batch_size >= 32 for stable training")
            print(f"\n   Recommendations:")
            print(f"   1. Reduce number of classes: --max_ids 4000 or --max_ids 2000")
            print(f"   2. Use gradient accumulation (simulate larger batches)")
            print(f"   3. Reduce model size (use IResNet18 instead of IResNet34)")
        
        print(f"\n📝 Suggested training command:")
        print(f"   python train_arcface_scratch.py \\")
        print(f"     --rec data/casia-webface/train.rec \\")
        print(f"     --idx data/casia-webface/train.idx \\")
        print(f"     --out data/outputs_final \\")
        print(f"     --max_ids {num_classes} \\")
        print(f"     --batch {recommended_batch} \\")
        print(f"     --workers 8 \\")
        print(f"     --epochs 20 \\")
        print(f"     --amp")
        
    else:
        print(f"\n❌ No working batch size found!")
        print(f"   Even batch_size=8 failed. Possible issues:")
        print(f"   - GPU out of memory")
        print(f"   - Model too large")
        print(f"   - System memory issues")
    
    print("\n" + "=" * 80)
    
    # Detailed results table
    print("\n📊 Detailed Results:")
    print("-" * 80)
    print(f"{'Batch Size':>12} | {'Status':>10} | {'Memory (MB)':>12} | {'Memory (GB)':>12}")
    print("-" * 80)
    
    for r in results:
        status = "✅ OK" if r['success'] else "❌ " + (r['error_msg'] or "Failed")
        mem_mb = f"{r['peak_memory_mb']:.0f}" if r['success'] else "N/A"
        mem_gb = f"{r['peak_memory_mb']/1024:.2f}" if r['success'] else "N/A"
        print(f"{r['batch_size']:>12} | {status:>10} | {mem_mb:>12} | {mem_gb:>12}")
    
    print("-" * 80)


if __name__ == "__main__":
    main()
