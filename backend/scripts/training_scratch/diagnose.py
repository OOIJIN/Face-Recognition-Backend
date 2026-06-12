"""
Quick diagnostic script to check why accuracy might be 0%.
Run this while training to inspect model state.
"""
import torch
import torch.nn.functional as F
from pathlib import Path

# Load latest checkpoint if it exists
checkpoint_dir = Path("data/outputs_scratch/checkpoints")
if checkpoint_dir.exists():
    checkpoints = list(checkpoint_dir.glob("*.pth"))
    if checkpoints:
        latest = max(checkpoints, key=lambda p: p.stat().st_mtime)
        print(f"Loading checkpoint: {latest}")
        
        state = torch.load(latest, map_location='cpu')
        
        # Check what's in the checkpoint
        print("\nCheckpoint contains:")
        for key in state.keys():
            if isinstance(state[key], torch.Tensor):
                print(f"  {key}: shape {state[key].shape}")
            else:
                print(f"  {key}: {type(state[key])}")
        
        # Load models
        from iresnet import IResNet
        from arcface_head import ArcFaceHead
        
        backbone = IResNet(layers=(3, 4, 6, 3), embedding_size=512, dropout=0.3)
        head = ArcFaceHead(embedding_size=512, num_classes=10572)
        
        backbone.load_state_dict(state['backbone'])
        head.load_state_dict(state['head'])
        backbone.eval()
        head.eval()
        
        print("\nModel loaded successfully!")
        
        # Test with random input
        print("\nTesting with random input...")
        batch_size = 4
        dummy_input = torch.randn(batch_size, 3, 112, 112)
        dummy_labels = torch.randint(0, 10572, (batch_size,))
        
        with torch.no_grad():
            # Get embeddings
            emb = backbone(dummy_input)
            print(f"Embeddings shape: {emb.shape}")
            print(f"Embeddings norm: {torch.norm(emb, dim=1)}")  # Should be ~1.0
            
            # Get logits WITHOUT margin (for validation)
            logits_no_margin = head(emb, labels=None)
            print(f"\nLogits (no margin) shape: {logits_no_margin.shape}")
            print(f"Logits range: [{logits_no_margin.min():.2f}, {logits_no_margin.max():.2f}]")
            print(f"Logits mean: {logits_no_margin.mean():.2f}")
            
            # Get top-5 predictions
            _, top5 = torch.topk(logits_no_margin, k=5, dim=1)
            print(f"\nTop-5 predictions for first sample:")
            print(f"  {top5[0].tolist()}")
            
            # Check if predictions are diverse
            all_preds = torch.argmax(logits_no_margin, dim=1)
            unique_preds = torch.unique(all_preds)
            print(f"\nTop-1 predictions: {all_preds.tolist()}")
            print(f"Unique predictions: {len(unique_preds)} out of {batch_size}")
            
            # Get logits WITH margin (for training)
            logits_with_margin = head(emb, labels=dummy_labels)
            print(f"\nLogits (with margin) range: [{logits_with_margin.min():.2f}, {logits_with_margin.max():.2f}]")
            
            # Check margin effect on target class
            for i in range(batch_size):
                target_idx = dummy_labels[i].item()
                logit_no_margin = logits_no_margin[i, target_idx].item()
                logit_with_margin = logits_with_margin[i, target_idx].item()
                diff = logit_no_margin - logit_with_margin
                print(f"Sample {i}, target class {target_idx}: no_margin={logit_no_margin:.2f}, with_margin={logit_with_margin:.2f}, diff={diff:.2f}")
        
        print("\n✅ Diagnostic complete!")
        print("\nExpected behavior:")
        print("  - Embeddings norm ≈ 1.0 (normalized)")
        print("  - Logits range: roughly [-64, 64] (scale s=64)")
        print("  - Margin should reduce target class logit by ~10-20")
        print("  - Predictions should be diverse early in training")
        
    else:
        print("No checkpoints found yet. Wait for epoch 1 to complete.")
else:
    print(f"Checkpoint directory not found: {checkpoint_dir}")
