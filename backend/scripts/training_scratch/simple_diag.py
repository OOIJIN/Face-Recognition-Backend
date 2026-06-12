"""Simple diagnostic to check if model is predicting correctly"""
import sys
sys.path.insert(0, '/home/ooijinshen/FYP/backend/scripts/training_scratch')

import torch
from pathlib import Path

# Check latest checkpoint
checkpoint_dir = Path("/home/ooijinshen/FYP/data/outputs_scratch")
if checkpoint_dir.exists():
    checkpoints = list(checkpoint_dir.glob("*.pth"))
    if checkpoints:
        latest = max(checkpoints, key=lambda p: p.stat().st_mtime)
        print(f"Latest checkpoint: {latest.name}")
        
        state = torch.load(latest, map_location='cpu')
        
        print("\n=== CHECKPOINT INFO ===")
        for key in state.keys():
            if key == 'head':
                # Check ArcFace head weight shape
                weight_shape = state[key]['weight'].shape
                print(f"ArcFace head weight shape: {weight_shape}")
                print(f"  -> num_classes = {weight_shape[0]}")
                print(f"  -> embedding_size = {weight_shape[1]}")
        
        # Check if we can load and test
        from iresnet import IResNet
        from arcface_head import ArcFaceHead
        
        # Try to infer num_classes from checkpoint
        num_classes = state['head']['weight'].shape[0]
        print(f"\n=== LOADING MODEL WITH {num_classes} CLASSES ===")
        
        backbone = IResNet(layers=(3, 4, 6, 3), embedding_size=512, dropout=0.3)
        head = ArcFaceHead(embedding_size=512, num_classes=num_classes)
        
        backbone.load_state_dict(state['backbone'])
        head.load_state_dict(state['head'])
        backbone.eval()
        head.eval()
        
        print("✓ Model loaded successfully")
        
        # Test predictions
        print("\n=== TESTING PREDICTIONS ===")
        with torch.no_grad():
            dummy = torch.randn(4, 3, 112, 112)
            emb = backbone(dummy)
            print(f"Embeddings: shape={emb.shape}, norm={torch.norm(emb, dim=1).mean():.3f}")
            
            # Get logits without margin
            logits = head(emb, labels=None)
            print(f"Logits: shape={logits.shape}, range=[{logits.min():.1f}, {logits.max():.1f}]")
            
            # Check predictions
            preds = torch.argmax(logits, dim=1)
            print(f"Predictions: {preds.tolist()}")
            print(f"Unique: {len(torch.unique(preds))} out of 4")
            
            if len(torch.unique(preds)) == 1:
                print("\n❌ WARNING: All predictions are the same! Model collapsed!")
            else:
                print("\n✓ Predictions are diverse")
    else:
        print("No checkpoints found")
else:
    print(f"Checkpoint directory not found: {checkpoint_dir}")
