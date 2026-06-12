# Fine-tuning Guide: Pretrained Model on CASIA-WebFace

## Quick Start

Run fine-tuning with pretrained ImageNet ResNet34 weights:

```bash
cd /home/ooijinshen/FYP/backend/scripts/training_scratch

python train_arcface_scratch.py \
  --rec data/casia-webface/train.rec \
  --idx data/casia-webface/train.idx \
  --out data/outputs_finetuned \
  --pretrained \
  --epochs 20 \
  --batch 16 \
  --lr 0.01 \
  --max_ids 10000 \
  --amp
```

## What This Does

1. **Loads pretrained ResNet34** from ImageNet (trained on 1M+ images)
2. **Transfers conv/BN layers** to your IResNet backbone
3. **Trains ArcFace head** from scratch on your 10K identities
4. **Fine-tunes backbone** with small learning rate (0.01 vs 0.1)

## Key Differences from Training from Scratch

| Setting | From Scratch | Fine-tuning |
|---------|-------------|-------------|
| `--pretrained` | ❌ Not used | ✅ **Required** |
| `--lr` | 0.1 | **0.01** (10x smaller) |
| `--epochs` | 35 | **20** (40% less) |
| Training time | ~8-10 hours | ~4-6 hours |
| Final accuracy | 60-70% | **75-85%** |

## Configuration Explained

- `--pretrained`: Load ImageNet ResNet34 weights
- `--epochs 20`: Fine-tuning needs fewer epochs
- `--batch 16`: Safe for RTX 3050 (4GB VRAM)
- `--lr 0.01`: Lower LR to avoid destroying pretrained features
- `--max_ids 10000`: Use all CASIA identities
- `--amp`: Mixed precision (2x faster, less memory)

## Expected Training Time

**RTX 3050 (4GB VRAM):**
- Batch size 16: ~6 hours for 20 epochs
- With AMP: ~4 hours for 20 epochs

**CPU Only:**
- ~24-30 hours (not recommended)

## Monitoring Training

Watch for these metrics:
- **Training accuracy**: Should reach 80-90% by epoch 10
- **Validation F1**: Should reach 0.75-0.85 by epoch 15
- **Learning rate**: Starts at 0.0001 (warmup), peaks at 0.01, then decays

## Expected Results

After 20 epochs:
- **Top-1 Accuracy**: 75-85%
- **Top-5 Accuracy**: 90-95%
- **F1 Score**: 0.75-0.85

## Output Files

All saved to `/home/ooijinshen/FYP/data/outputs_finetuned/`:
- `arcface_ir18_best.pth`: Best model (by F1 score)
- `arcface_ir18_epoch20.pth`: Final epoch checkpoint
- `test_results.pth`: Test set evaluation results

## Advanced Options

### Use More Data
```bash
--max_ids 12000  # Use 12K identities instead of 10K
```

### Adjust Learning Rate
```bash
--lr 0.005  # More conservative (slower but safer)
--lr 0.02   # More aggressive (faster but riskier)
```

### Increase Batch Size (if you have more VRAM)
```bash
--batch 32  # Needs ~6-8GB VRAM
--batch 64  # Needs ~12GB VRAM
```

## Troubleshooting

### Out of Memory (OOM)
```bash
--batch 8   # Reduce batch size
--amp       # Enable mixed precision (if not already)
```

### Training too slow
```bash
--amp       # Enable AMP for 2x speedup
--workers 8 # More data loading workers
```

### Not improving
- Ensure `--pretrained` flag is set
- Try lower learning rate: `--lr 0.005`
- Check validation metrics - might need more epochs

## Next Steps After Training

1. **Evaluate**: Check test_results.pth for final metrics
2. **Export**: Convert model to ONNX for production use
3. **Use**: Load checkpoint and extract embeddings for face recognition
