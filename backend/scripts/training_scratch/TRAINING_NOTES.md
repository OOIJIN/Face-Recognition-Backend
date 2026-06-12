# ArcFace Training Configuration Notes

## Critical Fixes Applied (2026-02-14)

### Problem: Model Collapse at 0% Accuracy
Even with batch_size=64, models was predicting only 1-2 classes out of 8000.

### Root Causes Identified

1. **Memory Constraints**
   - RTX 3050 runs OOM with batch_size=64 + IResNet34 + 8000 classes
   - Process killed during epoch 3

2. **Learning Rate Too High**
   - `lr=0.1` causes gradient explosion with 8000-class ArcFace
   - Need lower LR for stable convergence

3. **Label Smoothing Incompatible**
   - `CrossEntropyLoss(label_smoothing=0.1)` conflicts with ArcFace margins
   - ArcFace already applies angular margin - smoothing disrupts this

4. **Scale Parameter Too Aggressive**
   - `s=64` amplifies logits excessively
   - Combined with high LR, causes instability

5. **Margin Too Large**
   - `m=0.5` makes optimization difficult with 8000 classes
   - Smaller margin easier to optimize

### Fixes Applied

| Parameter | Old Value | New Value | Reason |
|-----------|-----------|-----------|--------|
| Model | IResNet34 (3,4,6,3) | IResNet18 (2,2,2,2) | Reduce memory usage |
| Batch Size | 32 → 64 | 48 | Balance memory and class diversity |
| Learning Rate | 0.1 | 0.01 | Prevent gradient explosion |
| Scale (s) | 64.0 | 32.0 | Reduce logit amplification |
| Margin (m) | 0.5 | 0.35 | Easier optimization |
| Label Smoothing | 0.1 | 0.0 (removed) | ArcFace incompatibility |

### Expected Behavior

With these fixes:
- ✅ Training should show **increasing accuracy** (not 0%)
- ✅ Validation should predict **hundreds/thousands** of unique classes (not 1-2)
- ✅ Memory usage should stay under RTX 3050 limits
- ✅ Loss should decrease smoothly without spikes

### Training Command

```bash
python train_arcface_scratch.py \
  --rec data/casia-webface/train.rec \
  --idx data/casia-webface/train.idx \
  --out data/outputs_final \
  --max_ids 8000 \
  --batch 48 \
  --workers 8 \
  --epochs 20 \
  --amp
```

### Monitoring Points

Watch for these indicators of healthy training:

1. **Training accuracy**: Should be > 0% after first epoch
2. **Unique predictions**: Should be hundreds of classes, not single digits
3. **Loss**: Should decrease steadily (40+ → 20 → 10 → 5)
4. **Memory**: Should not OOM with batch_size=48

### If Still Collapsing

If model still shows 0% accuracy or predicts only 1-2 classes:

1. **Reduce number of classes**:
   ```bash
   --max_ids 4000  # Instead of 8000
   ```

2. **Further reduce learning rate**:
   ```bash
   --lr 0.005  # Half again
   ```

3. **Increase warmup**:
   Modify code to use `warmup_iters = 1000` instead of 500

### References

- ArcFace paper recommends `s=30-64`, `m=0.35-0.5`
- Label smoothing should NOT be used with margin-based losses
- Batch size should cover at least 0.5% of total classes for diversity
