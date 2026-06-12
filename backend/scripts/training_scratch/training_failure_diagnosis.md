# Training Failure: Model Collapse Diagnosis

## Problem

After 3 epochs of training:
- **Training accuracy**: 0.0000%
- **Validation accuracy**: 0.0000%  
- **Model predictions**: Only 7 unique classes out of 10,000
- **Most predicted class**: 9957 (appears in 9 out of 10 samples)

## Root Cause Analysis

### Issue 1: ArcFace Parameters Too Aggressive

Current settings:
```python
s = 64.0  # Scale
m = 0.5   # Margin (28.6 degrees)
```

**Problem**: With 10,000 classes and pretrained features not yet fine-tuned, the margin of 0.5 is too large. This causes:
- Gradients to vanish for most classes
- Model to collapse to a few "easy" classes

### Issue 2: Learning Rate Issues

- Current LR: 0.01 (after warmup)
- With pretrained weights + aggressive ArcFace margin, this might be:
  - Too high (destroying pretrained features)
  - OR too low (can't escape local minimum)

### Issue 3: Label Smoothing with Many Classes

```python
criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
```

With 10,000 classes, label smoothing 0.1 might be too aggressive.

## Recommended Fixes

### Option 1: Reduce ArcFace Margin (RECOMMENDED)

```bash
python train_arcface_scratch.py \
  --rec data/casia-webface/train.rec \
  --idx data/casia-webface/train.idx \
  --out data/outputs_finetuned_v2 \
  --pretrained \
  --epochs 20 \
  --batch 16 \
  --lr 0.01 \
  --max_ids 10000 \
  --amp \
  --s 30.0 \
  --m 0.3
```

Changes:
- `s=30.0` (was 64.0) - Less aggressive scaling
- `m=0.3` (was 0.5) - Smaller margin = easier to learn

### Option 2: Train Without ArcFace First

Start with regular softmax, then switch to ArcFace:

```bash
# Step 1: Train with small margin
python train_arcface_scratch.py \
  --pretrained \
  --s 10.0 \
  --m 0.1 \
  --epochs 10

# Step 2: Fine-tune with larger margin
# (Resume from checkpoint with higher margin)
```

### Option 3: Reduce Number of Classes

```bash
python train_arcface_scratch.py \
  --pretrained \
  --max_ids 2000 \  # Much smaller
  --s 30.0 \
  --m 0.3
```

## Quick Diagnostic Test

Let's verify the issue with a small test:

```bash
cd /home/ooijinshen/FYP/backend/scripts/training_scratch

# Test with reduced margin
python train_arcface_scratch.py \
  --rec data/casia-webface/train.rec \
  --idx data/casia-webface/train.idx \
  --out data/outputs_test_v2 \
  --pretrained \
  --epochs 2 \
  --batch 16 \
  --lr 0.01 \
  --max_ids 1000 \
  --amp \
  --s 30.0 \
  --m 0.3
```

**Expected after 1 epoch:**
- Training accuracy: > 5%
- Validation F1: > 0.02
- More diverse predictions

## Why This Happens

ArcFace adds angular margin to make face recognition harder (better discrimination). But:

1. **With pretrained CNN** - Features aren't adapted to faces yet
2. **With 10K classes** - Very hard classification problem  
3. **With large margin** - Makes it even harder
4. **Result** - Model can't learn, collapses to few classes

The solution is to start with easier settings and gradually increase difficulty.
