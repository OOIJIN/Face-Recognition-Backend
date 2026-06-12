"""
Fine-tuning Insightface model on CASIA-WebFace dataset

This script shows how to use insightface's pretrained model and 
optionally fine-tune it on your custom dataset.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from insightface.app import FaceAnalysis
import numpy as np

# For fine-tuning, you would:
# 1. Use insightface's pretrained backbone (e.g., iresnet50)
# 2. Replace the final classification layer with your number of classes
# 3. Train on your dataset with a small learning rate

def get_pretrained_backbone():
    """
    Get a pretrained backbone from insightface
    
    Insightface provides several pretrained models:
    - buffalo_l: Large model, best accuracy
    - buffalo_s: Small model, faster
    - buffalo_sc: Small-cropped model
    
    These are trained on millions of faces and work very well!
    """
    from insightface.model_zoo import get_model
    
    # Load pretrained ArcFace model
    # This model is already trained and ready to use for embeddings
    model = get_model('buffalo_l', providers=['CUDAExecutionProvider'])
    
    return model

def create_database_from_dataset():
    """
    Create a face embedding database from your CASIA-WebFace dataset
    
    This is often better than training from scratch:
    1. Use pretrained model to extract embeddings for all images
    2. Store embeddings with labels
    3. Use for face verification/identification
    """
    from recordio_dataset import RecordIODataset
    from transforms import ArcFace112Transform
    
    print("Loading pretrained model...")
    app = FaceAnalysis(providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
    app.prepare(ctx_id=0, det_size=(112, 112))
    
    # Load your dataset
    rec_path = "/home/ooijinshen/FYP/data/casia-webface/train.rec"
    idx_path = "/home/ooijinshen/FYP/data/casia-webface/train.idx"
    
    transform = ArcFace112Transform(size=112, flip_prob=0.0)
    dataset = RecordIODataset(rec_path=rec_path, idx_path=idx_path, transform=transform)
    
    print(f"Dataset size: {len(dataset)}")
    
    # Extract embeddings for all images
    embeddings = []
    labels = []
    
    for i, (img, label) in enumerate(dataset):
        if i % 1000 == 0:
            print(f"Processing {i}/{len(dataset)}...")
        
        # Convert tensor to numpy image (CHW -> HWC)
        img_np = img.permute(1, 2, 0).numpy()
        img_np = ((img_np + 1) * 127.5).astype(np.uint8)  # Denormalize
        
        # Extract embedding
        faces = app.get(img_np)
        if len(faces) > 0:
            embeddings.append(faces[0].embedding)
            labels.append(label)
    
    # Save database
    embeddings = np.array(embeddings)
    labels = np.array(labels)
    
    np.save('/home/ooijinshen/FYP/data/face_embeddings.npy', embeddings)
    np.save('/home/ooijinshen/FYP/data/face_labels.npy', labels)
    
    print(f"\n✓ Created database with {len(embeddings)} face embeddings")
    print(f"  Saved to: /home/ooijinshen/FYP/data/face_embeddings.npy")

if __name__ == "__main__":
    # Option 1: Just use pretrained model (recommended)
    print("=== Option 1: Use Pretrained Model ===")
    print("This is the recommended approach.")
    print("See insightface_example.py for usage.")
    
    # Option 2: Create embedding database from your dataset
    print("\n=== Option 2: Create Embedding Database ===")
    response = input("Create face embedding database from CASIA-WebFace? (y/n): ")
    if response.lower() == 'y':
        create_database_from_dataset()
