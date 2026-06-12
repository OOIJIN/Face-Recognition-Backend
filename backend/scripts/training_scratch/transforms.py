from __future__ import annotations

import cv2
import numpy as np
import torch


class ArcFace112Transform:
    def __init__(self, size: int = 112, flip_prob: float = 0.5, 
                 use_imagenet_norm: bool = False, train: bool = True):
        self.size = size
        self.flip_prob = flip_prob
        self.use_imagenet_norm = use_imagenet_norm
        self.train = train  # Add this
        
    def __call__(self, img_bgr: np.ndarray) -> torch.Tensor:
        if img_bgr.shape[0] != self.size or img_bgr.shape[1] != self.size:
            img_bgr = cv2.resize(img_bgr, (self.size, self.size))

        # Random horizontal flip
        if self.train and np.random.rand() < self.flip_prob:
            img_bgr = img_bgr[:, ::-1, :].copy()
        
        # ADD THESE AUGMENTATIONS for training only:
        if self.train:
            # Random brightness/contrast
            if np.random.rand() < 0.5:
                alpha = np.random.uniform(0.8, 1.2)  # contrast
                beta = np.random.randint(-20, 20)     # brightness
                img_bgr = np.clip(alpha * img_bgr + beta, 0, 255).astype(np.uint8)
            
            # Random rotation (-10 to 10 degrees)
            if np.random.rand() < 0.3:
                angle = np.random.uniform(-10, 10)
                h, w = img_bgr.shape[:2]
                M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
                img_bgr = cv2.warpAffine(img_bgr, M, (w, h))
            
            # Random Gaussian blur
            if np.random.rand() < 0.2:
                img_bgr = cv2.GaussianBlur(img_bgr, (3, 3), 0)
        
        # Normalization (always applied)
        if self.use_imagenet_norm:
            # Convert BGR to RGB for ImageNet pretrained models
            img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
            img = img / 255.0  # Scale to [0, 1]
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            img = (img - mean) / std  # ImageNet normalization
        else:
            # Standard [-1, 1] normalization (keep BGR)
            img = img_bgr.astype(np.float32)
            img = (img - 127.5) / 127.5

        # HWC -> CHW
        img = torch.from_numpy(img).permute(2, 0, 1).contiguous()  # [3,112,112]
        return img