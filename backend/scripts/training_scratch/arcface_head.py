from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class ArcFaceHead(nn.Module):
    """
    ArcFace / Additive Angular Margin Softmax head.
    """
    def __init__(self, embedding_size: int, num_classes: int, s: float = 64.0, m: float = 0.5):
        super().__init__()
        self.s = float(s)
        self.m = float(m)

        self.weight = nn.Parameter(torch.randn(num_classes, embedding_size))
        nn.init.xavier_uniform_(self.weight)

        # precompute constants
        self.cos_m = math.cos(self.m)
        self.sin_m = math.sin(self.m)
        self.th = math.cos(math.pi - self.m)
        self.mm = math.sin(math.pi - self.m) * self.m

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor | None = None) -> torch.Tensor:
        """
        If labels is None -> returns logits WITHOUT margin (useful for accuracy/validation).
        If labels is provided -> applies ArcFace margin to target class logits.
        """
        # ✅ (1) Normalize embeddings and weights
        x = F.normalize(embeddings, dim=1)
        W = F.normalize(self.weight, dim=1)

        # cosine similarity [B, C]
        cosine = F.linear(x, W)
        cosine = cosine.clamp(-1.0 + 1e-7, 1.0 - 1e-7)

        # If no labels, just return scaled cosine logits (no margin)
        if labels is None:
            return cosine * self.s

        # ✅ (2) Stable sine
        sine = torch.sqrt(torch.clamp(1.0 - cosine * cosine, min=1e-7))

        # cos(theta + m)
        phi = cosine * self.cos_m - sine * self.sin_m

        # ✅ (3) numeric stability (ArcFace standard "easy margin" alternative)
        phi = torch.where(cosine > self.th, phi, cosine - self.mm)

        # one-hot target
        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.view(-1, 1), 1.0)

        # apply margin only to GT class
        logits = (one_hot * phi) + ((1.0 - one_hot) * cosine)
        logits *= self.s
        return logits
