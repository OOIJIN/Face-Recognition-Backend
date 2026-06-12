from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def conv3x3(in_planes, out_planes, stride=1):
    return nn.Conv2d(in_planes, out_planes, 3, stride, 1, bias=False)


class BasicBlockIR(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.conv1 = conv3x3(in_ch, out_ch, stride)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.prelu = nn.PReLU(out_ch)
        self.conv2 = conv3x3(out_ch, out_ch, 1)
        self.bn3 = nn.BatchNorm2d(out_ch)

        if stride != 1 or in_ch != out_ch:
            self.down = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.down = None

    def forward(self, x):
        identity = x
        out = self.bn1(x)
        out = self.conv1(out)
        out = self.bn2(out)
        out = self.prelu(out)
        out = self.conv2(out)
        out = self.bn3(out)

        if self.down is not None:
            identity = self.down(identity)
        return out + identity


class IResNet(nn.Module):
    """
    IR-style backbone for ArcFace. Default layers=(2,2,2,2) => IR-18.
    Output: L2-normalized embedding (512-d).
    """
    def __init__(self, layers=(3, 4, 6, 3), embedding_size=512, dropout=0.6):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.prelu = nn.PReLU(64)

        self.in_ch = 64
        self.layer1 = self._make_layer(64, layers[0], stride=2)
        self.layer2 = self._make_layer(128, layers[1], stride=2)
        self.layer3 = self._make_layer(256, layers[2], stride=2)
        self.layer4 = self._make_layer(512, layers[3], stride=2)

        self.bn2 = nn.BatchNorm2d(512)
        self.dropout_early = nn.Dropout(p=0.2)  # Light dropout after layer4
        self.dropout = nn.Dropout(p=dropout)

        # Use Global Average Pooling instead of flatten
        # Then add intermediate dense layer for bottleneck
        self.fc1 = nn.Linear(512, 2048)  # Bottleneck layer
        self.bn_fc1 = nn.BatchNorm1d(2048)
        self.fc2 = nn.Linear(2048, embedding_size)  # Final embedding
        self.bn3 = nn.BatchNorm1d(embedding_size)

        nn.init.constant_(self.bn3.weight, 1.0)
        self.bn3.weight.requires_grad = False  # common ArcFace convention

    def _make_layer(self, out_ch, blocks, stride):
        layers = [BasicBlockIR(self.in_ch, out_ch, stride)]
        self.in_ch = out_ch
        for _ in range(1, blocks):
            layers.append(BasicBlockIR(self.in_ch, out_ch, 1))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.prelu(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)  # [batch, 512, 7, 7]

        x = self.bn2(x)
        x = self.dropout_early(x)
        
        # Global Average Pooling
        x = F.adaptive_avg_pool2d(x, (1, 1))  # [batch, 512, 1, 1]
        x = torch.flatten(x, 1)  # [batch, 512]
        
        # Bottleneck layers
        x = self.fc1(x)  # [batch, 2048]
        x = self.bn_fc1(x)
        x = F.relu(x)
        x = self.dropout(x)
        
        x = self.fc2(x)  # [batch, 512]
        x = self.bn3(x)
        x = F.normalize(x, dim=1)
        return x
