"""
model.py
--------
Defines the CNN Model class for CIFAR-10 image classification.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    """
    Convolutional Neural Network for CIFAR-10 image classification.

    Architecture:
        Two convolutional blocks (each: Conv → BN → ReLU → Conv → BN → ReLU → MaxPool)
        followed by fully-connected layers with dropout.

    Input:  (N, 3, 32, 32)  — batch of RGB images
    Output: (N, 10)          — softmax probability per class
    """

    def __init__(self, num_classes: int = 10, dropout_rate: float = 0.4):
        super(Model, self).__init__()
        self.num_classes = num_classes

        # ── Block 1 ──────────────────────────────────────────────
        self.conv1 = nn.Conv2d(3,  32, kernel_size=3, padding=1)
        self.bn1   = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2   = nn.BatchNorm2d(64)
        self.pool1 = nn.MaxPool2d(2, 2)          # 32×32 → 16×16

        # ── Block 2 ──────────────────────────────────────────────
        self.conv3 = nn.Conv2d(64,  128, kernel_size=3, padding=1)
        self.bn3   = nn.BatchNorm2d(128)
        self.conv4 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.bn4   = nn.BatchNorm2d(128)
        self.pool2 = nn.MaxPool2d(2, 2)          # 16×16 → 8×8

        # ── Block 3 ──────────────────────────────────────────────
        self.conv5 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn5   = nn.BatchNorm2d(256)
        self.conv6 = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        self.bn6   = nn.BatchNorm2d(256)
        self.pool3 = nn.MaxPool2d(2, 2)          # 8×8 → 4×4

        # ── Classifier ───────────────────────────────────────────
        self.dropout = nn.Dropout(dropout_rate)
        self.fc1 = nn.Linear(256 * 4 * 4, 1024)
        self.fc2 = nn.Linear(1024, 512)
        self.fc3 = nn.Linear(512, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the network.

        Args:
            x: Input tensor of shape (N, 3, 32, 32).

        Returns:
            Softmax probability tensor of shape (N, 10).
        """
        # Block 1
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool1(x)

        # Block 2
        x = F.relu(self.bn3(self.conv3(x)))
        x = F.relu(self.bn4(self.conv4(x)))
        x = self.pool2(x)

        # Block 3
        x = F.relu(self.bn5(self.conv5(x)))
        x = F.relu(self.bn6(self.conv6(x)))
        x = self.pool3(x)

        # Flatten → (N, 256*4*4)
        x = x.view(x.size(0), -1)

        # Fully connected
        x = self.dropout(F.relu(self.fc1(x)))
        x = self.dropout(F.relu(self.fc2(x)))
        x = self.fc3(x)                          # logits (N, 10)

        # Output: softmax probabilities for each of the 10 classes
        return F.softmax(x, dim=1)

    def count_parameters(self) -> int:
        """Returns total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
