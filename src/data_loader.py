"""
data_loader.py
--------------
Handles all data loading, transforms, and DataLoader creation for CIFAR-10.
"""

import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from typing import Tuple


# CIFAR-10 dataset statistics (pre-computed)
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD  = (0.2023, 0.1994, 0.2010)

CLASSES = (
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
)
NUM_CLASSES = len(CLASSES)


def get_train_transforms(img_size: int = 32) -> transforms.Compose:
    """
    Returns a Compose list of transforms for the training set.

    Includes:
      - Data augmentation: RandomHorizontalFlip, RandomCrop, ColorJitter
      - ToTensor()  — required for PyTorch DataLoader
      - Normalize() — zero-mean, unit-variance per channel
    """
    return transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),             # augmentation
        transforms.RandomCrop(img_size, padding=4),          # augmentation
        transforms.ColorJitter(
            brightness=0.2, contrast=0.2, saturation=0.1    # augmentation
        ),
        transforms.ToTensor(),                               # required
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])


def get_test_transforms() -> transforms.Compose:
    """
    Returns a Compose list of transforms for the test/validation set.
    No augmentation — only ToTensor + Normalize.
    """
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])


def get_dataloaders(
    data_dir: str = "./data",
    batch_size: int = 64,
    num_workers: int = 2,
) -> Tuple[DataLoader, DataLoader]:
    """
    Download CIFAR-10 and return (train_loader, test_loader).

    Args:
        data_dir:    Directory where CIFAR-10 will be stored.
        batch_size:  Number of samples per batch.
        num_workers: Parallel workers for data loading.

    Returns:
        Tuple of (train_loader, test_loader) DataLoader objects.
    """
    train_dataset = torchvision.datasets.CIFAR10(
        root=data_dir,
        train=True,
        download=True,
        transform=get_train_transforms(),
    )

    test_dataset = torchvision.datasets.CIFAR10(
        root=data_dir,
        train=False,
        download=True,
        transform=get_test_transforms(),
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    return train_loader, test_loader


def denormalize(tensor: torch.Tensor) -> torch.Tensor:
    """
    Reverses CIFAR-10 normalization for visualization.

    Args:
        tensor: Normalized image tensor of shape (C, H, W).

    Returns:
        Denormalized tensor, values clamped to [0, 1].
    """
    mean = torch.tensor(CIFAR10_MEAN).view(3, 1, 1)
    std  = torch.tensor(CIFAR10_STD).view(3, 1, 1)
    return (tensor * std + mean).clamp(0, 1)
