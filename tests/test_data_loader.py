"""
tests/test_data_loader.py
-------------------------
Unit tests for transforms and data loading utilities.
"""

import pytest
import torch
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
from src.data_loader import (
    get_train_transforms, get_test_transforms, denormalize,
    CIFAR10_MEAN, CIFAR10_STD, CLASSES, NUM_CLASSES
)


class TestTransforms:

    def test_train_transforms_includes_to_tensor(self):
        """Training transforms must include ToTensor."""
        t = get_train_transforms()
        transform_types = [type(tr).__name__ for tr in t.transforms]
        assert 'ToTensor' in transform_types, "ToTensor must be in train_transforms"

    def test_test_transforms_includes_to_tensor(self):
        """Test transforms must include ToTensor."""
        t = get_test_transforms()
        transform_types = [type(tr).__name__ for tr in t.transforms]
        assert 'ToTensor' in transform_types, "ToTensor must be in test_transforms"

    def test_train_transforms_has_augmentation(self):
        """Training transforms must include at least one augmentation."""
        t = get_train_transforms()
        transform_types = [type(tr).__name__ for tr in t.transforms]
        augmentation_types = {'RandomHorizontalFlip', 'RandomCrop', 'ColorJitter',
                               'RandomRotation', 'RandomVerticalFlip'}
        has_aug = any(tt in augmentation_types for tt in transform_types)
        assert has_aug, "At least one augmentation required in train_transforms"

    def test_transforms_output_shape(self):
        """Transforms should produce (3, 32, 32) tensors from 32x32 PIL images."""
        pil_img = Image.fromarray(np.random.randint(0, 255, (32, 32, 3), dtype=np.uint8))
        t_train = get_train_transforms(img_size=32)
        t_test  = get_test_transforms()
        for t in [t_train, t_test]:
            out = t(pil_img)
            assert out.shape == (3, 32, 32), f"Expected (3, 32, 32), got {out.shape}"

    def test_transforms_output_dtype(self):
        """Transforms should produce float32 tensors."""
        pil_img = Image.fromarray(np.random.randint(0, 255, (32, 32, 3), dtype=np.uint8))
        out = get_test_transforms()(pil_img)
        assert out.dtype == torch.float32


class TestDenormalize:

    def test_denormalize_clamp(self):
        """denormalize() should clamp output to [0, 1]."""
        tensor = torch.randn(3, 32, 32) * 10  # extreme values
        out = denormalize(tensor)
        assert out.min() >= 0.0
        assert out.max() <= 1.0

    def test_denormalize_roundtrip(self):
        """Normalizing then denormalizing should roughly recover the original."""
        original = torch.rand(3, 32, 32)  # [0, 1]
        mean = torch.tensor(CIFAR10_MEAN).view(3, 1, 1)
        std  = torch.tensor(CIFAR10_STD).view(3, 1, 1)
        normalized = (original - mean) / std
        recovered  = denormalize(normalized)
        assert torch.allclose(original, recovered, atol=1e-5)


class TestConstants:

    def test_classes_count(self):
        assert NUM_CLASSES == 10

    def test_classes_length(self):
        assert len(CLASSES) == 10

    def test_mean_length(self):
        assert len(CIFAR10_MEAN) == 3

    def test_std_length(self):
        assert len(CIFAR10_STD) == 3
