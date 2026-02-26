"""
tests/test_model.py
-------------------
Unit tests for the Model class and training components.
"""

import pytest
import torch
import torch.nn as nn
from src.model import Model


@pytest.fixture
def model():
    return Model(num_classes=10)


@pytest.fixture
def sample_batch():
    return torch.randn(8, 3, 32, 32)


class TestModel:

    def test_output_shape(self, model, sample_batch):
        """forward() should return (batch, 10) tensor."""
        out = model(sample_batch)
        assert out.shape == (8, 10), f"Expected (8, 10), got {out.shape}"

    def test_output_probabilities(self, model, sample_batch):
        """forward() should output valid probability distributions."""
        out = model(sample_batch)
        sums = out.sum(dim=1)
        assert torch.allclose(sums, torch.ones(8), atol=1e-5), \
            "Softmax probabilities should sum to 1"

    def test_output_non_negative(self, model, sample_batch):
        """All softmax outputs should be >= 0."""
        out = model(sample_batch)
        assert (out >= 0).all(), "Probabilities must be non-negative"

    def test_parameter_count(self, model):
        """Model should have a reasonable number of parameters."""
        n = model.count_parameters()
        assert n > 1_000_000, f"Expected >1M params, got {n:,}"

    def test_forward_smoke(self, model, sample_batch):
        """forward() should not raise any errors."""
        try:
            _ = model(sample_batch)
        except Exception as e:
            pytest.fail(f"forward() raised an exception: {e}")

    def test_single_image(self, model):
        """Model should handle single-image batches."""
        x = torch.randn(1, 3, 32, 32)
        out = model(x)
        assert out.shape == (1, 10)

    def test_num_classes(self):
        """Model should respect num_classes parameter."""
        for nc in [5, 10, 20]:
            m = Model(num_classes=nc)
            x = torch.randn(2, 3, 32, 32)
            out = m(x)
            assert out.shape == (2, nc), f"Expected (2, {nc}), got {out.shape}"

    def test_gradients_flow(self, model, sample_batch):
        """Gradients should flow through all layers during backprop."""
        criterion = nn.CrossEntropyLoss()
        labels = torch.randint(0, 10, (8,))
        out = model(sample_batch)
        loss = criterion(out, labels)
        loss.backward()
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"No gradient for {name}"
