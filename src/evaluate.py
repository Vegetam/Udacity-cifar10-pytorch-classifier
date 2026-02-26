"""
evaluate.py
-----------
Model evaluation utilities: accuracy, per-class metrics, and confusion matrix.
"""

from typing import Dict, Tuple

import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader

from src.data_loader import CLASSES


def evaluate(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device,
) -> Tuple[float, Dict[str, float]]:
    """
    Evaluates the model on the test DataLoader.

    Uses the test DataLoader to get predictions from the neural network
    and compares them to the true labels.

    Args:
        model:       Trained neural network.
        test_loader: Test DataLoader (never seen during training).
        device:      torch.device.

    Returns:
        (overall_accuracy_pct, per_class_accuracy_dict)
    """
    model.eval()

    correct = 0
    total   = 0
    class_correct = [0] * len(CLASSES)
    class_total   = [0] * len(CLASSES)

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)

            # Get predictions
            outputs   = model(images)                       # (batch, 10) softmax
            _, predicted = torch.max(outputs, dim=1)

            # Overall accuracy
            total   += labels.size(0)
            correct += (predicted == labels).sum().item()

            # Per-class accuracy
            for label, pred in zip(labels.cpu(), predicted.cpu()):
                class_total[label] += 1
                if label == pred:
                    class_correct[label] += 1

    overall_acc = 100.0 * correct / total

    per_class_acc = {
        cls: 100.0 * class_correct[i] / class_total[i]
        for i, cls in enumerate(CLASSES)
        if class_total[i] > 0
    }

    return overall_acc, per_class_acc


def print_results(overall_acc: float, per_class_acc: Dict[str, float]) -> None:
    """Pretty-prints evaluation results to stdout."""
    print("\n" + "=" * 40)
    print(f"  Overall Test Accuracy : {overall_acc:.2f}%")
    print(f"  Minimum Required      : 45.00%")
    status = "✓  PASS" if overall_acc >= 45 else "✗  FAIL"
    print(f"  Status                : {status}")
    print("=" * 40)
    print("\n  Per-Class Accuracy:")
    for cls, acc in per_class_acc.items():
        bar = "█" * int(acc // 5)
        print(f"    {cls:12s}: {acc:5.1f}%  {bar}")
    print()
