"""
train.py
--------
Training loop, loss tracking, and model checkpointing.
"""

import os
import time
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from src.model import Model


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
) -> float:
    """
    Runs one full pass over the training DataLoader.

    Args:
        model:     The neural network.
        loader:    Training DataLoader — feeds batches to the model.
        criterion: Loss function (CrossEntropyLoss).
        optimizer: Optimizer for parameter updates.
        device:    torch.device (cpu or cuda).

    Returns:
        Average loss over all batches in the epoch.
    """
    model.train()
    running_loss = 0.0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()

        # Forward pass — compute predictions
        outputs = model(images)                  # (batch, 10) probabilities

        # Compute batch loss
        loss = criterion(outputs, labels)

        # Backward pass + parameter update
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    return running_loss / len(loader)


def train(
    model: nn.Module,
    train_loader: DataLoader,
    num_epochs: int,
    learning_rate: float,
    weight_decay: float,
    save_path: str,
    device: torch.device,
) -> Tuple[List[float], float]:
    """
    Full training loop with loss tracking and model saving.

    Args:
        model:         CNN model to train.
        train_loader:  Training DataLoader.
        num_epochs:    Total epochs.
        learning_rate: Initial LR for Adam optimizer.
        weight_decay:  L2 regularization factor.
        save_path:     Path to save the best model weights (.pth file).
        device:        torch.device.

    Returns:
        (epoch_losses, total_training_time_seconds)
    """
    # ── Loss function — CrossEntropyLoss for multi-class classification ──
    criterion = nn.CrossEntropyLoss()

    # ── Optimizer — Adam from torch.optim ────────────────────────────────
    optimizer = optim.Adam(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    # ── LR Scheduler — cosine annealing for smooth decay ─────────────────
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=num_epochs, eta_min=1e-5
    )

    epoch_losses: List[float] = []
    best_loss = float("inf")
    start_time = time.time()

    print(f"{'Epoch':>6}  {'Avg Loss':>10}  {'LR':>10}  {'Time':>8}")
    print("-" * 42)

    for epoch in range(1, num_epochs + 1):
        t0 = time.time()

        avg_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        epoch_losses.append(avg_loss)

        scheduler.step()
        elapsed = time.time() - t0

        # Save the best model based on training loss
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), save_path)

        lr = scheduler.get_last_lr()[0]
        print(f"{epoch:>6}  {avg_loss:>10.4f}  {lr:>10.6f}  {elapsed:>6.1f}s")

    total_time = time.time() - start_time
    print(f"\nTraining complete in {total_time:.1f}s  |  Best loss: {best_loss:.4f}")
    print(f"Model saved → {save_path}")

    return epoch_losses, total_time
