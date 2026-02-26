"""
visualize.py
------------
Plotting utilities: loss curves, sample images, prediction grids.
"""

from typing import List

import torch
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

from src.data_loader import CLASSES, denormalize


def plot_loss_curve(
    epoch_losses: List[float],
    save_path: str = "reports/figures/training_loss.png",
) -> None:
    """
    Plots and saves the average training loss per epoch.

    Args:
        epoch_losses: List of per-epoch average losses.
        save_path:    File path for the saved figure.
    """
    epochs = range(1, len(epoch_losses) + 1)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(epochs, epoch_losses, marker="o", linewidth=2,
            color="steelblue", markersize=4, label="Training Loss")
    ax.fill_between(epochs, epoch_losses, alpha=0.1, color="steelblue")

    ax.set_title("Average Training Loss per Epoch", fontsize=14, fontweight="bold")
    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Average Loss", fontsize=12)
    ax.set_xticks(list(epochs)[::max(1, len(epochs) // 10)])
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Loss curve saved → {save_path}")


def plot_sample_images(
    loader: torch.utils.data.DataLoader,
    num_images: int = 12,
    title: str = "Sample Images from Dataset",
    save_path: str = "reports/figures/sample_images.png",
) -> None:
    """
    Displays a grid of sample images using plt.imshow().

    Args:
        loader:     DataLoader to pull images from.
        num_images: Number of images to display.
        title:      Plot title.
        save_path:  File path for the saved figure.
    """
    images, labels = next(iter(loader))
    cols = 4
    rows = (num_images + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.5, rows * 2.5))
    fig.suptitle(title, fontsize=13, fontweight="bold")

    for i, ax in enumerate(axes.flat):
        if i >= num_images:
            ax.axis("off")
            continue
        img = denormalize(images[i]).permute(1, 2, 0).numpy()
        ax.imshow(img)                    # <-- plt.imshow()
        ax.set_title(CLASSES[labels[i].item()], fontsize=9)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Sample images saved → {save_path}")


def plot_predictions(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    num_images: int = 12,
    save_path: str = "reports/figures/predictions.png",
) -> None:
    """
    Displays model predictions alongside ground truth labels.
    Correct predictions are shown in green; wrong ones in red.

    Args:
        model:      Trained CNN.
        loader:     Test DataLoader.
        device:     torch.device.
        num_images: Number of test images to show.
        save_path:  File path for the saved figure.
    """
    model.eval()
    images, labels = next(iter(loader))

    with torch.no_grad():
        outputs = model(images.to(device))
        _, preds = torch.max(outputs, dim=1)

    cols = 4
    rows = (num_images + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.8, rows * 3.0))
    fig.suptitle(
        "Model Predictions  (🟢 Correct  🔴 Wrong)",
        fontsize=13, fontweight="bold"
    )

    for i, ax in enumerate(axes.flat):
        if i >= num_images:
            ax.axis("off")
            continue
        img = denormalize(images[i]).permute(1, 2, 0).numpy()
        ax.imshow(img)
        true_lbl = CLASSES[labels[i].item()]
        pred_lbl = CLASSES[preds[i].item()]
        color = "green" if true_lbl == pred_lbl else "red"
        ax.set_title(f"True: {true_lbl}\nPred: {pred_lbl}", fontsize=8, color=color)
        ax.axis("off")

    correct_patch = mpatches.Patch(color="green", label="Correct")
    wrong_patch   = mpatches.Patch(color="red",   label="Wrong")
    fig.legend(handles=[correct_patch, wrong_patch], loc="lower center",
               ncol=2, fontsize=10, bbox_to_anchor=(0.5, -0.02))

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Prediction grid saved → {save_path}")
