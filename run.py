"""
run.py
------
End-to-end pipeline: load data → train → evaluate → save.
Run this script directly to reproduce all project results.

Usage:
    python run.py
    python run.py --epochs 30 --batch-size 128 --lr 0.001
"""

import argparse
import os
import torch

from src.data_loader import get_dataloaders, CLASSES
from src.model       import Model
from src.train       import train
from src.evaluate    import evaluate, print_results
from src.visualize   import plot_loss_curve, plot_sample_images, plot_predictions


def parse_args():
    p = argparse.ArgumentParser(description="CIFAR-10 CNN Classifier")
    p.add_argument("--epochs",     type=int,   default=25,    help="Number of training epochs")
    p.add_argument("--batch-size", type=int,   default=64,    help="Mini-batch size")
    p.add_argument("--lr",         type=float, default=0.001, help="Learning rate")
    p.add_argument("--wd",         type=float, default=1e-4,  help="Weight decay (L2)")
    p.add_argument("--data-dir",   type=str,   default="./data")
    p.add_argument("--model-path", type=str,   default="models/cifar10_best.pth")
    p.add_argument("--workers",    type=int,   default=2)
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs("models",          exist_ok=True)
    os.makedirs("reports/figures", exist_ok=True)

    # ── Device ─────────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # ── 1. Data ─────────────────────────────────────────────────────────
    print("\n[1/4] Loading CIFAR-10 datasets...")
    train_loader, test_loader = get_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.workers,
    )

    sample_images, _ = next(iter(train_loader))
    print(f"  Training samples : {len(train_loader.dataset)}")
    print(f"  Test samples     : {len(test_loader.dataset)}")
    print(f"  Batch shape      : {sample_images.shape}")
    print(f"  Classes          : {CLASSES}")

    plot_sample_images(test_loader, title="Sample Test Images")

    # ── 2. Model ────────────────────────────────────────────────────────
    print("\n[2/4] Building model...")
    model = Model(num_classes=10).to(device)
    print(f"  Trainable parameters: {model.count_parameters():,}")

    # ── 3. Training ─────────────────────────────────────────────────────
    print(f"\n[3/4] Training for {args.epochs} epochs...")
    epoch_losses, train_time = train(
        model=model,
        train_loader=train_loader,
        num_epochs=args.epochs,
        learning_rate=args.lr,
        weight_decay=args.wd,
        save_path=args.model_path,
        device=device,
    )

    plot_loss_curve(epoch_losses)

    # ── 4. Evaluation ───────────────────────────────────────────────────
    print("\n[4/4] Evaluating on test set...")

    # Load best saved weights
    model.load_state_dict(torch.load(args.model_path, map_location=device))

    overall_acc, per_class_acc = evaluate(model, test_loader, device)
    print_results(overall_acc, per_class_acc)

    plot_predictions(model, test_loader, device)

    print(f"\nTotal training time : {train_time:.1f}s")
    print(f"Model saved         : {args.model_path}")


if __name__ == "__main__":
    main()
