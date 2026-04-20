"""
Self-Pruning Neural Network via Learnable Gate Scores
======================================================
Demonstrates structured pruning via a differentiable L1-regularised gate
mechanism on CIFAR-10.  Three sparsity-controlling lambda values are swept
automatically and results are saved to disk.

Author  : <your-name>
License : MIT
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.transforms import AutoAugment, AutoAugmentPolicy

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
PRUNE_THRESHOLD: float = 1e-2   # gate value below which a weight is "pruned"
TOTAL_WEIGHTS_KEY = "total_weights"


@dataclass
class Config:
    """Centralised hyperparameter store."""

    # Data
    data_root: str = "./data"
    num_workers: int = 2

    # Architecture
    hidden_dims: List[int] = field(default_factory=lambda: [1024, 512, 256])
    input_dim: int = 3 * 32 * 32   # CIFAR-10 flattened
    num_classes: int = 10
    dropout_rate: float = 0.35

    # Training
    epochs: int = 40
    batch_size: int = 256
    lr: float = 3e-3
    weight_decay: float = 1e-4
    lambda_values: List[float] = field(default_factory=lambda: [1e-4, 1e-3, 1e-2])

    # Misc
    seed: int = 42
    checkpoint_dir: str = "./checkpoints"
    results_dir: str = "./results"
    device: str = "auto"   # "auto" | "cpu" | "cuda" | "mps"

    def resolve_device(self) -> torch.device:
        if self.device == "auto":
            if torch.cuda.is_available():
                return torch.device("cuda")
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return torch.device("mps")
            return torch.device("cpu")
        return torch.device(self.device)


# ---------------------------------------------------------------------------
# Custom Prunable Layer
# ---------------------------------------------------------------------------
class PrunableLinear(nn.Module):
    """
    A drop-in replacement for ``nn.Linear`` that maintains a *gate_scores*
    parameter of the same shape as *weight*.

    Forward pass
    ------------
    gates         = sigmoid(gate_scores)          ∈ (0, 1)
    pruned_weight = weight ⊙ gates                element-wise mask
    output        = x @ pruned_weight.T + bias
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        # Learnable parameters
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None
        self.gate_scores = nn.Parameter(torch.empty(out_features, in_features))

        self._init_parameters()

    def _init_parameters(self) -> None:
        # Kaiming uniform for weight (matches nn.Linear default)
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        # Gates initialised near 1 so the network starts dense and learns sparsity
        nn.init.uniform_(self.gate_scores, 0.5, 2.0)
        if self.bias is not None:
            fan_in = self.in_features
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gates = torch.sigmoid(self.gate_scores)
        pruned_weight = self.weight * gates
        return F.linear(x, pruned_weight, self.bias)

    def sparsity_loss(self) -> torch.Tensor:
        """L1 penalty on gate activations — drives gates toward zero."""
        return torch.sigmoid(self.gate_scores).sum()

    @torch.no_grad()
    def pruned_fraction(self) -> float:
        """Fraction of weights with gate < PRUNE_THRESHOLD."""
        gates = torch.sigmoid(self.gate_scores)
        n_pruned = (gates < PRUNE_THRESHOLD).sum().item()
        return n_pruned / gates.numel()

    @torch.no_grad()
    def active_weight_count(self) -> int:
        gates = torch.sigmoid(self.gate_scores)
        return int((gates >= PRUNE_THRESHOLD).sum().item())

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, "
            f"out_features={self.out_features}, "
            f"bias={self.bias is not None}"
        )


# ---------------------------------------------------------------------------
# Network
# ---------------------------------------------------------------------------
class SelfPruningNet(nn.Module):
    """
    Feedforward classifier with ``PrunableLinear`` layers.

    Architecture: 3072 → 1024 → 512 → 256 → 10
    Regularisation per hidden block: BatchNorm → ReLU → Dropout
    """

    def __init__(self, cfg: Config) -> None:
        super().__init__()
        dims = [cfg.input_dim] + cfg.hidden_dims + [cfg.num_classes]

        layers: List[nn.Module] = []
        for idx, (d_in, d_out) in enumerate(zip(dims[:-1], dims[1:])):
            layers.append(PrunableLinear(d_in, d_out))
            if idx < len(dims) - 2:               # no BN/ReLU after last layer
                layers.append(nn.BatchNorm1d(d_out))
                layers.append(nn.ReLU(inplace=True))
                layers.append(nn.Dropout(cfg.dropout_rate))

        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)   # flatten
        return self.net(x)

    def prunable_layers(self) -> List[PrunableLinear]:
        return [m for m in self.modules() if isinstance(m, PrunableLinear)]

    def total_sparsity_loss(self) -> torch.Tensor:
        return sum(layer.sparsity_loss() for layer in self.prunable_layers())

    @torch.no_grad()
    def compute_stats(self) -> Dict[str, float]:
        layers = self.prunable_layers()
        total = sum(l.gate_scores.numel() for l in layers)
        active = sum(l.active_weight_count() for l in layers)
        pruned = total - active
        sparsity = pruned / total
        compression = 1.0 / (1.0 - sparsity) if sparsity < 1.0 else float("inf")
        return {
            "total_weights": total,
            "active_weights": active,
            "pruned_weights": pruned,
            "sparsity_pct": sparsity * 100,
            "compression_ratio": compression,
        }


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def build_dataloaders(cfg: Config) -> Tuple[DataLoader, DataLoader]:
    """Return (train_loader, test_loader) for CIFAR-10."""
    mean = (0.4914, 0.4822, 0.4465)
    std  = (0.2470, 0.2435, 0.2616)

    train_tf = transforms.Compose([
        AutoAugment(policy=AutoAugmentPolicy.CIFAR10),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    test_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    train_ds = datasets.CIFAR10(cfg.data_root, train=True,  download=True, transform=train_tf)
    test_ds  = datasets.CIFAR10(cfg.data_root, train=False, download=True, transform=test_tf)

    pin = torch.cuda.is_available()
    train_loader = DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=True,
        num_workers=cfg.num_workers, pin_memory=pin, persistent_workers=(cfg.num_workers > 0),
    )
    test_loader = DataLoader(
        test_ds, batch_size=cfg.batch_size * 2, shuffle=False,
        num_workers=cfg.num_workers, pin_memory=pin, persistent_workers=(cfg.num_workers > 0),
    )
    return train_loader, test_loader


# ---------------------------------------------------------------------------
# Train / Evaluate helpers
# ---------------------------------------------------------------------------
def train_one_epoch(
    model: SelfPruningNet,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler,
    lambda_sparse: float,
    device: torch.device,
) -> Tuple[float, float, float]:
    """Returns (avg_ce_loss, avg_sparse_loss, accuracy)."""
    model.train()
    total_ce = total_sp = correct = n = 0

    for images, labels in loader:
        images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)

        ce_loss = F.cross_entropy(logits, labels)
        sp_loss = model.total_sparsity_loss()
        loss = ce_loss + lambda_sparse * sp_loss

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        bs = labels.size(0)
        total_ce += ce_loss.item() * bs
        total_sp += sp_loss.item() * bs
        correct   += (logits.argmax(1) == labels).sum().item()
        n         += bs

    scheduler.step()
    return total_ce / n, total_sp / n, correct / n


@torch.no_grad()
def evaluate(
    model: SelfPruningNet,
    loader: DataLoader,
    device: torch.device,
) -> float:
    model.eval()
    correct = n = 0
    for images, labels in loader:
        images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        correct += (model(images).argmax(1) == labels).sum().item()
        n       += labels.size(0)
    return correct / n


# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------
def save_checkpoint(
    model: SelfPruningNet,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    acc: float,
    lambda_val: float,
    ckpt_dir: Path,
) -> Path:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    path = ckpt_dir / f"lambda_{lambda_val:.0e}_best.pt"
    torch.save(
        {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "accuracy": acc,
            "lambda": lambda_val,
        },
        path,
    )
    return path


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def plot_training_curves(
    history: Dict[str, List],
    lambda_val: float,
    results_dir: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle(f"Training Curves — λ = {lambda_val:.0e}", fontsize=13, fontweight="bold")

    epochs = range(1, len(history["train_acc"]) + 1)

    axes[0].plot(epochs, history["train_acc"], label="Train", linewidth=1.8)
    axes[0].plot(epochs, history["test_acc"],  label="Test",  linewidth=1.8, linestyle="--")
    axes[0].set_title("Accuracy"); axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Accuracy")
    axes[0].legend(); axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, history["ce_loss"], label="CrossEntropy", linewidth=1.8)
    axes[1].set_title("CE Loss"); axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Loss")
    axes[1].legend(); axes[1].grid(True, alpha=0.3)

    axes[2].plot(epochs, history["sparsity_pct"], color="darkorange", linewidth=1.8)
    axes[2].set_title("Gate Sparsity (%)"); axes[2].set_xlabel("Epoch"); axes[2].set_ylabel("Sparsity %")
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    path = results_dir / f"training_curves_lambda_{lambda_val:.0e}.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info("Saved training curves → %s", path)


def plot_comparison(all_results: List[Dict], results_dir: Path) -> None:
    lambdas      = [r["lambda"]          for r in all_results]
    accuracies   = [r["test_accuracy"]   for r in all_results]
    sparsities   = [r["sparsity_pct"]    for r in all_results]
    compressions = [r["compression_ratio"] for r in all_results]

    x = np.arange(len(lambdas))
    labels = [f"λ={v:.0e}" for v in lambdas]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    fig.suptitle("Lambda Sweep — Self-Pruning Network", fontsize=13, fontweight="bold")

    colors = ["#4e79a7", "#f28e2b", "#e15759"]

    for ax, values, title, ylabel in zip(
        axes,
        [accuracies, sparsities, compressions],
        ["Test Accuracy", "Sparsity (%)", "Compression Ratio"],
        ["Accuracy", "Sparsity %", "Ratio"],
    ):
        bars = ax.bar(x, values, color=colors, width=0.5, edgecolor="white", linewidth=0.8)
        ax.set_xticks(x); ax.set_xticklabels(labels)
        ax.set_title(title); ax.set_ylabel(ylabel)
        ax.grid(True, axis="y", alpha=0.3)
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(values) * 0.01,
                f"{val:.3f}" if val < 10 else f"{val:.1f}",
                ha="center", va="bottom", fontsize=9, fontweight="bold",
            )

    plt.tight_layout()
    path = results_dir / "lambda_sweep_comparison.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info("Saved comparison chart → %s", path)


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------
def run_experiment(
    cfg: Config,
    lambda_val: float,
    device: torch.device,
    train_loader: DataLoader,
    test_loader: DataLoader,
) -> Dict:
    """Train a single model for a given lambda; return result dict."""
    torch.manual_seed(cfg.seed)

    model = SelfPruningNet(cfg).to(device)
    optimizer = AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg.epochs, eta_min=cfg.lr * 0.01)

    best_acc = 0.0
    best_epoch = 0
    ckpt_dir  = Path(cfg.checkpoint_dir)
    results_dir = Path(cfg.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    history: Dict[str, List] = {
        "train_acc": [], "test_acc": [],
        "ce_loss": [], "sparsity_pct": [],
    }

    log.info("=" * 60)
    log.info("Starting run | λ = %.0e | device = %s", lambda_val, device)
    log.info("=" * 60)

    t0 = time.time()
    for epoch in range(1, cfg.epochs + 1):
        ce_loss, sp_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, scheduler, lambda_val, device
        )
        test_acc = evaluate(model, test_loader, device)
        stats = model.compute_stats()

        history["train_acc"].append(train_acc)
        history["test_acc"].append(test_acc)
        history["ce_loss"].append(ce_loss)
        history["sparsity_pct"].append(stats["sparsity_pct"])

        if test_acc > best_acc:
            best_acc = test_acc
            best_epoch = epoch
            save_checkpoint(model, optimizer, epoch, best_acc, lambda_val, ckpt_dir)

        if epoch % 5 == 0 or epoch == 1:
            log.info(
                "Epoch %3d/%d | CE=%.4f | Sparse=%.2f | TrainAcc=%.3f | TestAcc=%.3f | "
                "Sparsity=%.1f%% | LR=%.2e",
                epoch, cfg.epochs,
                ce_loss, sp_loss, train_acc, test_acc,
                stats["sparsity_pct"],
                scheduler.get_last_lr()[0],
            )

    elapsed = time.time() - t0
    final_stats = model.compute_stats()

    plot_training_curves(history, lambda_val, results_dir)

    result = {
        "lambda": lambda_val,
        "test_accuracy": best_acc,
        "best_epoch": best_epoch,
        "final_test_accuracy": evaluate(model, test_loader, device),
        "sparsity_pct": final_stats["sparsity_pct"],
        "compression_ratio": final_stats["compression_ratio"],
        "total_weights": final_stats["total_weights"],
        "active_weights": final_stats["active_weights"],
        "pruned_weights": final_stats["pruned_weights"],
        "training_time_s": elapsed,
    }

    log.info(
        "Run complete | λ=%.0e | BestAcc=%.4f (ep%d) | Sparsity=%.2f%% | Compression=%.2fx",
        lambda_val, best_acc, best_epoch,
        final_stats["sparsity_pct"],
        final_stats["compression_ratio"],
    )
    return result


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main(cfg: Optional[Config] = None) -> None:
    if cfg is None:
        cfg = Config()

    device = cfg.resolve_device()
    log.info("Device: %s", device)

    # Reproducibility
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    train_loader, test_loader = build_dataloaders(cfg)

    all_results: List[Dict] = []
    for lv in cfg.lambda_values:
        result = run_experiment(cfg, lv, device, train_loader, test_loader)
        all_results.append(result)

    # -----------------------------------------------------------------------
    # Summary table
    # -----------------------------------------------------------------------
    log.info("\n%s", "=" * 70)
    log.info("%-10s %-14s %-14s %-16s", "Lambda", "Test Acc", "Sparsity%", "Compression")
    log.info("%s", "-" * 70)
    for r in all_results:
        log.info(
            "%-10.0e %-14.4f %-14.2f %-16.2f",
            r["lambda"], r["test_accuracy"], r["sparsity_pct"], r["compression_ratio"],
        )
    log.info("=" * 70)

    # Best model
    best = max(all_results, key=lambda r: r["test_accuracy"])
    log.info("Best model: λ = %.0e | Acc = %.4f", best["lambda"], best["test_accuracy"])

    # Save JSON
    results_dir = Path(cfg.results_dir)
    with open(results_dir / "results.json", "w") as f:
        json.dump(all_results, f, indent=2)
    log.info("Results saved → %s/results.json", results_dir)

    plot_comparison(all_results, results_dir)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Self-Pruning Neural Network — CIFAR-10")
    parser.add_argument("--epochs",      type=int,   default=40)
    parser.add_argument("--batch-size",  type=int,   default=256)
    parser.add_argument("--lr",          type=float, default=3e-3)
    parser.add_argument("--weight-decay",type=float, default=1e-4)
    parser.add_argument("--dropout",     type=float, default=0.35)
    parser.add_argument("--seed",        type=int,   default=42)
    parser.add_argument("--data-root",   type=str,   default="./data")
    parser.add_argument("--device",      type=str,   default="auto", choices=["auto","cpu","cuda","mps"])
    args = parser.parse_args()

    cfg = Config(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        dropout_rate=args.dropout,
        seed=args.seed,
        data_root=args.data_root,
        device=args.device,
    )
    main(cfg)
