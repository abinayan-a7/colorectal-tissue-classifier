"""Generate training/validation curves and hyperparameter sweep comparison plots.

Usage:
    # Run the 4-run hyperparameter sweep and save plots to assets/experiments/
    python -m scripts.plot_experiments --run-sweep

    # Or plot from an existing sweep JSON file
    python -m scripts.plot_experiments --results-json assets/experiments/sweep_results.json
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.dataset import build_datasets, make_loaders
from src.train import train_model

SWEEP_CONFIGS = [
    {
        "name": "Baseline (LR=1e-3, BS=32, Constant)",
        "run_id": "run_baseline_lr1e3_ep12_bs32",
        "lr": 1e-3,
        "epochs": 12,
        "batch_size": 32,
        "weight_decay": 1e-4,
        "use_cosine_lr": False,
    },
    {
        "name": "Cosine (LR=1e-3, BS=32, Ep=16)",
        "run_id": "run_cosine_lr1e3_ep16_bs32",
        "lr": 1e-3,
        "epochs": 16,
        "batch_size": 32,
        "weight_decay": 1e-4,
        "use_cosine_lr": True,
    },
    {
        "name": "Cosine (LR=7e-4, BS=32, Ep=18)",
        "run_id": "run_cosine_lr7e4_ep18_bs32",
        "lr": 7e-4,
        "epochs": 18,
        "batch_size": 32,
        "weight_decay": 1e-4,
        "use_cosine_lr": True,
    },
    {
        "name": "Best (LR=1.2e-3, BS=64, Cosine)",
        "run_id": "run_bs64_lr12e3_ep16",
        "lr": 1.2e-3,
        "epochs": 16,
        "batch_size": 64,
        "weight_decay": 1e-4,
        "use_cosine_lr": True,
    },
]


def run_sweep(data_dir: str | None = None, seed: int = 42) -> list[dict]:
    """Run all 4 sweep configurations on the same dataset split and return results."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading dataset for hyperparameter sweep (device: {device})...")
    train_ds, val_ds = build_datasets(data_dir=data_dir, seed=seed)

    results = []
    for cfg in SWEEP_CONFIGS:
        print(f"\n{'=' * 75}\nRunning {cfg['run_id']}\n{'=' * 75}")
        train_loader, val_loader = make_loaders(train_ds, val_ds, batch_size=cfg["batch_size"])
        _, history = train_model(
            train_loader,
            val_loader,
            epochs=cfg["epochs"],
            lr=cfg["lr"],
            weight_decay=cfg["weight_decay"],
            use_cosine_lr=cfg["use_cosine_lr"],
            seed=seed,
            device=device,
        )
        best_epoch = max(history, key=lambda h: h["val_macro_recall"])
        results.append({
            "config": cfg,
            "best_val_macro_recall": best_epoch["val_macro_recall"],
            "best_val_acc": best_epoch["val_acc"],
            "best_epoch": best_epoch["epoch"],
            "history": history,
        })
    return results


def plot_best_training_curves(best_run: dict, out_path: Path) -> None:
    """Plot Train vs Val Loss, Train vs Val Accuracy, and Val Macro Recall for the winning run."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    history = best_run["history"]
    epochs = [h["epoch"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_loss = [h["val_loss"] for h in history]
    train_acc = [h["train_acc"] * 100 for h in history]
    val_acc = [h["val_acc"] * 100 for h in history]
    val_recall = [h["val_macro_recall"] * 100 for h in history]
    best_ep = best_run["best_epoch"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=300)

    # Loss
    axes[0].plot(epochs, train_loss, marker="o", markersize=4, label="Train Loss", color="#1f77b4")
    axes[0].plot(epochs, val_loss, marker="s", markersize=4, label="Val Loss", color="#d62728")
    axes[0].axvline(best_ep, linestyle="--", color="gray", alpha=0.7, label=f"Best Epoch ({best_ep})")
    axes[0].set_title("Cross-Entropy Loss", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)

    # Accuracy
    axes[1].plot(epochs, train_acc, marker="o", markersize=4, label="Train Acc", color="#1f77b4")
    axes[1].plot(epochs, val_acc, marker="s", markersize=4, label="Val Acc", color="#2ca02c")
    axes[1].axvline(best_ep, linestyle="--", color="gray", alpha=0.7, label=f"Best Epoch ({best_ep})")
    axes[1].set_title("Classification Accuracy", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8)

    # Macro Recall
    axes[2].plot(epochs, val_recall, marker="D", markersize=4, label="Val Macro Recall", color="#9467bd")
    axes[2].axvline(best_ep, linestyle="--", color="gray", alpha=0.7, label=f"Best Epoch ({best_ep})")
    axes[2].set_title("Validation Macro Recall", fontweight="bold")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Macro Recall (%)")
    axes[2].grid(alpha=0.3)
    axes[2].legend(fontsize=8)

    cfg = best_run["config"]
    fig.suptitle(
        f"HistoCNN Training Curves — {cfg['run_id']} "
        f"(LR={cfg['lr']}, BS={cfg['batch_size']}, Cosine={cfg['use_cosine_lr']})",
        fontsize=12,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved training curves to: {out_path}")


def plot_experiment_comparison(results: list[dict], out_path: Path) -> None:
    """Plot validation macro recall trajectories and peak metric bar comparison across runs."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0), dpi=300)

    colors = ["#7f7f7f", "#1f77b4", "#ff7f0e", "#2ca02c"]
    for idx, run in enumerate(results):
        epochs = [h["epoch"] for h in run["history"]]
        recalls = [h["val_macro_recall"] * 100 for h in run["history"]]
        axes[0].plot(
            epochs,
            recalls,
            marker="o",
            markersize=4,
            linewidth=2.0 if idx == len(results) - 1 else 1.5,
            color=colors[idx % len(colors)],
            label=run["config"]["name"],
        )

    axes[0].set_title("Validation Macro Recall Across Epochs", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Val Macro Recall (%)")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8, loc="lower right")

    names = [r["config"]["run_id"] for r in results]
    peak_recalls = [r["best_val_macro_recall"] * 100 for r in results]
    peak_accs = [r["best_val_acc"] * 100 for r in results]

    x = np.arange(len(names))
    width = 0.35
    bars1 = axes[1].bar(x - width / 2, peak_accs, width, label="Best Val Accuracy (%)", color="#4c78a8")
    bars2 = axes[1].bar(x + width / 2, peak_recalls, width, label="Best Val Macro Recall (%)", color="#54a24b")

    min_val = min(min(peak_accs), min(peak_recalls))
    axes[1].set_ylim(max(0, min_val - 4), 100)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, rotation=20, ha="right", fontsize=8)
    axes[1].set_ylabel("Score (%)")
    axes[1].set_title("Hyperparameter Sweep Comparison", fontweight="bold")
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend(fontsize=8)

    for bars in (bars1, bars2):
        for bar in bars:
            h = bar.get_height()
            axes[1].text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.15,
                f"{h:.2f}%",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    fig.suptitle("HistoCNN Hyperparameter Experiment Comparison", fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved experiment comparison plot to: {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run/plot HistoCNN hyperparameter experiments.")
    parser.add_argument("--run-sweep", action="store_true", help="Run the 4-configuration sweep before plotting")
    parser.add_argument(
        "--results-json",
        type=str,
        default=str(REPO_ROOT / "assets" / "experiments" / "sweep_results.json"),
        help="Path to load or save sweep results JSON",
    )
    parser.add_argument("--data-dir", type=str, default=None, help="Optional local data directory")
    parser.add_argument("--out-dir", type=str, default=str(REPO_ROOT / "assets" / "experiments"))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = Path(args.results_json)

    if args.run_sweep:
        results = run_sweep(data_dir=args.data_dir)
        results_path.parent.mkdir(parents=True, exist_ok=True)
        with open(results_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Saved sweep results JSON to: {results_path}")
    else:
        with open(results_path) as f:
            results = json.load(f)

    best_run = max(results, key=lambda r: r["best_val_macro_recall"])
    plot_best_training_curves(best_run, out_dir / "training_curves.png")
    plot_experiment_comparison(results, out_dir / "experiment_comparison.png")
