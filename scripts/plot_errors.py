"""Generate a visual grid of misclassified validation patches for error analysis.

Usage:
    python -m scripts.plot_errors --weights weights/histocnn_best.pth
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.dataset import build_datasets, official_classes
from src.evaluate import load_pretrained


def plot_misclassified_patches(
    weights_path: str = "weights/histocnn_best.pth",
    data_dir: str | None = None,
    focus_classes: list[str] | None = None,
    max_samples: int = 12,
    save_path: str = "assets/experiments/misclassified_patches.png",
) -> None:
    """Find and visualize high-confidence misclassified validation patches."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_pretrained(weights_path, device=device)
    _, val_ds = build_datasets(data_dir=data_dir)
    classes = official_classes()

    errors = []
    with torch.no_grad():
        for idx in range(len(val_ds)):
            tensor, label = val_ds[idx]
            logits = model(tensor.unsqueeze(0).to(device))
            probs = F.softmax(logits, dim=1).squeeze(0).cpu()
            pred = int(probs.argmax().item())
            if pred != label:
                true_cls = classes[label]
                if focus_classes and true_cls not in focus_classes:
                    continue
                # Unnormalize tensor from [-1, 1] back to [0, 1] for display
                img_vis = (tensor * 0.5 + 0.5).clamp(0, 1).permute(1, 2, 0).numpy()
                errors.append({
                    "image": img_vis,
                    "true": true_cls,
                    "pred": classes[pred],
                    "conf": float(probs[pred].item()),
                })

    if not errors:
        print("No misclassified samples found for the selected filter.")
        return

    # Sort by highest wrong confidence to highlight the most instructive failure modes
    errors.sort(key=lambda e: e["conf"], reverse=True)
    selected = errors[:max_samples]

    cols = 4
    rows = (len(selected) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(11, 2.8 * rows), dpi=300)
    axes_flat = list(axes.flat) if hasattr(axes, "flat") else [axes]

    for ax in axes_flat:
        ax.axis("off")

    for ax, err in zip(axes_flat, selected):
        ax.imshow(err["image"])
        ax.set_title(
            f"True: {err['true']} | Pred: {err['pred']}\n(Softmax: {err['conf'] * 100:.1f}%)",
            fontsize=9,
            fontweight="bold",
            color="#b22222",
        )

    subtitle = f"Focus: {', '.join(focus_classes)}" if focus_classes else "All 9 Classes"
    fig.suptitle(
        f"HistoCNN Error Analysis — Highest-Confidence Misclassifications ({subtitle})",
        fontsize=12,
        fontweight="bold",
        y=1.01,
    )
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved {len(selected)} misclassified patches to: {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize misclassified HistoCNN validation patches.")
    parser.add_argument("--weights", type=str, default=str(REPO_ROOT / "weights" / "histocnn_best.pth"))
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument(
        "--focus-classes",
        nargs="+",
        default=None,
        help="Optional list of true class codes to focus on (e.g. DEB STR)",
    )
    parser.add_argument("--max-samples", type=int, default=12)
    parser.add_argument(
        "--save-path",
        type=str,
        default=str(REPO_ROOT / "assets" / "experiments" / "misclassified_patches.png"),
    )
    args = parser.parse_args()

    plot_misclassified_patches(
        weights_path=args.weights,
        data_dir=args.data_dir,
        focus_classes=args.focus_classes,
        max_samples=args.max_samples,
        save_path=args.save_path,
    )
