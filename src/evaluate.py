"""Inference, evaluation metrics, and pretrained weight loading for HistoCNN."""

import argparse
import sys
from pathlib import Path

# Add project root to sys.path if invoked directly
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
from torch.utils.data import DataLoader
from src.dataset import (
    build_datasets,
    build_external_test_dataset,
    make_loaders,
    official_classes,
)
from src.model import build_model


def predict(model: torch.nn.Module, loader, device: torch.device) -> torch.Tensor:
    """Run inference and return a 1-D CPU torch.long tensor of predicted class indices."""
    model.eval()
    model.to(device)
    all_preds = []
    with torch.no_grad():
        for batch in loader:
            images = batch[0] if isinstance(batch, (list, tuple)) else batch
            images = images.to(device)
            logits = model(images)
            all_preds.append(logits.argmax(dim=1).cpu())
    return torch.cat(all_preds).long()


def classification_report(y_true: torch.Tensor, y_pred: torch.Tensor, num_classes: int = 9) -> dict:
    """Compute overall accuracy, macro precision/recall/F1, per-class metrics, and confusion matrix.

    Args:
        y_true: 1-D torch.Tensor of ground truth class indices.
        y_pred: 1-D torch.Tensor of predicted class indices.
        num_classes: Number of distinct classes (default: 9).

    Returns:
        dict with:
            - 'accuracy': float
            - 'macro_precision': float
            - 'macro_recall': float
            - 'macro_f1': float
            - 'per_class': dict[str, dict[str, float | int]]
            - 'confusion': torch.Tensor of shape (num_classes, num_classes) and dtype torch.long
    """
    y_true = y_true.long()
    y_pred = y_pred.long()

    total = y_true.size(0)
    accuracy = (y_true == y_pred).sum().item() / total if total > 0 else 0.0

    confusion = torch.zeros(num_classes, num_classes, dtype=torch.long)
    for t, p in zip(y_true, y_pred):
        confusion[t.item(), p.item()] += 1

    classes = official_classes()
    precisions, recalls, f1s = [], [], []
    per_class: dict[str, dict[str, float | int]] = {}

    for c in range(num_classes):
        tp = int(confusion[c, c].item())
        support = int(confusion[c, :].sum().item())
        pred_pos = int(confusion[:, c].sum().item())

        precision = tp / pred_pos if pred_pos > 0 else 0.0
        recall = tp / support if support > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        cls_name = classes[c] if c < len(classes) else str(c)
        per_class[cls_name] = {
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "support": support,
            "correct": tp,
        }
        if support > 0:
            precisions.append(precision)
            recalls.append(recall)
            f1s.append(f1)

    macro_precision = sum(precisions) / len(precisions) if precisions else 0.0
    macro_recall = sum(recalls) / len(recalls) if recalls else 0.0
    macro_f1 = sum(f1s) / len(f1s) if f1s else 0.0

    return {
        "accuracy": float(accuracy),
        "macro_precision": float(macro_precision),
        "macro_recall": float(macro_recall),
        "macro_f1": float(macro_f1),
        "per_class": per_class,
        "confusion": confusion,
    }


def load_pretrained(weights_path: str, device: torch.device = torch.device("cpu")) -> torch.nn.Module:
    """Load a saved state_dict (.pth) into HistoCNN.

    Args:
        weights_path: Path to the .pth state_dict file.
        device: Target torch device (CPU or CUDA).

    Returns:
        HistoCNN model in eval mode on the requested device.
    """
    model = build_model(len(official_classes()))
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    # Cast float16 tensors back to float32 if compressed
    state = {k: v.float() if v.is_floating_point() else v for k, v in state.items()}
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def print_report(report: dict, title: str = "HistoCNN Validation Performance") -> None:
    """Pretty-print overall metrics, per-class precision/recall/F1 table, and confusion matrix."""
    classes = official_classes()
    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)
    print(f"  Overall Accuracy : {report['accuracy'] * 100:.2f}%")
    print(f"  Macro Precision  : {report['macro_precision'] * 100:.2f}%")
    print(f"  Macro Recall     : {report['macro_recall'] * 100:.2f}%")
    print(f"  Macro F1-Score   : {report['macro_f1'] * 100:.2f}%")
    print("\nPer-Class Metrics:")
    print(f"  {'Class':<6} {'Precision':>10} {'Recall':>10} {'F1-Score':>10} {'Support':>9}")
    print("  " + "-" * 49)
    for cls in classes:
        m = report["per_class"][cls]
        print(
            f"  {cls:<6} {m['precision'] * 100:>9.2f}% {m['recall'] * 100:>9.2f}% "
            f"{m['f1'] * 100:>9.2f}% {m['support']:>9d}"
        )
    print("\nConfusion Matrix (Rows: True, Columns: Predicted):")
    header = "       " + " ".join(f"{c:>6}" for c in classes)
    print(header)
    for i, row in enumerate(report["confusion"]):
        row_str = f"{classes[i]:<6} " + " ".join(f"{val:>6d}" for val in row.tolist())
        print(row_str)
    print("=" * 65)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate HistoCNN on validation or external test data.")
    parser.add_argument("--weights", type=str, default="weights/histocnn_best.pth", help="Path to weights file")
    parser.add_argument("--data-dir", type=str, default=None, help="Local data directory with train/validation folders")
    parser.add_argument(
        "--split",
        type=str,
        choices=["val", "external_test"],
        default="val",
        help="Dataset split: 'val' (1,350-patch split) or 'external_test' (patient-independent CRC_VAL_HE_7K)",
    )
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size for evaluation")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading weights from: {args.weights} (device: {device})")
    model = load_pretrained(args.weights, device)
    print("Pretrained HistoCNN loaded successfully!")

    try:
        if args.split == "external_test":
            print("Streaming patient-independent external test set (CRC_VAL_HE_7K, 7,180 patches)...")
            eval_dataset = build_external_test_dataset()
            eval_loader = DataLoader(eval_dataset, batch_size=args.batch_size, shuffle=False)
            title = "HistoCNN External Patient-Independent Test Performance (CRC_VAL_HE_7K)"
        else:
            print("Building validation dataset (1,350-patch split)...")
            _, val_dataset = build_datasets(data_dir=args.data_dir)
            _, eval_loader = make_loaders(val_dataset, val_dataset, batch_size=args.batch_size)
            title = "HistoCNN Validation Performance (Patch-Level Split)"
    except Exception as e:
        print(f"Could not load dataset ({e}). Specify local folder with --data-dir.")
        sys.exit(1)

    print("Running inference...")
    preds = predict(model, eval_loader, device)
    y_true = torch.cat([labels for _, labels in eval_loader])

    report = classification_report(y_true, preds)
    print_report(report, title=title)
