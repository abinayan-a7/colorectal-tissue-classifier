"""Single-image inference CLI for HistoCNN colorectal tissue classification.

Example:
    python predict.py --image assets/sample_tumor.png
"""

import argparse
import json
import sys
from pathlib import Path

from PIL import Image
import torch
import torch.nn.functional as F

from src.dataset import CLASS_NAMES, make_transforms, official_classes
from src.evaluate import load_pretrained


def predict_image(
    image_path: str | Path,
    weights_path: str | Path = "weights/histocnn_best.pth",
    device: torch.device | None = None,
) -> dict:
    """Run HistoCNN inference on a single histopathology image patch.

    Args:
        image_path: Path to an RGB/grayscale histopathology patch image.
        weights_path: Path to saved HistoCNN `.pth` weights.
        device: Torch device to run inference on (defaults to CUDA if available).

    Returns:
        Dictionary with predicted class code, full tissue name, top softmax
        confidence score, and uncalibrated softmax scores for all 9 classes.
    """
    image_path = Path(image_path)
    if not image_path.is_file():
        raise FileNotFoundError(f"Image file not found: {image_path}")

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = load_pretrained(str(weights_path), device=device)
    transform = make_transforms(train=False)

    image = Image.open(image_path).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor)
        scores = F.softmax(logits, dim=1).squeeze(0).cpu().tolist()

    classes = official_classes()
    pred_idx = int(torch.tensor(scores).argmax().item())
    pred_code = classes[pred_idx]

    return {
        "image": str(image_path),
        "prediction": pred_code,
        "tissue_name": CLASS_NAMES[pred_code],
        "confidence": float(scores[pred_idx]),
        "softmax_scores": {cls: float(score) for cls, score in zip(classes, scores)},
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predict colorectal tissue class for a single H&E image patch."
    )
    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Path to the input histopathology image patch (.png, .jpg, .tif)",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default="weights/histocnn_best.pth",
        help="Path to trained HistoCNN weights (default: weights/histocnn_best.pth)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        choices=["cpu", "cuda"],
        help="Device override (default: auto-detect CUDA/CPU)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output prediction result as formatted JSON",
    )
    args = parser.parse_args()

    device = torch.device(args.device) if args.device else None
    try:
        result = predict_image(args.image, weights_path=args.weights, device=device)
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    if args.json:
        print(json.dumps(result, indent=2))
        return

    print(f"Prediction: {result['prediction']} ({result['tissue_name']})")
    print(f"Confidence: {result['confidence'] * 100:.2f}% (uncalibrated softmax score)")
    print("\nClass softmax scores:")
    for cls, score in result["softmax_scores"].items():
        marker = " <--" if cls == result["prediction"] else ""
        print(f"  {cls:<5}: {score * 100:6.2f}%{marker}")


if __name__ == "__main__":
    main()
