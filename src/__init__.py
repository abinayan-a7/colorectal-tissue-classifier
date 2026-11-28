"""HistoCNN: Lightweight Colorectal Histopathology Patch Classification.

A modular PyTorch implementation of a 4-block custom Convolutional Neural Network
for classifying 9 colorectal tissue types on the NCT-CRC-HE dataset.
"""

from src.dataset import (
    CLASS_NAMES,
    HFSubsetDataset,
    build_datasets,
    build_external_test_dataset,
    make_loaders,
    make_transforms,
    official_classes,
)
from src.evaluate import classification_report, load_pretrained, predict, print_report
from src.model import HistoCNN, build_model

__all__ = [
    "HistoCNN",
    "build_model",
    "CLASS_NAMES",
    "official_classes",
    "make_transforms",
    "HFSubsetDataset",
    "build_datasets",
    "build_external_test_dataset",
    "make_loaders",
    "predict",
    "classification_report",
    "print_report",
    "load_pretrained",
]
