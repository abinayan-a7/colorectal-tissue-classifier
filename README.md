# HistoCNN: Colorectal Histopathology Tissue Classifier

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch 2.x](https://img.shields.io/badge/PyTorch-2.x-EE4C2C.svg)](https://pytorch.org/)
[![MLflow](https://img.shields.io/badge/MLflow-Tracking-0194E2.svg?logo=mlflow&logoColor=white)](https://mlflow.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Colab Notebook](https://img.shields.io/badge/Open%20in%20Colab-F9AB00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/abinayan-a7/colorectal-tissue-classifier/blob/main/notebooks/colab_training.ipynb)

A PyTorch project implementing **HistoCNN**, a lightweight 4-block Convolutional Neural Network (**308,361 trainable parameters**, `1.19 MB`) built and trained from scratch to classify H&E-stained colorectal histopathology image patches into **9 histological tissue classes**.

<p align="center">
  <img src="assets/sample_patches.png" alt="NCT-CRC-HE 9 Histological Tissue Classes" width="760"/>
</p>

---

## Problem Context

In computational pathology, automatically classifying small tissue patches extracted from Whole Slide Images (WSIs) is a foundational step for downstream tasks such as tissue-region mapping, tumor–stroma ratio quantification, and automated slide triage.

> **Disclaimer:** This project is an educational and research-oriented ML portfolio piece. It classifies image patches into histological tissue categories and is **not** a clinically validated diagnostic system for colorectal cancer.

---

## Dataset & Splitting Methodology

### Training & Internal Validation Subset (`NCT_CRC_HE_100K`)
- **Source:** [`1aurent/NCT-CRC-HE`](https://huggingface.co/datasets/1aurent/NCT-CRC-HE) (Kather et al., 2018), H&E patches at $0.5\ \mu\text{m/px}$ resized from $224 \times 224$ to $64 \times 64$ RGB.
- **Subset:** 9,000 balanced patches (1,000 per class), shuffled with `seed=42` and split **85% training (7,650 patches) / 15% validation (1,350 patches)**.
- **Patient-Level Leakage Note:** The Hugging Face `NCT_CRC_HE_100K` split exposes only `image` and `label` columns (no patient or slide IDs), so this 85/15 split is a **patch-level split** where patches from the same patient may appear in both training and validation.

### Patient-Independent Held-Out Evaluation (`CRC_VAL_HE_7K`)
To measure out-of-patient generalization without patient-level leakage, the trained checkpoint (`weights/histocnn_best.pth`) is also evaluated on the official **`CRC_VAL_HE_7K`** validation split: **7,180 patches from 50 unseen colorectal adenocarcinoma patients** with **zero patient overlap** with the 86 patients in `NCT_CRC_HE_100K`. Note that `CRC_VAL_HE_7K` is drawn from the NCT tissue bank (while `NCT_CRC_HE_100K` includes samples from both NCT and UMM), so this establishes generalization across unseen patients rather than across an independent external hospital or institution.

| Index | Code | Histological Tissue Class | Description |
|:---:|:---:|:---|:---|
| `0` | **ADI** | Adipose | Fat tissue cells |
| `1` | **BACK** | Background | Empty slide background / clear glass |
| `2` | **DEB** | Debris | Necrotic tissue fragments and cellular debris |
| `3` | **LYM** | Lymphocytes | Immune / inflammatory cell clusters |
| `4` | **MUC** | Mucus | Extracellular mucin pools |
| `5` | **MUS** | Smooth Muscle | Smooth muscle tissue layers |
| `6` | **NORM** | Normal Mucosa | Healthy colon crypts and epithelium |
| `7` | **STR** | Stroma | Cancer-associated connective tissue |
| `8` | **TUM** | Tumor | Colorectal adenocarcinoma epithelium |

---

## Model Architecture

Instead of fine-tuning a large pretrained backbone (e.g., ResNet-50), **HistoCNN** is trained from scratch with 4 convolutional blocks and a compact classifier head:

- **Total Trainable Parameters:** 308,361 (`1.19 MB` FP32 checkpoint)
- **Data Augmentation (Train):** Random horizontal and vertical flips ($p=0.5$)
- **Normalization:** Per-channel mean `(0.5, 0.5, 0.5)`, std `(0.5, 0.5, 0.5)`
- **Optimizer & Loss:** AdamW ($\text{weight decay}=10^{-4}$) with Cross-Entropy Loss on raw logits

```text
Input Patch: (3, 64, 64)
    │
    ├── Block 1: Conv2d(3 -> 32, 3x3, pad=1) -> BatchNorm2d -> ReLU -> MaxPool2d(2, 2)         => (32, 32, 32)
    ├── Block 2: Conv2d(32 -> 64, 3x3, pad=1) -> BatchNorm2d -> ReLU -> MaxPool2d(2, 2)        => (64, 16, 16)
    ├── Block 3: Conv2d(64 -> 128, 3x3, pad=1) -> BatchNorm2d -> ReLU -> MaxPool2d(2, 2)       => (128, 8, 8)
    ├── Block 4: Conv2d(128 -> 128, 3x3, pad=1) -> BatchNorm2d -> ReLU -> AdaptiveAvgPool(2,2) => (128, 2, 2)
    │
Flatten: 128 * 2 * 2 = 512 features
    │
    ├── Linear(512 -> 128) -> ReLU -> Dropout(p=0.3)
    └── Linear(128 -> 9)
    │
Output Logits: (N, 9)
```

---

## Hyperparameter Experimentation (MLflow)

Hyperparameter tuning was tracked across 4 candidate runs using **MLflow** (`came_assignment_02_tuning` in [`notebooks/colab_training.ipynb`](notebooks/colab_training.ipynb)), selecting the best checkpoint by **validation macro recall**:

| Run Name | Learning Rate | Epochs | Batch Size | LR Scheduler | Role |
|:---|:---:|:---:|:---:|:---:|:---:|
| `run_baseline_lr1e3_ep12_bs32` | $1.0 \times 10^{-3}$ | 12 | 32 | Constant | Baseline |
| `run_cosine_lr1e3_ep16_bs32` | $1.0 \times 10^{-3}$ | 16 | 32 | Cosine Annealing | Candidate 1 |
| `run_cosine_lr7e4_ep18_bs32` | $7.0 \times 10^{-4}$ | 18 | 32 | Cosine Annealing | Candidate 2 |
| **`run_bs64_lr12e3_ep16`** | **$1.2 \times 10^{-3}$** | **16** | **64** | **Cosine Annealing** | **Best** |

**Key Takeaways from the Sweep:**
- Switching from a constant learning rate (`Baseline`) to **Cosine Annealing** reduced late-epoch validation oscillation and improved peak macro recall.
- Lowering the initial learning rate to $7.0 \times 10^{-4}$ (`Candidate 2`) slowed early convergence without surpassing the higher-LR cosine runs within 18 epochs.
- Pairing a larger batch size (`64`) with a slightly higher initial learning rate ($1.2 \times 10^{-3}$) and Cosine Annealing (`run_bs64_lr12e3_ep16`) produced the smoothest updates and highest validation macro recall.

> To regenerate full epoch-by-epoch training/validation curves and sweep comparison charts locally into `assets/experiments/`, run `python -m scripts.plot_experiments --run-sweep`.

---

## Evaluation Results

### Summary: Patch-Level Validation vs. Patient-Independent Held-Out Evaluation

Evaluated using [`weights/histocnn_best.pth`](weights/histocnn_best.pth):

| Evaluation Split | Patients | Patches | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **Internal Validation** (`NCT_CRC_HE_100K`, patch-level 15% split) | Shared pool (86) | 1,350 | **94.30%** | **94.36%** | **94.25%** | **94.25%** |
| **Patient-Independent Held-Out** (`CRC_VAL_HE_7K`, NCT tissue bank) | 50 unseen patients | 7,180 | **86.50%** | **82.96%** | **82.91%** | **81.88%** |

<p align="center">
  <img src="assets/experiments/val_vs_external_comparison.png" alt="Internal Validation vs Patient-Independent Held-Out Evaluation Comparison" width="850"/>
</p>

### Per-Class Precision, Recall, and F1-Score

#### 1. Internal Validation Split (1,350 patches, patch-level split)

| Class | Precision | Recall | F1-Score | Support |
|:---|:---:|:---:|:---:|:---:|
| **ADI** | 99.29% | 98.58% | 98.93% | 141 |
| **BACK** | 96.99% | 99.38% | 98.17% | 162 |
| **DEB** | 94.40% | 86.76% | 90.42% | 136 |
| **LYM** | 100.00% | 98.12% | 99.05% | 160 |
| **MUC** | 96.62% | 91.67% | 94.08% | 156 |
| **MUS** | 88.61% | 94.59% | 91.50% | 148 |
| **NORM** | 90.32% | 97.22% | 93.65% | 144 |
| **STR** | 87.90% | 86.79% | 87.34% | 159 |
| **TUM** | 95.14% | 95.14% | 95.14% | 144 |

<p align="center">
  <img src="assets/confusion_matrix.png" alt="HistoCNN Internal Validation Confusion Matrix" width="760"/>
</p>

#### 2. Patient-Independent Held-Out Evaluation (`CRC_VAL_HE_7K`, 7,180 patches, 50 unseen patients)

| Class | Precision | Recall | F1-Score | Support |
|:---|:---:|:---:|:---:|:---:|
| **ADI** | 96.56% | 88.12% | 92.15% | 1,338 |
| **BACK** | 90.88% | 100.00% | 95.22% | 847 |
| **DEB** | 54.65% | 71.09% | 61.79% | 339 |
| **LYM** | 98.55% | 96.37% | 97.45% | 634 |
| **MUC** | 98.13% | 76.04% | 85.68% | 1,035 |
| **MUS** | 68.66% | 85.14% | 76.02% | 592 |
| **NORM** | 73.47% | 94.20% | 82.55% | 741 |
| **STR** | 71.19% | 39.90% | 51.14% | 421 |
| **TUM** | 94.53% | 95.38% | 94.95% | 1,233 |

<p align="center">
  <img src="assets/experiments/external_confusion_matrix.png" alt="HistoCNN External Patient-Independent Test Confusion Matrix" width="760"/>
</p>

---

## Error Analysis & Generalization Findings

1. **Quantifying the Patch-Level vs. Patient-Level Gap:** Moving from the patch-level validation split to 50 completely unseen patients (`CRC_VAL_HE_7K`) lowers overall accuracy by **7.80 percentage points** (94.30% → 86.50%) and macro recall by **11.34 percentage points** (94.25% → 82.91%). This highlights how patch-level splitting can produce optimistic estimates due to shared patient staining and morphology.
2. **Strong Cross-Patient Generalization on Distinct Morphologies:** Despite having only 308k parameters and $64 \times 64$ inputs, **TUM** (**94.95% F1**, 95.38% recall), **LYM** (**97.45% F1**), and **BACK** (**95.22% F1**) generalize well to unseen patients.
3. **Hardest Classes — Stroma (`STR`) & Debris (`DEB`):**
   - On internal validation, `DEB` (86.76% recall) is most often confused with `STR` (11 patches) and `MUS` (4 patches), while `STR` (86.79% recall) is most often confused with `MUS` (13 patches) and `DEB` (5 patches).
   - On unseen patients (`CRC_VAL_HE_7K`), this fibrous/necrotic confusion intensifies: `STR` recall drops to **39.90%** (113 patches misclassified as `DEB`, 92 as `MUS`), and `MUC` sees 197 patches confused with `NORM`.
   - **Why & Next Steps:** Smooth muscle, stroma, and cellular debris share eosinophilic fibrous textures that blur together at $64 \times 64$ resolution without stain/color augmentation. Training with stain jitter (`ColorJitter`), higher input resolution ($128 \times 128$ or $224 \times 224$), and class-weighted loss would directly target these failure modes.

---

## Single-Image Inference

Run inference on any histopathology patch image using [`predict.py`](predict.py):

```bash
python predict.py --image assets/sample_tumor.png
```

Example output (actual model output on [`assets/sample_tumor.png`](assets/sample_tumor.png)):

```text
Prediction: TUM (Colorectal Adenocarcinoma Epithelium (Tumor))
Confidence: 99.97% (uncalibrated softmax score)

Class softmax scores:
  ADI  :   0.00%
  BACK :   0.00%
  DEB  :   0.00%
  LYM  :   0.00%
  MUC  :   0.00%
  MUS  :   0.00%
  NORM :   0.03%
  STR  :   0.00%
  TUM  :  99.97% <--
```

> Note: Output scores are raw **uncalibrated softmax confidence scores**, not calibrated clinical probabilities. Pass `--json` for machine-readable output.

---

## Limitations & Methodological Notes

- **Subset Size & Resolution:** Trained on 9,000 patches (9% of `NCT_CRC_HE_100K`) downsampled from $224 \times 224$ to $64 \times 64$, which discards fine nuclear and fibrous detail.
- **Patch-Level Validation Split:** The internal 85/15 split is patch-level because `1aurent/NCT-CRC-HE` does not include patient IDs; patient-independent held-out evaluation on `CRC_VAL_HE_7K` is reported alongside it for transparency.
- **Single-Biobank Held-Out Cohort:** Because `CRC_VAL_HE_7K` originates from the NCT tissue bank (overlapping at the institution level with `NCT_CRC_HE_100K`, which combines NCT and UMM), it evaluates generalization to unseen patients but does not establish multi-institution generalization.
- **Validation-Set Model Selection:** The same 1,350-patch validation split was used to select hyperparameters and checkpoint epochs, which can introduce mild validation-set overfitting (mitigated by reporting `CRC_VAL_HE_7K` as an untouched held-out set).
- **Calibration & Domain Shift:** Softmax outputs have not been calibrated (e.g., via temperature scaling), and performance is sensitive to H&E staining and scanner variation across cohorts.
- **Non-Clinical Scope:** Intended strictly for educational and benchmarking purposes — not for clinical diagnosis.

---

## Reproducibility

- **Random Seed:** `42` (dataset shuffle + PyTorch initialization; configurable via `--seed`).
- **Dataset:** `1aurent/NCT-CRC-HE` (`NCT_CRC_HE_100K` for train/val subset, `CRC_VAL_HE_7K` for external test).
- **Tested Environments:**
  - Training sweep: Google Colab (Python 3.10, PyTorch 2.x, NVIDIA Tesla T4 GPU).
  - External evaluation & CLI verification: Linux (Python 3.14, PyTorch 2.14.1+cu130, NVIDIA GeForce RTX 4060 Laptop GPU).
- **Dependencies:** Minimum versions are listed in [`requirements.txt`](requirements.txt).

---

## Project Structure

```text
colorectal-tissue-classifier/
├── assets/
│   ├── experiments/
│   │   ├── external_confusion_matrix.png   # Patient-independent CRC_VAL_HE_7K confusion matrix
│   │   └── val_vs_external_comparison.png  # Per-class Recall & F1 generalization gap chart
│   ├── confusion_matrix.png                # Internal validation confusion matrix heatmap
│   ├── sample_patches.png                  # 3x3 sample grid of the 9 histological tissue classes
│   └── sample_tumor.png                    # Sample TUM patch for single-image inference demo
├── notebooks/
│   └── colab_training.ipynb                # Google Colab notebook with MLflow multi-run sweep
├── scripts/
│   ├── __init__.py
│   ├── plot_errors.py                      # Visualizes highest-confidence misclassified patches
│   ├── plot_experiments.py                 # Generates training/val curves & sweep comparisons
│   ├── plot_results.py                     # Generates the confusion matrix heatmap
│   └── plot_samples.py                     # Generates the 3x3 sample patch grid
├── src/
│   ├── __init__.py
│   ├── dataset.py                          # Transforms, HF streaming (val + external test), DataLoaders
│   ├── evaluate.py                         # Inference, full per-class metrics, and external test CLI
│   ├── model.py                            # HistoCNN architecture (~308k params)
│   └── train.py                            # Training loop with CosineAnnealingLR and checkpointing
├── weights/
│   └── histocnn_best.pth                   # Trained winning model weights (1.19 MB)
├── predict.py                              # Single-image inference CLI
├── .gitignore
├── LICENSE
├── requirements.txt
└── README.md
```

---

## How to Run

### 1. Setup
```bash
git clone https://github.com/abinayan-a7/colorectal-tissue-classifier.git
cd colorectal-tissue-classifier

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Single-Image Inference
```bash
python predict.py --image assets/sample_tumor.png
```

### 3. Evaluate Pretrained Weights
```bash
# Internal patch-level validation split (1,350 patches)
python -m src.evaluate --weights weights/histocnn_best.pth --split val

# Patient-independent external test set (CRC_VAL_HE_7K, 7,180 patches, 50 unseen patients)
python -m src.evaluate --weights weights/histocnn_best.pth --split external_test
```

### 4. Train from Scratch
```bash
# With Cosine Annealing LR (default)
python -m src.train --epochs 16 --batch-size 64 --lr 0.0012 --use-cosine-lr --save-path weights/histocnn_custom.pth

# With constant LR
python -m src.train --epochs 12 --batch-size 32 --lr 0.001 --no-use-cosine-lr --save-path weights/histocnn_baseline.pth
```

### 5. Generate Plots & Error Analysis
```bash
python -m scripts.plot_samples --save-path assets/sample_patches.png
python -m scripts.plot_results --save-path assets/confusion_matrix.png
python -m scripts.plot_experiments --run-sweep
python -m scripts.plot_errors --focus-classes DEB STR
```

---

## References & Licensing
- **Dataset:** Kather, J. N., et al. (2018). [*100,000 histological images of human colorectal cancer and healthy tissue*](https://doi.org/10.5281/zenodo.1214456). Zenodo / Hugging Face (`1aurent/NCT-CRC-HE`). Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **Code License:** All original source code in this repository is licensed under the [MIT License](LICENSE).
- **Sample Images:** The sample tissue patch images included in `assets/` (`sample_patches.png`, `sample_tumor.png`) are derived from Kather et al. (2018) and remain licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
