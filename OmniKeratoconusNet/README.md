# OmniKeratoconusNet: Multimodal Deep Learning for Subclinical Keratoconus Detection

![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-1.10+-ee4c2c.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

Official PyTorch implementation of **OmniKeratoconusNet**, a multimodal adaptive inference framework designed for high-precision screening of subclinical (forme fruste) keratoconus.

## 📌 Overview

Early detection of subclinical keratoconus remains a critical challenge in ophthalmology due to the absence of obvious morphological abnormalities. **OmniKeratoconusNet** tackles this by decoupling visual topology and biomechanical logic. 

Our framework introduces a novel **Modality Dropout & Feature Decoupling (MDF)** mechanism. By stochastically dropping out visual or tabular features during training, the network is forced to independently mine hidden pathological rules, fundamentally preventing "modality collapse" and enabling robust zero-imputation adaptive inference in resource-constrained clinical settings (e.g., missing topographers).

### ✨ Key Features
- **Dual-Stream Encoder:** Integrates `Swin Transformer` (for non-Euclidean spatial topography) and `TabTransformer` (for dense biomechanical and optometric parameters).
- **Modality Dropout:** Overcomes lazy learning by dynamically blocking modality signals (P=15%).
- **Cross-Cohort Pseudo-Labeling (CCPD):** Elevates coarse labels into high-fidelity continuous pathological spaces.
- **Interpretable Manifold:** Achieves perfect orthogonal decoupling of spatial distortion and physical rules, validated by UMAP and Grad-CAM++.

## 📊 Performance Benchmark

Compared to state-of-the-art image-only models, OmniKeratoconusNet significantly bridges the diagnostic ambiguity in early-stage lesions.

| Modality                   | Architecture              | Normal (AUC) | Subclinical (AUC) | Severe (AUC) |
| :------------------------- | :------------------------ | :----------: | :---------------: | :----------: |
| Image Only                 | VGG16 / ResNet            |    0.9700    |      0.8900       |    1.0000    |
| Tabular Only               | Random Forest             |    0.9540    |      0.8830       |      -       |
| **Image + Tabular (Ours)** | **Swin + TabTransformer** |  **0.9685**  |    **0.9292**     |  **0.9893**  |

*(Detailed ROC curves and confusion matrices can be reproduced using the scripts provided in this repository.)*

## ⚙️ Installation

1. Clone this repository:
```bash
git clone [https://github.com/YourUsername/OmniKeratoconusNet.git](https://github.com/YourUsername/OmniKeratoconusNet.git)
cd OmniKeratoconusNet