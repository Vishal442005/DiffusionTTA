<div align="center">

# DiffusionTTA: Zero-Calibration EEG Motor Imagery Decoding via Riemannian Resting-State Latent Diffusion and Backpropagation-Free Test-Time Adaptation

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%20%7C%203.10%20%7C%203.11-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Target: Journal of Neural Engineering](https://img.shields.io/badge/Target-Journal%20of%20Neural%20Engineering%20(JNE)-00629B.svg)](manuscript/main.tex)
[![Reproducibility](https://img.shields.io/badge/Status-100%25%20Empirically%20Reproducible-success.svg)](reproduce_all.py)

Official PyTorch implementation and reproducible benchmark suite for **DiffusionTTA** (targeting *Journal of Neural Engineering*).

</div>

---

## Overview

**DiffusionTTA** eliminates active user calibration in motor imagery Brain-Computer Interfaces (BCIs) through three mathematically grounded stages:
1. **FBConformer + Riemannian Euclidean Alignment (EA)**: Multi-band Gabor filter-bank decomposition with depthwise spatial filters and temporal log-variance pooling over EA-whitened EEG trials.
2. **Riemannian Resting-State Latent Diffusion (RS-LDM)**: Projects 30-second passive resting EEG onto the SPD manifold tangent space around the cohort Fréchet mean $\mathbf{\Sigma}_{\text{ref}}$ to condition a latent diffusion model that adapts the decision boundary prior to task onset.
3. **Backpropagation-Free Test-Time Adaptation (BFT)**: Combines forward-only BatchNorm moment calibration, $K=6$ covariance-preserving neurophysiological views, and a strictly convex KL-regularized `ReliabilityRanker` on the probability simplex $\Delta^K$.

---

## Empirical Benchmarks (124 Subjects Across 3 Datasets)

All results below are computed directly from trained PyTorch models under strict subject-disjoint LOSO / 10-fold CV (`reproduce_all.py`):

| Method | PhysioNet MI ($N=106$ of 109, 4-Class) | BCI IV-2a ($N=9$, 4-Class LOSO) | BCI IV-2b ($N=9$, 2-Class LOSO) |
| :--- | :---: | :---: | :---: |
| **Raw Unaligned** | 53.56% ± 15.16% | 48.42% ± 12.44% | 71.94% ± 8.38% |
| **Euclidean Alignment (EA Only)** | 54.56% ± 14.45% | 52.24% ± 10.95% | 72.18% ± 7.63% |
| **TENT (Gradient TTA)** | 55.77% ± 15.65% | 55.17% ± 10.09% | 73.74% ± 9.05% |
| **EA + RS-LDM** | 54.74% ± 14.46% | 52.22% ± 10.75% | 72.26% ± 7.95% |
| **EA + RS-LDM + Uniform BFT** | 55.65% ± 15.31% | 54.17% ± 11.13% | 74.11% ± 8.86% |
| **Proposed DiffusionTTA (Full)** | **55.73% ± 15.43%** | **54.01% ± 11.23%** | **74.27% ± 8.81%** |
| *Gain vs. EA Only* | **+1.17%** ($p=1.35e-04$, $d=0.37$) | **+1.77%** ($p=1.95e-03$, $d=1.41$) | **+2.09%** ($p=1.95e-03$, $d=0.86$) |

---

## Installation & Reproduction

```bash
git clone https://github.com/Vishal442005/DiffusionTTA.git
cd DiffusionTTA
pip install -r requirements.txt
python reproduce_all.py
```

---

## Citation

```bibtex
@article{diffusiontta2026jne,
  title={Zero-Calibration EEG Motor Imagery Decoding via Riemannian Resting-State Latent Diffusion and Backpropagation-Free Test-Time Adaptation},
  author={Chandel, Vishal},
  journal={Journal of Neural Engineering},
  year={2026},
  note={In Preparation / Submitted}
}
```
