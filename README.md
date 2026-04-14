# IDOF-Net: Infinite-Dimensional Operator Flow Network

<div align="center">

[![Python](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/pytorch-2.0%2B-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Paper](https://img.shields.io/badge/IEEE-TMI-green.svg)](#)

**Zero-Shot Lesion Localization and Severity Scoring via Infinite-Dimensional Operator Flows and Measure Transport**

</div>

This repository contains the official PyTorch implementation of the **Infinite-Dimensional Operator Flow Network (IDOF-Net)**. 
Designed for IEEE Transactions on Medical Imaging (TMI), IDOF-Net is a novel architecture for medical image analysis that abandons the standard paradigm of learning finite-dimensional mappings between tensor spaces in favor of learning an **operator flow in an infinite-dimensional Reproducing Kernel Hilbert Space (RKHS)**.

<div align="center">
  <img src="figures/.gitkeep" alt="Architecture Diagram Placeholder" width="80%">
  <p><em>The IDOF-Net Architecture: Geometric Lifting, Spectral Operator Flow, and Measure Transport Adaptation.</em></p>
</div>

## ✨ Key Contributions

1. **Resolution Invariance:** Unlike CNNs or standard Vision Transformers, IDOF-Net learns operators on continuous function spaces (approximated via spectral Galerkin discretization). It can natively process multi-resolution volumetric datasets without resizing.
2. **Mathematically Rigorous:** The segmentation process is modeled as an Ordinary Differential Equation (ODE) governed by a Graph-Based Kernel Attention Mechanism.
3. **True Zero-Shot Capability:** Incorporates **Measure Transport Theory** (Wasserstein flows) to shift operator parameter distributions from base datasets (e.g., BraTS) to completely novel pathologies (e.g., Meniscal tears in knee MRI) using only a few-shot support set.
4. **Clinical Severity Scoring:** Computes severity scores directly from the eigenvalue spectrum of the learned operator, capturing lesion heterogeneity and density better than simple volume counting.

## 🛠️ Architecture Modules

- **Geometric Lifting Layer (`idofnet.layers.geometric_lifting`)**: Lifts discrete image voxels into a continuous L² function space using Gaussian RBFs.
- **Operator Flow Block (`idofnet.layers.operator_flow`)**: Integrates the evolution equation \(\partial v / \partial t = \mathcal{K}_\theta(v)\) using `torchdiffeq`, where the kernel is defined by anatomy-aware Geodesic Attention.
- **Spectral Galerkin Discretization (`idofnet.layers.galerkin_spectral`)**: Projects functions onto Laplace-Beltrami eigenfunctions for efficient \(\mathcal{O}(K \log K)\) spectral convolution.
- **Measure Transport Conditioner (`idofnet.models.measure_transport`)**: Adapts the pretrained operator prior \(\mathcal{N}(\mu_0, \Sigma_0)\) to unseen pathologies via optimal transport.

---

## 🚀 Getting Started

### Prerequisites

```bash
# Python 3.9+ is required
pip install torch>=2.0.0 torchvision torchdiffeq
pip install nibabel pydicom monai scipy scikit-learn POT
```

Or install the package directly:
```bash
git clone https://github.com/idofnet/IDOF-Net.git
cd IDOF-Net
pip install -e ".[dev,notebook]"
```

### Supported Datasets

The repository supports 4 publicly available datasets covering different modalities and organs:
1. **BraTS 2021** (Multi-modal Brain MRI) - *Base Training Set*
2. **FastMRI+** (Knee MRI) - *Zero-Shot Novel Organ*
3. **AAPM-Mayo LDCT** (Abdominal CT) - *Cross-Modality Transfer*
4. **LIDC-IDRI** (Lung CT) - *Fine-Grained Transfer & Severity*

Update the data paths in the configuration YAML files under `configs/`.

---

## 🏃‍♂️ Running the Pipeline

### 1. Base Training (Operator Prior Learning)

Train the model on the base dataset (BraTS) using episodic meta-learning to establish the operator prior \(\mu_0\):

```bash
# Single GPU
python scripts/train_base.py --config configs/brats_base.yaml --output_dir checkpoints/

# Distributed Data Parallel (DDP) Multi-GPU
torchrun --nproc_per_node=4 scripts/train_base.py --config configs/brats_base.yaml
```

### 2. Zero-Shot Evaluation (Measure Transport)

Evaluate the model on unseen pathologies. The Measure Transport Conditioner adapts the operator parameters using a small support set (K-shot, default K=1).

```bash
# Evaluate on FastMRI+
python scripts/evaluate_zeroshot.py --config configs/fastmri_zeroshot.yaml --checkpoint checkpoints/brats_base_best.pth

# Evaluate across ALL datasets to generate LaTeX tables
python scripts/evaluate_zeroshot.py --all --save_predictions
```

### 3. Resolution Invariance Testing

Verify the architecture's ability to maintain performance across varying voxel resolutions without retraining (Section 6.1):

```bash
python scripts/resolution_invariance_test.py --config configs/brats_base.yaml --resolutions "1.0,2.0,3.0"
```

### 4. Severity Scoring via Operator Spectrum

Extract eigenvalues from the integral kernel to compute clinically meaningful severity scores:

```bash
python scripts/compute_severity.py --config configs/lidc_zeroshot.yaml --output_dir results/severity
```

### 5. Jupyter Notebook Demo

Explore the model interactively in the provided standalone Jupyter Notebook:
```bash
jupyter notebook notebooks/demo_zero_shot_inference.ipynb
```

---

## 📈 Experimental Baselines

IDOF-Net benchmarks against:
- **Prototypical Networks** (Standard point-estimate meta-learning)
- **ANIL** (Almost No Inner Loop)
- **Feature Disentanglement Network** (State-of-the-art TMI 2024 Reference baseline)

---

## 🧪 Testing

Run the comprehensive unit test suite covering geometric lifting, ODE integration, spectral layers, and optimal transport operations:

```bash
python -m pytest tests/ -v
```

## 📄 License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
