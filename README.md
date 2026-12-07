# GeoTFM: Geometric Trajectory Flow Matching

Official code release for **GeoTFM**, an $\mathrm{SE}(3)$-equivariant Flow Matching extension of **Geometric Trajectory Diffusion Models (GeoTDM, NeurIPS 2024)**, along with fast deterministic ODE diffusion baselines (**DDIM** and **DPM-Solver++ 2M**) evaluated across 3D $N$-body physics systems.

---

## Overview

**GeoTFM** extends **Geometric Trajectory Diffusion Models (GeoTDM, NeurIPS 2024)** by replacing its 1,000-step diffusion sampling process with straight-line Flow Matching on the exact same **EGTN** backbone, while strictly preserving 3D rotational and translational symmetries.

The repository includes:
* **GeoTFM:** Straight-line Flow Matching with Euler, Midpoint, and RK4 ODE solvers, rotational Kabsch alignment for unconditional generation, and decoupled `EquiPrior` training with chronological frame placement for conditional forecasting.
* **Fast Diffusion Baselines:** **DDIM** and **DPM-Solver++ (2M)** samplers built on top of trained GeoTDM.


---

## Installation

Tested environment: **PyTorch `2.12.1+cu130`**, **`torch-geometric 2.8.1`**, **`torch-scatter 2.1.2+pt212cu130`**, **`torch-sparse 0.6.18+pt212cu130`**, **`numpy 1.26.4`**.

```bash
conda create -n geotfm python=3.10 -y
conda activate geotfm
pip3 install -r requirements.txt
```

---

## Quickstart

### 1. Generate 3D $N$-Body Datasets
Generates Charged Particles ($N=5$), Spring Dynamics ($N=5$), and 10-Body Gravity ($N=10$) datasets into `datasets/datagen/N-body/`:
```bash
cd datasets/datagen
bash gen_data.sh
cd ../..
```

### 2. Train GeoTDM & GeoTFM
All commands are run from the repository root:

```bash
# Charged Particles (N=5)
python experiments/nbody_train.py    --train_yaml_file configs/nbody_train_cond.yaml
python experiments/nbody_train.py    --train_yaml_file configs/nbody_train_uncond.yaml
python experiments/nbody_train_fm.py --train_yaml_file configs/nbody_fm_cond.yaml
python experiments/nbody_train_fm.py --train_yaml_file configs/nbody_fm_uncond.yaml
python experiments/nbody_train_fm.py --train_yaml_file configs/nbody_fm_uncond_nokabsch.yaml

# Spring Dynamics (N=5)
python experiments/nbody_train.py    --train_yaml_file configs/spring_train_uncond.yaml
python experiments/nbody_train_fm.py --train_yaml_file configs/spring_fm_cond.yaml
python experiments/nbody_train_fm.py --train_yaml_file configs/spring_fm_uncond.yaml

# 10-Body Gravity (N=10)
python experiments/nbody_train.py    --train_yaml_file configs/gravity_train_uncond.yaml
python experiments/nbody_train_fm.py --train_yaml_file configs/gravity_fm_cond.yaml
python experiments/nbody_train_fm.py --train_yaml_file configs/gravity_fm_uncond.yaml
```

### 3. Unified Matched-NFE Benchmarking
Evaluate **GeoTDM** (`ddpm`, `ddim`, `dpmpp2m`) and **GeoTFM** (`euler`, `midpoint`, `rk4`) on the exact same test set, seeds, and GPU-synchronized timer:

```bash
# Charged Particles (both conditional & unconditional)
python experiments/benchmark_nbody.py --dataset charged --modes cond uncond --device 0

# Unconditional 10-Body Gravity (3-seed mean ± std for Classification & Prediction)
python experiments/benchmark_nbody.py --dataset gravity --modes uncond --score_runs 3 --device 0

# Unconditional Spring Dynamics (add --skip_ddpm1000 to skip the ~21 min 1000-step DDPM run)
python experiments/benchmark_nbody.py --dataset springs --modes uncond --score_runs 3 --device 0

# Rebuild summary.csv / summary.md from existing metrics.json files without re-running
python experiments/benchmark_nbody.py --dataset charged --summarize_only
```

### 4. Standalone Sampling, Evaluation & Visualization
```bash
# Sample GeoTFM directly from a sampling config
python experiments/nbody_sampling_fm.py --eval_yaml_file configs/nbody_fm_sampling.yaml --device 0

# Render 3D trajectory grids & GIFs from any saved samples.pkl
python visualize_nbody.py --samples_pkl benchmark_results/charged/uncond/geotfm_midpoint_40/samples.pkl \
    --out_dir viz_out --mode uncond --sim charged --save_anim
```

---

## Acknowledgments

This repository builds upon the official **GeoTDM** codebase (Han et al., *Geometric Trajectory Diffusion Models*, NeurIPS 2024) and draws on **Flow Matching** (Lipman et al., ICLR 2023), **Equivariant Flow Matching** (Klein et al., NeurIPS 2023), **DDIM** (Song et al., ICLR 2021), **DPM-Solver++** (Lu et al., 2022), and **EqMotion** (Xu et al., CVPR 2023).
