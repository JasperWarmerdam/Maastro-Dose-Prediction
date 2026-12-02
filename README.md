# Deep Learning for Volumetric CT Imaging Dose Prediction

This repository contains the PyTorch implementations of three deep learning architectures for fast, patient-specific 3D computed tomography (CT) imaging dose prediction against DOSXYZnrc Monte Carlo (MC) ground truth on OpenKBP-derived voxelized head-and-neck phantoms ($128 \times 72 \times 32$ voxels at $2.0 \times 2.0 \times 2.0\,\text{mm}^3$):

1. **Single-Beam 3D U-Net (`RhoThetaDoseUNet`)** — Predicts 3D dose for a single 50 keV mono-energetic gantry angle $\theta$ using harmonic Fourier angle features and FiLM conditioning on a 5-channel physical input (`[rho, Z_eff, d_parallel, d_perp, d_rad]`).
2. **Single-Beam Hierarchical GNN (`HierarchicalGridGNN`)** — Multi-scale 3-level graph neural network over a 6-neighbour voxel grid with density-dependent boundary conductance at Level 0, a local voxel-wise MLP skip branch, and FiLM angle conditioning on an 8-channel input (`[rho, Z_eff, x_norm, y_norm, z_norm, d_parallel, d_perp, d_rad]`).
3. **Full-Scan Total CT Dose U-Net (`TotalCTDoseUNet`)** — Deeper residual 3D U-Net that directly predicts the cumulative 36-projection ($10^\circ$ spacing, 80 kVp poly-energetic spectrum with 2.5 mm Al filtration) CT imaging dose in a single forward pass from a 3-channel input (`[rho, r, B(rho)]`).

## Project Structure

```text
.
├── src/
│   ├── __init__.py
│   ├── U_net.py                              # RhoThetaDoseUNet architecture
│   ├── model.py                              # HierarchicalGridGNN architecture (with pure-PyTorch GraphConv fallback)
│   ├── total_ct_unet.py                      # TotalCTDoseUNet residual U-Net architecture
│   └── utils.py                              # 6-neighbour graph construction, beam geometry, radiological depth (d_rad)
├── train_unet_supercomputer.py               # Train & evaluate single-beam 3D U-Net (36 train / 8 val / 12 test)
├── train_gnn_hierarchical.py                 # Train & evaluate single-beam Hierarchical GNN (36 train / 8 val / 12 test)
├── train_total_ct_dose.py                    # Train & evaluate full-scan Total CT Dose U-Net (220 train / 8 val / 12 test)
├── create_master_project_visualizations.py   # Comparison figures, L/L0 normalized loss curves, tables, literature metrics & MC uncertainty
├── benchmark_inference.py                    # GPU inference latency benchmark (single-sample & batched)
├── requirements.txt
└── environment_cluster.yml
```

## Dataset Layout

Place the preprocessed patient datasets under `resources/`:
* **Single-beam data (50 keV):** `resources/dataset/outputs_random_angel/pt_*/pt_*.npz` for training scripts (and `resources/outputs_random_angel/pt_*/pt_*.npz` for `create_master_project_visualizations.py`), containing `phantom_density`, `dose`, `theta`, and physical bounds.
* **Full-scan 36-view CT dose data (80 kVp):** `resources/dataset/full_ct_dose/pt_*.egsphant`, `pt_*_36view.npz`, and `pt_*_36view.3ddose` (used for MC statistical uncertainty evaluation).

## Usage

### 1. Train the models
```bash
# Single-beam 3D U-Net (study setting: 120 epochs)
python train_unet_supercomputer.py --epochs 120 --batch_size 8

# Single-beam Hierarchical GNN (study setting: 60 epochs, effective batch size 8)
python train_gnn_hierarchical.py --epochs 60 --batch_size 4 --accum_steps 2

# Full-scan Total CT Dose U-Net (study setting: 60 epochs)
python train_total_ct_dose.py --epochs 60 --batch_size 4
```

Checkpoints, training histories (`.json`), convergence plots (`.png` / `.pdf`), and held-out test evaluations are saved to `outputs/`.

### 2. Generate figures, summary tables & uncertainty metrics
```bash
python create_master_project_visualizations.py
```

Outputs are written to `outputs/master_visualizations/`, including:
* Per-patient single-beam and full-scan comparison plots (`per_angle/`, `total_dose/`)
* Individual loss curves and the unified initial-loss-normalized ($L / L_0$) convergence plot (`all_models_training_loss.png`)
* Quantitative summary tables (`table2_single_beam_summary.*`, `table3_total_dose_summary.*`)
* Aligned cross-model / literature comparison metrics (`literature_comparison_metrics.txt`)
* Full-CT MC relative statistical uncertainty summary (`mc_statistical_uncertainty_summary.txt`)

### 3. Benchmark GPU inference latency
```bash
python benchmark_inference.py
```

## Test Cohort Results (12 Unseen Patients, NVIDIA TITAN V)

| Model | Task | $\gamma(3\%/3\,\text{mm})$ [%] | MRE [%] | MAE [$\times 10^{-12}$ Gy] | $\delta < 5\%$ [%] | Inference [ms] |
|---|---|---:|---:|---:|---:|---:|
| **3D U-Net** | Single beam (50 keV) | $96.1 \pm 0.8$ | $12.9 \pm 0.8$ | $0.0323 \pm 0.0036$ | $93.5 \pm 1.2$ | $9.98 \pm 0.45$ |
| **Hierarchical GNN** | Single beam (50 keV) | $79.3 \pm 9.6$ | $24.3 \pm 2.9$ | $0.0591 \pm 0.0120$ | $82.4 \pm 4.4$ | $33.81 \pm 1.04$ |
| **Total CT Dose U-Net** | Full 36-view CT (80 kVp) | — | $4.39 \pm 0.32$ | $0.0119 \pm 0.0018$ | $99.69 \pm 0.15$ | $19.33 \pm 0.77$ |
