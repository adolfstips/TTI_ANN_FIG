# A Deep Learning Framework for Functional Eutrophication Assessment: Mapping the Trophic Transfer Index (R Pipeline)

**Authors:** Adolf Stips*, Ove Pärn, Luca Polimene, Diego Macias-Moy*, Svetla Miladinova, Elisa Garcia-Gorriz, Olaf Duteil  
**Journal:** *Environmental Modelling & Software* (2026)  
**Contact:** `adolf.stips@ext.ec.europa.eu` | `diego.macias-moy@ec.europa.eu` | `adolf.stips@gmail.com`  
**Companion Python/PyTorch Repository:** https://github.com/adolfstips/TTI_ANN_Python/

---

## Overview

This repository (`TTI_ANN_FIG`) contains the primary R/Torch data-processing, neural network training, Explainable AI (2D and 3D Monte Carlo Shapley), controlled spatial evaluation, and publication visualization pipeline for **"A Deep Learning Framework for Functional Eutrophication Assessment: Mapping the Trophic Transfer Index"**.

As a synthetic proof-of-concept, this framework applies Multi-Layer Perceptron (`MLP`) and Long Short-Term Memory (`LSTM`) neural networks to emulate the continuous **Trophic Transfer Index (TTI)** and classify **Good Environmental Status (GES; TTI > 0.71)** across the Baltic Sea (29,502 marine wet cells) using 70 years (1953–2022; 14 pentads, 1955–2020) of simulated physical-biogeochemical data from the coupled **GETM-ERGOM** ecosystem model.

The repository evaluates four primary configurations (plus a controlled multi-pentad feedforward baseline) across three environmental predictor suites (`Comprehensive`, `MSFD_Baseline`, and `Remote_Sensing`):

1. **`MLP_SPAT`**: Contemporaneous (1-pentad) feedforward spatial gap-filling via non-overlapping 10-Fold Spatial Block Cross-Validation (`10 × 10` pixel blocks; 80% Train / 10% Validation / 10% Test rotation across 1955–2020, plus common 1985–2020 evaluation in `11_Controlled_SPAT_Comparison_SM.R`).
2. **`LSTM_SPAT`**: Recurrent spatial gap-filling ingesting 35-year (7-pentad) chronological sequences (`[batch, sequence_length = 7, features]`) via 10-Fold Spatial Block Cross-Validation (8 target pentads, 1985–2020; paired against `MLP_SPAT_Common8` and flattened 7-pentad `MLP_SEQ7_Windowed` in Supplementary Table S1).
3. **`MLP_TIME`**: Contemporaneous feedforward out-of-sample temporal extrapolation across 6 unseen forward assessment pentads (1995–2020) using expanding rolling-origin windows partitioned across non-overlapping `20 × 20` spatial blocks (60% Train / 20% Validation / 20% Test).
4. **`LSTM_TIME`**: Recurrent out-of-sample temporal extrapolation ingesting 35-year (7-pentad) chronological trajectories ending at each unseen target pentad across 6 rolling origins (1995–2020).

---

## Repository Structure

```text
TTI_ANN_FIG/
├── README.md                                 # Complete workflow documentation
├── LICENSE                                   # GNU General Public License v3.0 (GPL-3.0)
├── requirements_R.txt                        # R package manifest verified automatically at startup
├── GES_Baltic_5year_ALLE_Combined_4D.nc.zip  # Zipped NetCDF input dataset (14 pentads, 1955-2020)
├── tti_common.R                              # Shared VRAM GPU trainers & 2D/3D Monte Carlo Shapley engine
├── 00_Run_All_Workflow.R                     # Master pipeline runner (package check, sleep guard & logging)
├── 01_Kfold_MLP_SPAT.R                       # 10-Fold Spatial Block CV (MLP_SPAT)
├── 02_Kfold_LSTM_SPAT.R                      # 10-Fold Spatial Block CV & 3D SHAP (LSTM_SPAT)
├── 03_Rolling_MLP_TIME.R                     # Rolling-Origin Temporal Extrapolation (MLP_TIME)
├── 04_Rolling_LSTM_TIME.R                    # Rolling-Origin Temporal Extrapolation & 3D SHAP (LSTM_TIME)
├── 05_Spatial_Ensemble_MLP_SPAT.R            # 10-Fold Spatial Bootstrap Ensemble Reconstruction
├── 06_Generate_Manuscript_Tables.R           # Compiles Manuscript Tables 2, 3, and 4 (.csv & .docx)
├── 07_Plot_Fig1_Spatial_Block_Map.R          # Generates Figure 1
├── 08_Plot_Figs2_3_4_SHAP_Analysis.R         # Generates Figures 2, 3, and 4
├── 09_Plot_Figs5_6_S3_Spatial_Ensemble.R     # Generates Figures 5, 6, and Supplementary Figure S3
├── 10_Plot_FigsS1_S2_Confusion_Matrices.R    # Generates Supplementary Figures S1 and S2
├── 11_Controlled_SPAT_Comparison_SM.R        # Controlled 1985-2020 Spatial Evaluation (Supplementary Table S1)
├── output_collection.txt                     # Full timestamped console execution transcript
├── Output/                                   # Pre-computed & generated .rds model outputs
├── Tables/                                   # Generated Manuscript & Supplementary Tables (.csv & .docx)
└── Figures/                                  # Generated Publication Figures (.png, 500 DPI)
```

---

## System Requirements & Installation

- **R Environment:** R version 4.6.2 (compatible with R >= 4.4)
- **GPU Acceleration:** `torch` with NVIDIA CUDA 12.8 / cuDNN 9.6.7 (automatically falls back to `"cpu"` if CUDA is unavailable)
- **Automated Dependency Check:** `00_Run_All_Workflow.R` automatically checks `requirements_R.txt` at startup and prompts to install any missing CRAN / rOpenSci packages before training starts.

---

## Reproducing the Workflow

### Option A: Fast Regeneration of All Tables and Figures (< 1 Minute, No Retraining)
Using the pre-computed `.rds` archives in `./Output/`:
```bash
Rscript 00_Run_All_Workflow.R --skip-training
```

### Option B: Complete End-to-End Reanalysis (Full Training + 2D/3D SHAP + Controlled SM)
From RStudio:
```R
source("00_Run_All_Workflow.R")
```
Or from a terminal (with automatic installation of any missing packages):
```bash
Rscript 00_Run_All_Workflow.R --install-packages
```
*(Automatically prevents Windows system standby while running and writes a complete transcript to `output_collection.txt`.)*

---

## Script-to-Manuscript Mapping

| Script | Description | Manuscript Deliverable |
| :--- | :--- | :--- |
| `tti_common.R` | Shared NetCDF loader, VRAM GPU trainers, and paired 2D/3D Monte Carlo Shapley & 2-block inertia estimators (Štrumbelj & Kononenko, 2014) | Methods (Sections 2.3, 2.8) |
| `01_Kfold_MLP_SPAT.R` | 10-fold spatial block CV & 2D SHAP (`MLP_SPAT`) | Table 2, Table 4, Figs. 3, 4, S1 |
| `02_Kfold_LSTM_SPAT.R` | 10-fold spatial block CV, 3D trajectory SHAP & lag split (`LSTM_SPAT`) | Table 2, Table 4, Figs. 3, 4, S2 |
| `03_Rolling_MLP_TIME.R` | 30-year rolling-origin temporal extrapolation & 2D SHAP (`MLP_TIME`) | Table 3, Table 4, Fig. 2 |
| `04_Rolling_LSTM_TIME.R` | 30-year rolling-origin temporal extrapolation, 3D SHAP & inertia split (`LSTM_TIME`) | Table 3, Table 4, Fig. 2 |
| `05_Spatial_Ensemble_MLP_SPAT.R` | 10-fold full-basin Fisher-*z* ensemble reconstruction | Figs. 5, 6, S3 |
| `06_Generate_Manuscript_Tables.R` | Exports formatted performance & GFI tables (`.csv` and `.docx`) | Tables 2, 3, 4 |
| `07_Plot_Fig1_Spatial_Block_Map.R` | Maps Fold 1 (`10 × 10` blocks; 80% / 10% / 10% split) | Figure 1 |
| `08_Plot_Figs2_3_4_SHAP_Analysis.R` | Plots temporal/spatial GFI stability & 10-fold stratified beeswarms | Figures 2, 3, 4 |
| `09_Plot_Figs5_6_S3_Spatial_Ensemble.R` | Plots area-weighted TTI trajectory, spatial maps & SD maps | Figures 5, 6, S3 |
| `10_Plot_FigsS1_S2_Confusion_Matrices.R` | Plots aggregated global confusion matrices | Figures S1, S2 |
| `11_Controlled_SPAT_Comparison_SM.R` | Controlled common-period (1985–2020) & `MLP_SEQ7` recurrence comparison | Supplementary Table S1 |

---

## License

This project is licensed under the **GNU General Public License v3.0 (GPL-3.0)**.
