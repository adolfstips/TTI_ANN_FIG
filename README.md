# TTI_ANN_FIG — Deep Learning Emulation of the Baltic Sea Trophic Transfer Index (R)

Official reproducible R/Torch repository for **Stips et al. (2026)**, *"A Deep Learning Framework for Functional Eutrophication Assessment: Mapping the Trophic Transfer Index"* (*Environmental Modelling & Software*; companion Python/PyTorch repository: https://github.com/adolfstips/TTI_ANN_Python).

## Key Features (Revision 2)
- **Pre-Flight Package Checker (`requirements_R.txt`):** `00_Run_All_Workflow.R` verifies all required R packages up front before training starts and offers interactive one-step installation if any package is missing.
- **Automatic Windows Sleep Guard:** Prevents Windows from entering standby while training is running (without altering permanent Windows power settings) and automatically releases the lock on exit.
- **Full Transcript Logging:** Streams live output to the R console while writing a complete timestamped transcript to `output_collection.txt`.
- **Controlled 1985–2020 Spatial Evaluation (`11_Controlled_SPAT_Comparison_SM.R`):** Evaluates `MLP_SPAT_Common8`, `MLP_SEQ7_Windowed`, and `LSTM_SPAT_Common8` on identical spatial folds and target years (**Supplementary Table S1**).
- **2D & 3D Trajectory-Level Monte Carlo Shapley (`tti_common.R`):** Evaluates true 7-pentad predictor trajectories (`Steps 1–7`) alongside exact 2-block temporal inertia splits (`Steps 1–6` vs. `Step 7`; Štrumbelj & Kononenko, 2014).

## Quick Start
```R
# Run complete pipeline in RStudio (checks packages, inhibits Windows sleep, logs to output_collection.txt):
source("00_Run_All_Workflow.R")
```
Or from terminal:
```bash
Rscript 00_Run_All_Workflow.R --install-packages
# Regenerate tables and figures only (skipping neural network training):
Rscript 00_Run_All_Workflow.R --skip-training
```
