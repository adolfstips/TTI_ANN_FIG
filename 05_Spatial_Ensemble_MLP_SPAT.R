# ==============================================================================
# Script: 05_Spatial_Ensemble_MLP_SPAT.R
# Title: 10-Fold Spatial Bootstrap Ensemble Reconstruction (Figures 5, 6, & S3)
# Description: Trains the 10-fold spatial MLP_SPAT (Comprehensive) ensemble using
#              fast VRAM GPU batching and reconstructs full-basin TTI trajectories
#              (1955-2020) and spatial maps (1970, 1995, 2020) with pixel-wise SD.
# Reference: Stips et al. (2026) - Environmental Modelling & Software
# License: GPL-3.0
# ==============================================================================

if (file.exists("./tti_common.R")) {
  source("./tti_common.R")
} else if (file.exists("~/TTI_ANN_FIG/tti_common.R")) {
  setwd("~/TTI_ANN_FIG")
  source("./tti_common.R")
} else {
  stop("Cannot find tti_common.R. Please set working directory to TTI_ANN_FIG.")
}

t_start    <- Sys.time()
device     <- init_tti_torch(num_threads = 4L, seed = 123L)
model_name <- "MLP_SPAT"
out_dir    <- "./Output"
if (!dir.exists(out_dir)) dir.create(out_dir, recursive = TRUE)

ntime           <- 14L
years           <- seq(1955L, 2020L, by = 5L)
n_splits        <- 10L
block_size      <- 10L
target_var      <- "TTI"
vari            <- VAR_COM[["Comprehensive"]]
nvari           <- length(vari)
batch_size      <- 2048L
pred_batch_size <- 65536L
num_epochs      <- 150L
patience        <- 20L
learning_rate   <- 0.002

# --- 1. LOAD NETCDF & SPATIAL COORDINATES ---
baltic      <- load_baltic_3d(block_size = block_size, ntime = ntime)
master_3d   <- baltic$master_3d
ii_good     <- baltic$ii_good
ngoodp      <- baltic$ngoodp
depth_layer <- baltic$depth_layer
fold_ids    <- assign_kfold_blocks(baltic$spatial_blocks, n_splits = n_splits, seed = 123L)

coords     <- terra::xyFromCell(depth_layer, ii_good)
lon_lat_df <- data.frame(Longitude = coords[, 1], Latitude = coords[, 2])

# Full-basin target vector in (cell 1..ngoodp) x (time 1..ntime) order
true_tti_all <- as.numeric(master_3d[, 1:ntime, target_var])

# Matrix storing full-basin predictions across all 10 folds: (ngoodp * ntime) x 10
all_predictions_matrix <- matrix(NA_real_, nrow = ngoodp * ntime, ncol = n_splits)

cat("
==================================================
")
cat(sprintf("Generating %d-Fold Spatial Ensemble (%s - Comprehensive)
", n_splits, model_name))
cat("==================================================
")

# --- 2. 10-FOLD ENSEMBLE TRAINING & FULL-BASIN RECONSTRUCTION LOOP ---
for (k in 1:n_splits) {
  cat(sprintf("   Training Ensemble Member %d / %d...
", k, n_splits))
  gc()
  if (cuda_is_available()) cuda_empty_cache()

  val_k     <- if (k == n_splits) 1L else k + 1L
  train_idx <- which(fold_ids != k & fold_ids != val_k)
  val_idx   <- which(fold_ids == val_k)

  # Zero-leakage z-score standardisation fit strictly on training fold
  fold_3d <- master_3d
  for (p in vari) {
    mean_tr <- mean(fold_3d[train_idx, , p], na.rm = TRUE)
    sd_tr   <- sd(fold_3d[train_idx, , p],   na.rm = TRUE)
    fold_3d[, , p] <- (fold_3d[, , p] - mean_tr) / sd_tr
  }

  tr_2d  <- flatten_2d(fold_3d, train_idx, 1:ntime, vari, target_var)
  va_2d  <- flatten_2d(fold_3d, val_idx,   1:ntime, vari, target_var)
  all_2d <- flatten_2d(fold_3d, 1:ngoodp,  1:ntime, vari, target_var)
  rm(fold_3d)

  set.seed(123L + k)
  torch_manual_seed(123L + k)
  model <- mlp_net(nvari)
  model <- train_mlp_2D(
    model          = model,
    X_train        = tr_2d$X,
    Y_train        = tr_2d$Y,
    X_val          = va_2d$X,
    Y_val          = va_2d$Y,
    device         = device,
    batch_size     = batch_size,
    val_batch_size = pred_batch_size,
    num_epochs     = num_epochs,
    patience       = patience,
    lr             = learning_rate,
    fold_label     = paste("Member", k)
  )

  all_predictions_matrix[, k] <- predict_2D_batches(model, all_2d$X, device, pred_batch_size)
  rm(model, tr_2d, va_2d, all_2d)
}

# --- 3. PIXEL-WISE & BASIN-WIDE FISHER-Z ENSEMBLE STATISTICS ---
cat("
Calculating Fisher-Z ensemble statistics for Figures 5, 6, and S3...
")

z_matrix       <- atanh(pmin(pmax(all_predictions_matrix, -0.999), 0.999))
pixel_z_mean   <- rowMeans(z_matrix)
pixel_z_sd     <- sqrt(rowSums((z_matrix - pixel_z_mean)^2) / (n_splits - 1L))
pixel_tti_mean <- tanh(pixel_z_mean)
pixel_tti_sd   <- tanh(pixel_z_sd)

final_map_df <- data.frame(
  Longitude         = rep(lon_lat_df$Longitude, ntime),
  Latitude          = rep(lon_lat_df$Latitude,  ntime),
  Year              = rep(years, each = ngoodp),
  True_TTI          = true_tti_all,
  Ensemble_Mean_TTI = pixel_tti_mean,
  Ensemble_SD_TTI   = pixel_tti_sd
)

target_years <- c(1970L, 1995L, 2020L)
fig6_data    <- final_map_df %>% dplyr::filter(Year %in% target_years)
map_file     <- file.path(out_dir, paste0("Ensemble_Map_Data_", model_name, ".rds"))
saveRDS(fig6_data, file = map_file)

cos_weights <- cos(rep(lon_lat_df$Latitude, ntime) * pi / 180.0)
true_z      <- atanh(pmin(pmax(true_tti_all, -0.999), 0.999))

fold_basin_means <- matrix(NA_real_, nrow = ntime, ncol = n_splits)
true_basin_mean  <- numeric(ntime)
true_basin_sd    <- numeric(ntime)

for (t_idx in 1:ntime) {
  rows_t <- ((t_idx - 1L) * ngoodp + 1L):(t_idx * ngoodp)
  w_t    <- cos_weights[rows_t] / sum(cos_weights[rows_t])

  true_basin_mean[t_idx] <- tanh(sum(w_t * true_z[rows_t]))
  true_basin_sd[t_idx]   <- sd(true_tti_all[rows_t], na.rm = TRUE)

  for (k in 1:n_splits) {
    fold_basin_means[t_idx, k] <- tanh(sum(w_t * z_matrix[rows_t, k]))
  }
}

fig5_timeseries_df <- data.frame(
  Year          = years,
  True_TTI_Mean = true_basin_mean,
  True_TTI_SD   = true_basin_sd,
  Pred_TTI_Mean = rowMeans(fold_basin_means),
  Pred_TTI_CI   = 1.96 * apply(fold_basin_means, 1, sd) / sqrt(n_splits)
)

ts_file <- file.path(out_dir, paste0("Ensemble_TimeSeries_", model_name, ".rds"))
saveRDS(fig5_timeseries_df, file = ts_file)

cat(sprintf("
COMPLETED 05_Spatial_Ensemble_MLP_SPAT.R in %.2f minutes!
  - %s
  - %s
",
            as.numeric(difftime(Sys.time(), t_start, units = "mins")), map_file, ts_file))
