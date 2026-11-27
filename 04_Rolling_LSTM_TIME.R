# ==============================================================================
# Script: 04_Rolling_LSTM_TIME.R
# Title: Rolling-Origin Temporal Extrapolation for Recurrent Network (LSTM_TIME)
# Description: Evaluates 30-year rolling-origin out-of-sample temporal
#              extrapolation across 6 unseen target pentads (1995-2020) with 3D
#              trajectory-level Monte Carlo Shapley attributions (Strumbelj & Kononenko, 2014).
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
library(cvms)

t_start    <- Sys.time()
device     <- init_tti_torch(num_threads = 4L, seed = 123L)
model_name <- "LSTM_TIME"
out_dir    <- "./Output"
if (!dir.exists(out_dir)) dir.create(out_dir, recursive = TRUE)

ntime           <- 14L
sequence_length <- 7L
block_size      <- 20L
target_var      <- "TTI"
tt_threshold    <- 0.71
batch_size      <- 2048L
pred_batch_size <- 65536L
num_epochs      <- 250L
patience        <- 20L
learning_rate   <- 0.002
nsim_shap       <- 50L

baltic         <- load_baltic_3d(block_size = block_size, ntime = ntime)
master_3d      <- baltic$master_3d
spatial_blocks <- baltic$spatial_blocks

set.seed(123L)
unique_blocks <- unique(spatial_blocks)
n_blocks      <- length(unique_blocks)
train_size    <- floor(n_blocks * 0.60)
val_size      <- floor(n_blocks * 0.20)
perm_blocks   <- sample(unique_blocks)

train_blocks <- perm_blocks[1:train_size]
val_blocks   <- perm_blocks[(train_size + 1L):(train_size + val_size)]
test_blocks  <- perm_blocks[(train_size + val_size + 1L):n_blocks]

train_idx <- which(spatial_blocks %in% train_blocks)
val_idx   <- which(spatial_blocks %in% val_blocks)
test_idx  <- which(spatial_blocks %in% test_blocks)

metrics_list    <- list()
shap_list       <- list()
inertia_list    <- list()
raw_shap_export <- setNames(
  lapply(names(VAR_COM), function(x) list(shap_vals = list(), feature_data = list())),
  names(VAR_COM)
)
global_targets <- integer(0)
global_preds   <- integer(0)

for (sim_name in names(VAR_COM)) {
  vari  <- VAR_COM[[sim_name]]
  nvari <- length(vari)

  cat("
==================================================
")
  cat("Executing Rolling Temporal Extrapolation (", model_name, ") for: ", sim_name, "
", sep = "")
  cat("==================================================
")

  for (t_train_end in 7:12) {
    t_val         <- t_train_end + 1L
    t_test        <- t_train_end + 2L
    forecast_year <- 1950L + (t_test * 5L)

    cat(sprintf("
   --- Rolling Origin: Train %d-%d | Val %d | Target %d (%d) ---
",
                sequence_length, t_train_end, t_val, t_test, forecast_year))
    gc()
    if (cuda_is_available()) cuda_empty_cache()

    fold_3d <- master_3d
    for (p in vari) {
      sub_tr  <- fold_3d[train_idx, 1:t_train_end, p]
      mean_tr <- mean(sub_tr, na.rm = TRUE)
      sd_tr   <- sd(sub_tr,   na.rm = TRUE)
      fold_3d[, , p] <- (fold_3d[, , p] - mean_tr) / sd_tr
    }

    tr_seq <- create_sequences_3d(fold_3d, train_idx, sequence_length:t_train_end, vari, target_var, sequence_length)
    va_seq <- create_sequences_3d(fold_3d, val_idx,   t_val,                       vari, target_var, sequence_length)
    te_seq <- create_sequences_3d(fold_3d, test_idx,  t_test,                      vari, target_var, sequence_length)
    rm(fold_3d)

    set.seed(123L + t_train_end)
    torch_manual_seed(123L + t_train_end)
    model <- lstm_net(nvari, seq_len = sequence_length)
    model <- train_lstm_3D(
      model          = model,
      X_train        = tr_seq$X,
      Y_train        = tr_seq$Y,
      X_val          = va_seq$X,
      Y_val          = va_seq$Y,
      device         = device,
      batch_size     = batch_size,
      val_batch_size = pred_batch_size,
      num_epochs     = num_epochs,
      patience       = patience,
      lr             = learning_rate
    )

    prob_preds <- predict_3D_batches(model, te_seq$X, device, pred_batch_size)
    ev         <- calc_eval_metrics(te_seq$Y, prob_preds, tt_threshold)

    if (sim_name == "Comprehensive") {
      global_targets <- c(global_targets, ev$true_ges)
      global_preds   <- c(global_preds,   ev$pred_ges)
    }

    metrics_list[[length(metrics_list) + 1L]] <- tibble(
      Scenario     = sim_name,
      Origin_Year  = forecast_year,
      RMSE         = ev$RMSE,
      R2           = ev$R2,
      ACC          = ev$ACC,
      Precision    = ev$Precision,
      Recall       = ev$Recall,
      F1           = ev$F1,
      Train_Blocks = train_size,
      Test_Blocks  = length(test_blocks)
    )

    saved_seed <- .GlobalEnv$.Random.seed
    set.seed(123L + t_train_end)
    bg_idx    <- sample.int(dim(tr_seq$X)[1], size = min(500L,  dim(tr_seq$X)[1]), replace = FALSE)
    te_idx    <- sample.int(dim(te_seq$X)[1], size = min(2000L, dim(te_seq$X)[1]), replace = FALSE)
    X_bg_3d   <- tr_seq$X[bg_idx, , , drop = FALSE]
    X_test_3d <- te_seq$X[te_idx, , , drop = FALSE]

    shap_res <- compute_3d_shap_lstm(
      model         = model,
      X_bg_3d       = X_bg_3d,
      X_test_3d     = X_test_3d,
      feature_names = vari,
      device        = device,
      nsim          = nsim_shap,
      batch_size    = pred_batch_size,
      seed          = 123L + t_train_end
    )

    slot_i <- length(raw_shap_export[[sim_name]]$shap_vals) + 1L
    raw_shap_export[[sim_name]]$shap_vals[[slot_i]]    <- shap_res$shap_vals
    raw_shap_export[[sim_name]]$feature_data[[slot_i]] <- shap_res$feature_data

    for (feat in vari) {
      shap_list[[length(shap_list) + 1L]] <- tibble(
        Scenario      = sim_name,
        Origin_Year   = forecast_year,
        Feature       = feat,
        SHAP_Mean_Abs = unname(shap_res$global_imp[feat])
      )
    }

    if (sim_name == "Comprehensive") {
      iner_res <- compute_temporal_block_shap(
        model         = model,
        X_bg_3d       = X_bg_3d,
        X_test_3d     = X_test_3d,
        feature_names = vari,
        device        = device,
        nsim          = nsim_shap,
        batch_size    = pred_batch_size,
        seed          = 123L + t_train_end
      )
      inertia_list[[length(inertia_list) + 1L]] <- tibble(
        Origin_Year           = forecast_year,
        History_SHAP          = iner_res$History_SHAP,
        Current_SHAP          = iner_res$Current_SHAP,
        History_Share_Pct     = iner_res$History_Share_Pct,
        History_Dyn_Share_Pct = iner_res$History_Dyn_Share_Pct
      )
    }

    if (!is.null(saved_seed)) assign(".Random.seed", saved_seed, envir = .GlobalEnv)
  }
}

raw_shap_export    <- combine_stacked_shap(raw_shap_export)
metrics_collection <- dplyr::bind_rows(metrics_list)
shap_collection    <- dplyr::bind_rows(shap_list)
inertia_collection <- dplyr::bind_rows(inertia_list)

final_metrics <- metrics_collection %>%
  dplyr::group_by(Scenario) %>%
  dplyr::summarise(
    RMSE_Mean = mean(RMSE, na.rm = TRUE),
    RMSE_CI   = 1.96 * sd(RMSE, na.rm = TRUE) / sqrt(dplyr::n()),
    R2_Mean   = mean(R2, na.rm = TRUE),
    R2_CI     = 1.96 * sd(R2, na.rm = TRUE) / sqrt(dplyr::n()),
    ACC_Mean  = mean(ACC, na.rm = TRUE),
    ACC_CI    = 1.96 * sd(ACC, na.rm = TRUE) / sqrt(dplyr::n()),
    Prec_Mean = mean(Precision, na.rm = TRUE),
    Prec_CI   = 1.96 * sd(Precision, na.rm = TRUE) / sqrt(dplyr::n()),
    Rec_Mean  = mean(Recall, na.rm = TRUE),
    Rec_CI    = 1.96 * sd(Recall, na.rm = TRUE) / sqrt(dplyr::n()),
    F1_Mean   = mean(F1, na.rm = TRUE),
    F1_CI     = 1.96 * sd(F1, na.rm = TRUE) / sqrt(dplyr::n()),
    N_Splits  = dplyr::n(),
    .groups   = "drop"
  )

final_shap <- shap_collection %>%
  dplyr::group_by(Scenario, Feature) %>%
  dplyr::summarise(
    SHAP_Mean = mean(SHAP_Mean_Abs, na.rm = TRUE),
    SHAP_CI   = 1.96 * sd(SHAP_Mean_Abs, na.rm = TRUE) / sqrt(dplyr::n()),
    .groups   = "drop"
  ) %>%
  dplyr::arrange(Scenario, dplyr::desc(SHAP_Mean))

inertia_summary <- inertia_collection %>%
  dplyr::summarise(
    History_SHAP_Mean     = mean(History_SHAP),
    Current_SHAP_Mean     = mean(Current_SHAP),
    History_Pct_Mean      = mean(History_Share_Pct),
    History_Pct_CI        = 1.96 * sd(History_Share_Pct) / sqrt(dplyr::n()),
    History_Dyn_Pct_Mean  = mean(History_Dyn_Share_Pct),
    History_Dyn_Pct_CI    = 1.96 * sd(History_Dyn_Share_Pct) / sqrt(dplyr::n())
  )

print(tibble::as_tibble(final_metrics),   width = Inf)
print(tibble::as_tibble(final_shap),      width = Inf)
cat("
--- TEMPORAL INERTIA DIAGNOSTIC (LSTM_TIME Comprehensive: Steps 1-6 vs Step 7) ---
")
print(tibble::as_tibble(inertia_summary), width = Inf)

summary_export_data <- list(
  metrics          = final_metrics,
  raw_metrics      = metrics_collection,
  final_shap       = final_shap,
  raw_shap         = shap_collection,
  temporal_inertia = list(summary = inertia_summary, by_origin = inertia_collection)
)

cf_eval <- cvms::confusion_matrix(
  targets     = as.integer(global_targets),
  predictions = as.integer(global_preds)
)

saveRDS(summary_export_data, file.path(out_dir, paste0("Summary_", model_name, ".rds")))
saveRDS(raw_shap_export,     file.path(out_dir, paste0("SHAP_RAW_", model_name, ".rds")))
saveRDS(cf_eval,             file.path(out_dir, paste0("CF_Matrix_", model_name, ".rds")))

cat(sprintf("
COMPLETED %s in %.2f minutes!
",
            model_name, as.numeric(difftime(Sys.time(), t_start, units = "mins"))))
