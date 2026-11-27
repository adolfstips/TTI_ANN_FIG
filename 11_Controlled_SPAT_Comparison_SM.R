# ==============================================================================
# Script: 11_Controlled_SPAT_Comparison_SM.R
# Title: Controlled 10-Fold Spatial Comparison on Common Test Set (1985-2020)
# Description: Evaluates MLP_SPAT_Common8, MLP_SEQ7_Windowed, and LSTM_SPAT_Common8
#              on identical held-out 10x10 spatial blocks and identical 8 target
#              pentads (1985-2020) using C++ torch_split GPU batching.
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

t_script_start <- Sys.time()
device         <- init_tti_torch(num_threads = 4L, seed = 123L)
cat("Execution device:", as.character(device$type), "
")

out_dir <- "./Output"
tab_dir <- "./Tables"
if (!dir.exists(out_dir)) dir.create(out_dir, recursive = TRUE)
if (!dir.exists(tab_dir)) dir.create(tab_dir, recursive = TRUE)

ntime           <- 14L
sequence_length <- 7L
n_splits        <- 10L
block_size      <- 10L
target_var      <- "TTI"
tt_threshold    <- 0.71
batch_size      <- 2048L
pred_batch_size <- 65536L
num_epochs      <- 150L
patience        <- 20L
learning_rate   <- 0.002

baltic    <- load_baltic_3d(block_size = block_size, ntime = ntime)
master_3d <- baltic$master_3d
fold_ids  <- assign_kfold_blocks(baltic$spatial_blocks, n_splits = n_splits, seed = 123L)

fold_records_common8 <- list()
fold_records_check14 <- list()
common_times         <- sequence_length:ntime
all_times            <- 1:ntime

for (sim_name in names(VAR_COM)) {
  t_scen_start <- Sys.time()
  vari  <- VAR_COM[[sim_name]]
  nvari <- length(vari)

  cat("
==================================================================
")
  cat("Controlled Spatial Comparison (1985-2020 Common Test Set): ", sim_name, "
", sep = "")
  cat("==================================================================
")

  for (k in 1:n_splits) {
    cat(sprintf("   Running Fold %d / %d ...
", k, n_splits))
    gc()
    if (cuda_is_available()) cuda_empty_cache()

    val_k     <- if (k == n_splits) 1L else k + 1L
    train_idx <- which(fold_ids != k & fold_ids != val_k)
    val_idx   <- which(fold_ids == val_k)
    test_idx  <- which(fold_ids == k)

    fold_3d <- master_3d
    for (p in vari) {
      mean_tr <- mean(fold_3d[train_idx, , p], na.rm = TRUE)
      sd_tr   <- sd(fold_3d[train_idx, , p],   na.rm = TRUE)
      fold_3d[, , p] <- (fold_3d[, , p] - mean_tr) / sd_tr
    }

    # A. MLP_SPAT (1-pentad input; scored on both 1:14 and Common 7:14)
    mlp_tr    <- flatten_2d(fold_3d, train_idx, all_times,    vari, target_var)
    mlp_va    <- flatten_2d(fold_3d, val_idx,   all_times,    vari, target_var)
    mlp_te_14 <- flatten_2d(fold_3d, test_idx,  all_times,    vari, target_var)
    mlp_te_8  <- flatten_2d(fold_3d, test_idx,  common_times, vari, target_var)

    set.seed(123L + k)
    torch_manual_seed(123L + k)
    m_mlp <- mlp_net(nvari)
    m_mlp <- train_mlp_2D(
      m_mlp, mlp_tr$X, mlp_tr$Y, mlp_va$X, mlp_va$Y,
      device = device, batch_size = batch_size, val_batch_size = pred_batch_size,
      num_epochs = num_epochs, patience = patience, lr = learning_rate
    )

    ev_mlp_14 <- calc_eval_metrics(mlp_te_14$Y, predict_2D_batches(m_mlp, mlp_te_14$X, device, pred_batch_size), tt_threshold)
    ev_mlp_8  <- calc_eval_metrics(mlp_te_8$Y,  predict_2D_batches(m_mlp, mlp_te_8$X,  device, pred_batch_size), tt_threshold)
    rm(m_mlp, mlp_tr, mlp_va, mlp_te_14, mlp_te_8)

    fold_records_check14[[length(fold_records_check14) + 1L]] <- tibble(
      Architecture = "MLP_SPAT_14Pentads_Check", Scenario = sim_name, Fold = k,
      ACC = ev_mlp_14$ACC, F1 = ev_mlp_14$F1, RMSE = ev_mlp_14$RMSE, R2 = ev_mlp_14$R2
    )
    fold_records_common8[[length(fold_records_common8) + 1L]] <- tibble(
      Architecture = "MLP_SPAT_Common8", Scenario = sim_name, Fold = k,
      ACC = ev_mlp_8$ACC, F1 = ev_mlp_8$F1, RMSE = ev_mlp_8$RMSE, R2 = ev_mlp_8$R2
    )

    seq_tr <- create_sequences_3d(fold_3d, train_idx, common_times, vari, target_var, sequence_length)
    seq_va <- create_sequences_3d(fold_3d, val_idx,   common_times, vari, target_var, sequence_length)
    seq_te <- create_sequences_3d(fold_3d, test_idx,  common_times, vari, target_var, sequence_length)
    rm(fold_3d)

    # B. MLP_SEQ7_Windowed (flattened 7-pentad input; no recurrence)
    n_seq_feat <- sequence_length * nvari
    X_seq7_tr  <- matrix(seq_tr$X, nrow = dim(seq_tr$X)[1], ncol = n_seq_feat)
    X_seq7_va  <- matrix(seq_va$X, nrow = dim(seq_va$X)[1], ncol = n_seq_feat)
    X_seq7_te  <- matrix(seq_te$X, nrow = dim(seq_te$X)[1], ncol = n_seq_feat)

    set.seed(123L + k)
    torch_manual_seed(123L + k)
    m_seq7 <- mlp_net(n_seq_feat)
    m_seq7 <- train_mlp_2D(
      m_seq7, X_seq7_tr, seq_tr$Y, X_seq7_va, seq_va$Y,
      device = device, batch_size = batch_size, val_batch_size = pred_batch_size,
      num_epochs = num_epochs, patience = patience, lr = learning_rate
    )

    ev_seq7 <- calc_eval_metrics(seq_te$Y, predict_2D_batches(m_seq7, X_seq7_te, device, pred_batch_size), tt_threshold)
    rm(m_seq7, X_seq7_tr, X_seq7_va, X_seq7_te)

    fold_records_common8[[length(fold_records_common8) + 1L]] <- tibble(
      Architecture = "MLP_SEQ7_Windowed", Scenario = sim_name, Fold = k,
      ACC = ev_seq7$ACC, F1 = ev_seq7$F1, RMSE = ev_seq7$RMSE, R2 = ev_seq7$R2
    )

    # C. LSTM_SPAT_Common8 (sequential 7-pentad recurrent input)
    set.seed(123L + k)
    torch_manual_seed(123L + k)
    m_lstm <- lstm_net(nvari, seq_len = sequence_length)
    m_lstm <- train_lstm_3D(
      m_lstm, seq_tr$X, seq_tr$Y, seq_va$X, seq_va$Y,
      device = device, batch_size = batch_size, val_batch_size = pred_batch_size,
      num_epochs = num_epochs, patience = patience, lr = learning_rate
    )

    ev_lstm <- calc_eval_metrics(seq_te$Y, predict_3D_batches(m_lstm, seq_te$X, device, pred_batch_size), tt_threshold)
    rm(m_lstm, seq_tr, seq_va, seq_te)

    fold_records_common8[[length(fold_records_common8) + 1L]] <- tibble(
      Architecture = "LSTM_SPAT_Common8", Scenario = sim_name, Fold = k,
      ACC = ev_lstm$ACC, F1 = ev_lstm$F1, RMSE = ev_lstm$RMSE, R2 = ev_lstm$R2
    )
  }

  cat(sprintf("Completed scenario %s in %.2f minutes.
",
              sim_name, as.numeric(difftime(Sys.time(), t_scen_start, units = "mins"))))
}

raw_common8_df <- dplyr::bind_rows(fold_records_common8)
raw_check14_df <- dplyr::bind_rows(fold_records_check14)

scenario_order <- c("Comprehensive", "MSFD_Baseline", "Remote_Sensing")
arch_order     <- c("MLP_SPAT_Common8", "MLP_SEQ7_Windowed", "LSTM_SPAT_Common8")

check_14_vs_8 <- dplyr::bind_rows(
  raw_check14_df,
  raw_common8_df %>% dplyr::filter(Architecture == "MLP_SPAT_Common8")
) %>%
  dplyr::mutate(Scenario = factor(Scenario, levels = scenario_order)) %>%
  dplyr::group_by(Architecture, Scenario) %>%
  dplyr::summarise(
    ACC  = sprintf("%.3f (±%.3f)", mean(ACC),  1.96 * sd(ACC)  / sqrt(dplyr::n())),
    RMSE = sprintf("%.3f (±%.3f)", mean(RMSE), 1.96 * sd(RMSE) / sqrt(dplyr::n())),
    R2   = sprintf("%.3f (±%.3f)", mean(R2),   1.96 * sd(R2)   / sqrt(dplyr::n())),
    .groups = "drop"
  ) %>%
  dplyr::mutate(Scenario = as.character(Scenario))

summary_models_df <- raw_common8_df %>%
  dplyr::mutate(
    Architecture = factor(Architecture, levels = arch_order),
    Scenario     = factor(Scenario,     levels = scenario_order)
  ) %>%
  dplyr::group_by(Architecture, Scenario) %>%
  dplyr::summarise(
    ACC_Mean  = mean(ACC),  ACC_CI  = 1.96 * sd(ACC)  / sqrt(dplyr::n()),
    F1_Mean   = mean(F1),   F1_CI   = 1.96 * sd(F1)   / sqrt(dplyr::n()),
    RMSE_Mean = mean(RMSE), RMSE_CI = 1.96 * sd(RMSE) / sqrt(dplyr::n()),
    R2_Mean   = mean(R2),   R2_CI   = 1.96 * sd(R2)   / sqrt(dplyr::n()),
    .groups   = "drop"
  ) %>%
  dplyr::mutate(
    Accuracy = sprintf("%.3f (±%.3f)", ACC_Mean,  ACC_CI),
    F1_Score = sprintf("%.3f (±%.3f)", F1_Mean,   F1_CI),
    RMSE     = sprintf("%.3f (±%.3f)", RMSE_Mean, RMSE_CI),
    R2       = sprintf("%.3f (±%.3f)", R2_Mean,   R2_CI)
  )

compute_paired_contrast <- function(df_raw, model_a, model_b, contrast_label) {
  a_df <- df_raw %>%
    dplyr::filter(Architecture == model_a) %>%
    dplyr::rename(ACC_A = ACC, F1_A = F1, RMSE_A = RMSE, R2_A = R2) %>%
    dplyr::select(Scenario, Fold, ACC_A, F1_A, RMSE_A, R2_A)
  b_df <- df_raw %>%
    dplyr::filter(Architecture == model_b) %>%
    dplyr::rename(ACC_B = ACC, F1_B = F1, RMSE_B = RMSE, R2_B = R2) %>%
    dplyr::select(Scenario, Fold, ACC_B, F1_B, RMSE_B, R2_B)

  dplyr::inner_join(a_df, b_df, by = c("Scenario", "Fold")) %>%
    dplyr::mutate(
      dACC = ACC_A - ACC_B, dF1 = F1_A - F1_B,
      dRMSE = RMSE_A - RMSE_B, dR2 = R2_A - R2_B,
      Scenario = factor(Scenario, levels = scenario_order)
    ) %>%
    dplyr::group_by(Scenario) %>%
    dplyr::summarise(
      Group         = contrast_label,
      Accuracy      = sprintf("%+.3f (±%.3f)", mean(dACC),  1.96 * sd(dACC)  / sqrt(dplyr::n())),
      F1_Score      = sprintf("%+.3f (±%.3f)", mean(dF1),   1.96 * sd(dF1)   / sqrt(dplyr::n())),
      RMSE          = sprintf("%+.3f (±%.3f)", mean(dRMSE), 1.96 * sd(dRMSE) / sqrt(dplyr::n())),
      R2            = sprintf("%+.3f (±%.3f)", mean(dR2),   1.96 * sd(dR2)   / sqrt(dplyr::n())),
      Paired_p_RMSE = sprintf("%.2e", stats::t.test(RMSE_A, RMSE_B, paired = TRUE)$p.value),
      Paired_p_F1   = sprintf("%.2e", stats::t.test(F1_A,   F1_B,   paired = TRUE)$p.value),
      .groups       = "drop"
    ) %>%
    dplyr::select(Group, Scenario, Accuracy, F1_Score, RMSE, R2, Paired_p_RMSE, Paired_p_F1) %>%
    dplyr::mutate(Scenario = as.character(Scenario))
}

paired_contrasts_df <- dplyr::bind_rows(
  compute_paired_contrast(raw_common8_df, "LSTM_SPAT_Common8", "MLP_SPAT_Common8", "LSTM_SPAT minus MLP_SPAT (Common 1985-2020)"),
  compute_paired_contrast(raw_common8_df, "MLP_SEQ7_Windowed", "MLP_SPAT_Common8", "MLP_SEQ7 minus MLP_SPAT (35-yr Window Effect)"),
  compute_paired_contrast(raw_common8_df, "LSTM_SPAT_Common8", "MLP_SEQ7_Windowed", "LSTM_SPAT minus MLP_SEQ7 (Pure Recurrence Effect)")
)

table_s1_export <- dplyr::bind_rows(
  summary_models_df %>%
    dplyr::transmute(
      Group = as.character(Architecture), Scenario = as.character(Scenario),
      Accuracy = Accuracy, F1_Score = F1_Score, RMSE = RMSE, R2 = R2, Paired_p_RMSE = "-"
    ),
  paired_contrasts_df %>%
    dplyr::select(Group, Scenario, Accuracy, F1_Score, RMSE, R2, Paired_p_RMSE)
)

print(tibble::as_tibble(check_14_vs_8), width = Inf)
print(tibble::as_tibble(summary_models_df) %>% dplyr::select(Architecture, Scenario, Accuracy, F1_Score, RMSE, R2), width = Inf)
print(tibble::as_tibble(paired_contrasts_df), width = Inf)

rds_path  <- file.path(out_dir, "Controlled_SPAT_1985_2020_SM.rds")
csv_path  <- file.path(tab_dir, "Supplementary_Table_S1_Controlled_SPAT_1985_2020.csv")
docx_path <- file.path(tab_dir, "Supplementary_Table_S1_Controlled_SPAT_1985_2020.docx")

saveRDS(
  list(
    raw_common8 = raw_common8_df, raw_check14 = raw_check14_df,
    check_14_vs_8 = check_14_vs_8, summary_models = summary_models_df,
    paired_contrasts = paired_contrasts_df, table_s1 = table_s1_export
  ),
  rds_path
)
write.csv(table_s1_export, csv_path, row.names = FALSE)

if (requireNamespace("gt", quietly = TRUE)) {
  tryCatch({
    gt_tbl <- table_s1_export %>%
      gt::gt(groupname_col = "Group") %>%
      gt::tab_header(
        title    = "Supplementary Table S1: Controlled 10-Fold Spatial Evaluation (1985-2020 Common Test Set)",
        subtitle = "Means (± 95% CI) and paired fold-level differences across identical held-out 10x10 spatial blocks (K = 10)"
      )
    gt::gtsave(gt_tbl, docx_path)
  }, error = function(e) {
    message("Note: Could not write .docx (check if open in Word): ", e$message)
  })
}

cat(sprintf("
COMPLETED 11_Controlled_SPAT_Comparison_SM.R in %.2f minutes!
",
            as.numeric(difftime(Sys.time(), t_script_start, units = "mins"))))
