# ==============================================================================
# Script: tti_common.R
# Title: Shared High-Speed GPU Training & Monte Carlo Shapley Utilities
# Description: Core functions shared across the TTI_ANN_FIG workflow:
#                - NetCDF extraction & spatial block indexing
#                - 2D contemporaneous & 3D chronological sequence builders
#                - MLP (128-64) & stacked LSTM (128-64) torch modules
#                - Full-VRAM GPU training loops using CUDA torch_randperm +
#                  C++ torch_split (zero host-to-GPU per-batch slicing) and
#                  fused 65,536-sample validation/inference passes
#                - Harmonized 2D (MLP) & 3D trajectory (LSTM) Monte Carlo
#                  Shapley estimators (Strumbelj & Kononenko, 2014) plus
#                  2-block temporal inertia Shapley decomposition
# Reference: Stips et al. (2026) - Environmental Modelling & Software
# License: GPL-3.0
# ==============================================================================

suppressPackageStartupMessages({
  library(torch)
  library(terra)
  library(dplyr)
  library(abind)
  library(Metrics)
  library(tibble)
})

VAR_COM <- list(
  MSFD_Baseline  = c("Nit", "Pho", "Chla", "DO2_mg", "Secchi"),
  Remote_Sensing = c("Temp", "Chla", "Depth", "Secchi"),
  Comprehensive  = c("Nit", "Pho", "Chla", "DO2_mg", "Secchi", "Temp", "Depth")
)

init_tti_torch <- function(num_threads = 4L, seed = 123L) {
  # Restrict host OpenMP CPU threads dynamically (safe across repeated runs)
  torch_set_num_threads(as.integer(num_threads))
  set.seed(as.integer(seed))
  torch_manual_seed(as.integer(seed))
  if (cuda_is_available()) torch_device("cuda") else torch_device("cpu")
}

load_baltic_3d <- function(rfile = "./GES_Baltic_5year_ALLE_Combined_4D.nc",
                           zip_file = "./GES_Baltic_5year_ALLE_Combined_4D.nc.zip",
                           block_size = 10L, ntime = 14L) {
  if (!file.exists(rfile) && file.exists(zip_file)) {
    cat("Unzipping", zip_file, "...
")
    unzip(zip_file, exdir = dirname(rfile))
  }
  if (!file.exists(rfile)) {
    stop("NetCDF dataset not found: ", rfile)
  }

  baltic_sds  <- terra::sds(rfile)
  var_names   <- names(baltic_sds)
  depth_layer <- baltic_sds[["Depth"]][[1]]
  depth_vals  <- terra::values(depth_layer, mat = FALSE)
  ii_good     <- which(!is.na(depth_vals))
  ngoodp      <- length(ii_good)

  rc_coords      <- terra::rowColFromCell(depth_layer, ii_good)
  spatial_blocks <- paste0(
    ceiling(rc_coords[, 1] / block_size), "_",
    ceiling(rc_coords[, 2] / block_size)
  )

  master_3d <- array(
    NA_real_,
    dim      = c(ngoodp, ntime, length(var_names)),
    dimnames = list(NULL, NULL, var_names)
  )

  for (v in var_names) {
    v_mat <- terra::values(baltic_sds[[v]], mat = TRUE)
    if (ncol(v_mat) == 1L) {
      master_3d[, , v] <- matrix(v_mat[ii_good, 1L], nrow = ngoodp, ncol = ntime)
    } else {
      master_3d[, , v] <- v_mat[ii_good, 1:ntime]
    }
  }

  # Consistent log10 transformation of Chlorophyll-a across all architectures
  master_3d[, , "Chla"] <- log10(pmax(master_3d[, , "Chla"] + 0.01, 1e-6))

  list(
    master_3d      = master_3d,
    ii_good        = ii_good,
    ngoodp         = ngoodp,
    spatial_blocks = spatial_blocks,
    depth_layer    = depth_layer
  )
}

assign_kfold_blocks <- function(spatial_blocks, n_splits = 10L, seed = 123L) {
  set.seed(as.integer(seed))
  unique_blocks    <- unique(spatial_blocks)
  n_blocks         <- length(unique_blocks)
  fold_assignments <- sample(rep(1:n_splits, length.out = n_blocks))
  block_to_fold    <- setNames(fold_assignments, unique_blocks)
  unname(block_to_fold[spatial_blocks])
}

flatten_2d <- function(data_3d, node_indices, time_indices, features, target_var = "TTI") {
  n_rows <- length(node_indices) * length(time_indices)
  sub_x  <- data_3d[node_indices, time_indices, features, drop = FALSE]
  X_mat  <- matrix(sub_x, nrow = n_rows, ncol = length(features))
  Y_vec  <- as.numeric(data_3d[node_indices, time_indices, target_var])
  list(X = X_mat, Y = Y_vec)
}

create_sequences_3d <- function(data_3d, node_indices, target_times, features,
                                target_var = "TTI", seq_len = 7L) {
  valid_t <- target_times[target_times >= seq_len]
  x_list  <- vector("list", length(valid_t))
  y_list  <- vector("list", length(valid_t))

  for (idx_t in seq_along(valid_t)) {
    t_step   <- valid_t[idx_t]
    t_window <- (t_step - seq_len + 1L):t_step
    x_list[[idx_t]] <- data_3d[node_indices, t_window, features, drop = FALSE]
    y_list[[idx_t]] <- as.numeric(data_3d[node_indices, t_step, target_var])
  }

  X_out <- if (length(x_list) == 1L) x_list[[1L]] else abind::abind(x_list, along = 1L)
  dimnames(X_out) <- NULL
  Y_out <- unlist(y_list, use.names = FALSE)
  list(X = X_out, Y = Y_out)
}

mlp_net <- nn_module(
  "MLP_TTI",
  initialize = function(in_features) {
    self$net <- nn_sequential(
      nn_linear(in_features, 128),
      nn_relu(),
      nn_dropout(p = 0.2),
      nn_linear(128, 64),
      nn_relu(),
      nn_dropout(p = 0.2),
      nn_linear(64, 1)
    )
  },
  forward = function(x) {
    self$net(x)
  }
)

lstm_net <- nn_module(
  "LSTM_TTI",
  initialize = function(nvari, seq_len = 7L) {
    self$seq_len <- seq_len
    self$lstm1   <- nn_lstm(input_size = nvari, hidden_size = 128, batch_first = TRUE)
    self$drop1   <- nn_dropout(p = 0.2)
    self$lstm2   <- nn_lstm(input_size = 128, hidden_size = 64, batch_first = TRUE)
    self$drop2   <- nn_dropout(p = 0.2)
    self$fc      <- nn_linear(64, 1)
  },
  forward = function(x) {
    out1      <- self$lstm1(x)[[1]]
    out1      <- self$drop1(out1)
    out2      <- self$lstm2(out1)[[1]]
    last_step <- out2[, self$seq_len, , drop = FALSE]$view(c(x$size(1), 64))
    last_step <- self$drop2(last_step)
    self$fc(last_step)
  }
)

# High-speed 2D MLP trainer:
# - batch_size = 2048L strictly preserved for Adam weight updates
# - val_batch_size = 65536L evaluates validation MSE without 2048-row slicing
# - GPU torch_randperm + C++ torch_split eliminates host-to-GPU per-batch indexing
train_mlp_2D <- function(model, X_train, Y_train, X_val, Y_val,
                         device, batch_size = 2048L, val_batch_size = 65536L,
                         num_epochs = 150L, patience = 20L, lr = 0.002,
                         fold_label = NULL) {
  model     <- model$to(device = device)
  optimizer <- optim_adam(model$parameters, lr = lr)
  criterion <- nn_mse_loss()

  x_tr <- torch_tensor(X_train, dtype = torch_float(), device = device)
  y_tr <- torch_tensor(matrix(Y_train, ncol = 1L), dtype = torch_float(), device = device)
  x_va <- torch_tensor(X_val,   dtype = torch_float(), device = device)
  y_va <- torch_tensor(matrix(Y_val,   ncol = 1L), dtype = torch_float(), device = device)

  n_train      <- nrow(X_train)
  n_val        <- nrow(X_val)
  x_va_batches <- torch_split(x_va, val_batch_size, dim = 1L)
  y_va_batches <- torch_split(y_va, val_batch_size, dim = 1L)

  best_val_loss <- Inf
  best_state    <- NULL
  epochs_no_imp <- 0L

  for (epoch in seq_len(num_epochs)) {
    model$train()
    perm_gpu  <- torch_randperm(n_train, dtype = torch_long(), device = device) + 1L
    x_batches <- torch_split(x_tr[perm_gpu, , drop = FALSE], batch_size, dim = 1L)
    y_batches <- torch_split(y_tr[perm_gpu, , drop = FALSE], batch_size, dim = 1L)

    for (b in seq_along(x_batches)) {
      optimizer$zero_grad()
      preds <- model(x_batches[[b]])
      loss  <- criterion(preds, y_batches[[b]])
      loss$backward()
      optimizer$step()
    }

    model$eval()
    val_loss_sum <- 0.0
    with_no_grad({
      for (b in seq_along(x_va_batches)) {
        n_b     <- x_va_batches[[b]]$size(1)
        v_preds <- model(x_va_batches[[b]])
        v_loss  <- criterion(v_preds, y_va_batches[[b]])
        val_loss_sum <- val_loss_sum + as.numeric(v_loss$cpu()) * n_b
      }
    })

    avg_val_loss <- val_loss_sum / n_val
    if (avg_val_loss < best_val_loss) {
      best_val_loss <- avg_val_loss
      epochs_no_imp <- 0L
      best_state    <- lapply(model$state_dict(), function(p) p$detach()$clone()$cpu())
    } else {
      epochs_no_imp <- epochs_no_imp + 1L
    }

    if (epochs_no_imp >= patience) {
      if (!is.null(fold_label)) {
        cat(sprintf("      %s early stopped at epoch %d.
", fold_label, epoch))
      }
      break
    }
  }

  if (!is.null(best_state)) {
    best_state_dev <- lapply(best_state, function(p) p$to(device = device))
    model$load_state_dict(best_state_dev)
  }
  model$eval()
  model
}

# High-speed 3D LSTM trainer:
train_lstm_3D <- function(model, X_train, Y_train, X_val, Y_val,
                          device, batch_size = 2048L, val_batch_size = 65536L,
                          num_epochs = 150L, patience = 20L, lr = 0.002,
                          fold_label = NULL) {
  model     <- model$to(device = device)
  optimizer <- optim_adam(model$parameters, lr = lr)
  criterion <- nn_mse_loss()

  x_tr <- torch_tensor(X_train, dtype = torch_float(), device = device)
  y_tr <- torch_tensor(matrix(Y_train, ncol = 1L), dtype = torch_float(), device = device)
  x_va <- torch_tensor(X_val,   dtype = torch_float(), device = device)
  y_va <- torch_tensor(matrix(Y_val,   ncol = 1L), dtype = torch_float(), device = device)

  n_train      <- dim(X_train)[1]
  n_val        <- dim(X_val)[1]
  x_va_batches <- torch_split(x_va, val_batch_size, dim = 1L)
  y_va_batches <- torch_split(y_va, val_batch_size, dim = 1L)

  best_val_loss <- Inf
  best_state    <- NULL
  epochs_no_imp <- 0L

  for (epoch in seq_len(num_epochs)) {
    model$train()
    perm_gpu  <- torch_randperm(n_train, dtype = torch_long(), device = device) + 1L
    x_batches <- torch_split(x_tr[perm_gpu, , , drop = FALSE], batch_size, dim = 1L)
    y_batches <- torch_split(y_tr[perm_gpu, , drop = FALSE],   batch_size, dim = 1L)

    for (b in seq_along(x_batches)) {
      optimizer$zero_grad()
      preds <- model(x_batches[[b]])
      loss  <- criterion(preds, y_batches[[b]])
      loss$backward()
      optimizer$step()
    }

    model$eval()
    val_loss_sum <- 0.0
    with_no_grad({
      for (b in seq_along(x_va_batches)) {
        n_b     <- x_va_batches[[b]]$size(1)
        v_preds <- model(x_va_batches[[b]])
        v_loss  <- criterion(v_preds, y_va_batches[[b]])
        val_loss_sum <- val_loss_sum + as.numeric(v_loss$cpu()) * n_b
      }
    })

    avg_val_loss <- val_loss_sum / n_val
    if (avg_val_loss < best_val_loss) {
      best_val_loss <- avg_val_loss
      epochs_no_imp <- 0L
      best_state    <- lapply(model$state_dict(), function(p) p$detach()$clone()$cpu())
    } else {
      epochs_no_imp <- epochs_no_imp + 1L
    }

    if (epochs_no_imp >= patience) {
      if (!is.null(fold_label)) {
        cat(sprintf("      %s early stopped at epoch %d.
", fold_label, epoch))
      }
      break
    }
  }

  if (!is.null(best_state)) {
    best_state_dev <- lapply(best_state, function(p) p$to(device = device))
    model$load_state_dict(best_state_dev)
  }
  model$eval()
  model
}

predict_2D_batches <- function(model, X_2d, device, batch_size = 65536L) {
  model$eval()
  n_samples <- nrow(X_2d)
  preds_out <- numeric(n_samples)
  n_batches <- ceiling(n_samples / batch_size)
  with_no_grad({
    for (b in seq_len(n_batches)) {
      s_i <- (b - 1L) * batch_size + 1L
      e_i <- min(b * batch_size, n_samples)
      x_b <- torch_tensor(X_2d[s_i:e_i, , drop = FALSE], dtype = torch_float(), device = device)
      preds_out[s_i:e_i] <- as.numeric(model(x_b)$view(c(-1))$cpu())
    }
  })
  preds_out
}

predict_3D_batches <- function(model, X_3d, device, batch_size = 65536L) {
  model$eval()
  n_samples <- dim(X_3d)[1]
  preds_out <- numeric(n_samples)
  n_batches <- ceiling(n_samples / batch_size)
  with_no_grad({
    for (b in seq_len(n_batches)) {
      s_i <- (b - 1L) * batch_size + 1L
      e_i <- min(b * batch_size, n_samples)
      x_b <- torch_tensor(X_3d[s_i:e_i, , , drop = FALSE], dtype = torch_float(), device = device)
      preds_out[s_i:e_i] <- as.numeric(model(x_b)$view(c(-1))$cpu())
    }
  })
  preds_out
}

calc_eval_metrics <- function(true_tti, prob_preds, threshold = 0.71) {
  pred_ges <- as.integer(prob_preds > threshold)
  true_ges <- as.integer(true_tti   > threshold)

  tp   <- sum(pred_ges == 1L & true_ges == 1L)
  fp   <- sum(pred_ges == 1L & true_ges == 0L)
  fn   <- sum(pred_ges == 0L & true_ges == 1L)
  tn   <- sum(pred_ges == 0L & true_ges == 0L)
  acc  <- (tp + tn) / length(true_ges)
  prec <- if ((tp + fp) > 0L) tp / (tp + fp) else 0.0
  rec  <- if ((tp + fn) > 0L) tp / (tp + fn) else 0.0
  f1   <- if ((prec + rec) > 0.0) 2.0 * prec * rec / (prec + rec) else 0.0

  rmse_val <- Metrics::rmse(true_tti, prob_preds)
  ss_res   <- sum((true_tti - prob_preds)^2)
  ss_tot   <- sum((true_tti - mean(true_tti))^2)
  r2_val   <- 1.0 - (ss_res / ss_tot)

  list(
    ACC = acc, Precision = prec, Recall = rec, F1 = f1,
    RMSE = rmse_val, R2 = r2_val,
    pred_ges = pred_ges, true_ges = true_ges
  )
}

# Unified 2D Monte Carlo Shapley Estimator for MLP (Strumbelj & Kononenko, 2014)
compute_2d_shap_mlp <- function(model, X_bg_2d, X_test_2d, feature_names,
                                device, nsim = 50L, batch_size = 65536L, seed = 123L) {
  set.seed(as.integer(seed))
  n_sub <- nrow(X_test_2d)
  n_bg  <- nrow(X_bg_2d)
  nvari <- length(feature_names)

  shap_accum <- matrix(0.0, nrow = n_sub, ncol = nvari)

  for (sim in seq_len(nsim)) {
    bg_draw <- sample.int(n_bg, size = n_sub, replace = TRUE)
    X_curr  <- X_bg_2d[bg_draw, , drop = FALSE]

    rand_mat <- matrix(runif(n_sub * nvari), nrow = n_sub, ncol = nvari)
    perms    <- t(apply(rand_mat, 1L, order))

    prev_preds <- predict_2D_batches(model, X_curr, device, batch_size)

    for (s_step in seq_len(nvari)) {
      feat_col <- perms[, s_step]
      for (f in seq_len(nvari)) {
        r_idx <- which(feat_col == f)
        if (length(r_idx) > 0L) {
          X_curr[r_idx, f] <- X_test_2d[r_idx, f]
        }
      }
      new_preds <- predict_2D_batches(model, X_curr, device, batch_size)
      diff      <- new_preds - prev_preds
      idx_mat   <- cbind(seq_len(n_sub), feat_col)
      shap_accum[idx_mat] <- shap_accum[idx_mat] + diff
      prev_preds <- new_preds
    }
  }

  shap_vals <- shap_accum / nsim
  colnames(shap_vals) <- feature_names

  feat_df <- as.data.frame(X_test_2d)
  colnames(feat_df) <- feature_names

  global_imp <- colMeans(abs(shap_vals))
  list(shap_vals = shap_vals, feature_data = feat_df, global_imp = global_imp)
}

# Unified 3D Trajectory-Level Monte Carlo Shapley Estimator for LSTM (Strumbelj & Kononenko, 2014)
compute_3d_shap_lstm <- function(model, X_bg_3d, X_test_3d, feature_names,
                                 device, nsim = 50L, batch_size = 65536L, seed = 123L) {
  set.seed(as.integer(seed))
  n_sub <- dim(X_test_3d)[1]
  n_bg  <- dim(X_bg_3d)[1]
  nvari <- length(feature_names)

  shap_accum <- matrix(0.0, nrow = n_sub, ncol = nvari)

  for (sim in seq_len(nsim)) {
    bg_draw <- sample.int(n_bg, size = n_sub, replace = TRUE)
    X_curr  <- X_bg_3d[bg_draw, , , drop = FALSE]

    rand_mat <- matrix(runif(n_sub * nvari), nrow = n_sub, ncol = nvari)
    perms    <- t(apply(rand_mat, 1L, order))

    prev_preds <- predict_3D_batches(model, X_curr, device, batch_size)

    for (s_step in seq_len(nvari)) {
      feat_col <- perms[, s_step]
      for (f in seq_len(nvari)) {
        r_idx <- which(feat_col == f)
        if (length(r_idx) > 0L) {
          X_curr[r_idx, , f] <- X_test_3d[r_idx, , f]
        }
      }
      new_preds <- predict_3D_batches(model, X_curr, device, batch_size)
      diff      <- new_preds - prev_preds
      idx_mat   <- cbind(seq_len(n_sub), feat_col)
      shap_accum[idx_mat] <- shap_accum[idx_mat] + diff
      prev_preds <- new_preds
    }
  }

  shap_vals <- shap_accum / nsim
  colnames(shap_vals) <- feature_names

  seq_len <- dim(X_test_3d)[2]
  feat_df <- as.data.frame(X_test_3d[, seq_len, , drop = TRUE])
  colnames(feat_df) <- feature_names

  global_imp <- colMeans(abs(shap_vals))
  list(shap_vals = shap_vals, feature_data = feat_df, global_imp = global_imp)
}

# Exact 2-Player Temporal Block Shapley: Steps 1..(seq_len-1) vs Step seq_len
compute_temporal_block_shap <- function(model, X_bg_3d, X_test_3d, feature_names,
                                        device, nsim = 50L, batch_size = 65536L, seed = 123L) {
  set.seed(as.integer(seed))
  n_sub   <- dim(X_test_3d)[1]
  n_bg    <- dim(X_bg_3d)[1]
  seq_len <- dim(X_test_3d)[2]
  hist_t  <- 1:(seq_len - 1L)
  dyn_idx <- which(feature_names != "Depth")

  phi_hist_all_acc <- numeric(n_sub)
  phi_curr_all_acc <- numeric(n_sub)
  phi_hist_dyn_acc <- numeric(n_sub)
  phi_curr_dyn_acc <- numeric(n_sub)

  for (sim in seq_len(nsim)) {
    bg_draw <- sample.int(n_bg, size = n_sub, replace = TRUE)
    X_00    <- X_bg_3d[bg_draw, , , drop = FALSE]

    # A. Full-sequence 2-block split (Steps 1..6 vs Step 7)
    X_10 <- X_00
    X_10[, hist_t, ] <- X_test_3d[, hist_t, ]
    X_01 <- X_00
    X_01[, seq_len, ] <- X_test_3d[, seq_len, ]

    v_00 <- predict_3D_batches(model, X_00,      device, batch_size)
    v_10 <- predict_3D_batches(model, X_10,      device, batch_size)
    v_01 <- predict_3D_batches(model, X_01,      device, batch_size)
    v_11 <- predict_3D_batches(model, X_test_3d, device, batch_size)

    phi_hist_all_acc <- phi_hist_all_acc + 0.5 * ((v_10 - v_00) + (v_11 - v_01))
    phi_curr_all_acc <- phi_curr_all_acc + 0.5 * ((v_01 - v_00) + (v_11 - v_10))

    # B. Dynamic-predictors-only 2-block split (holding static Depth fixed at test cell)
    X_d00 <- X_00
    if (length(dyn_idx) < length(feature_names)) {
      depth_col <- which(feature_names == "Depth")
      X_d00[, , depth_col] <- X_test_3d[, , depth_col]
    }
    X_d10 <- X_d00
    X_d10[, hist_t, dyn_idx] <- X_test_3d[, hist_t, dyn_idx]
    X_d01 <- X_d00
    X_d01[, seq_len, dyn_idx] <- X_test_3d[, seq_len, dyn_idx]

    vd_00 <- predict_3D_batches(model, X_d00, device, batch_size)
    vd_10 <- predict_3D_batches(model, X_d10, device, batch_size)
    vd_01 <- predict_3D_batches(model, X_d01, device, batch_size)

    phi_hist_dyn_acc <- phi_hist_dyn_acc + 0.5 * ((vd_10 - vd_00) + (v_11 - vd_01))
    phi_curr_dyn_acc <- phi_curr_dyn_acc + 0.5 * ((vd_01 - vd_00) + (v_11 - vd_10))
  }

  phi_hist_all <- mean(abs(phi_hist_all_acc / nsim))
  phi_curr_all <- mean(abs(phi_curr_all_acc / nsim))
  phi_hist_dyn <- mean(abs(phi_hist_dyn_acc / nsim))
  phi_curr_dyn <- mean(abs(phi_curr_dyn_acc / nsim))

  list(
    History_SHAP          = phi_hist_all,
    Current_SHAP          = phi_curr_all,
    History_Share_Pct     = 100.0 * phi_hist_all / (phi_hist_all + phi_curr_all),
    History_Dyn_Share_Pct = 100.0 * phi_hist_dyn / (phi_hist_dyn + phi_curr_dyn)
  )
}

# Stacks fold/origin SHAP tables cleanly in split order (matching existing .rds layout)
combine_stacked_shap <- function(raw_shap_export) {
  for (scen in names(raw_shap_export)) {
    sv_all <- do.call(rbind, raw_shap_export[[scen]]$shap_vals)
    fd_all <- do.call(rbind, raw_shap_export[[scen]]$feature_data)
    rownames(sv_all) <- NULL
    rownames(fd_all) <- NULL
    raw_shap_export[[scen]]$shap_vals    <- sv_all
    raw_shap_export[[scen]]$feature_data <- fd_all
  }
  raw_shap_export
}
combine_interleaved_shap <- combine_stacked_shap
