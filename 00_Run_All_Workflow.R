# ==============================================================================
# Script: 00_Run_All_Workflow.R
# Title: Master Reproducible Pipeline for TTI Deep Learning Emulation (R)
# Description:
#   1. Verifies all required R packages from requirements_R.txt up front
#      (prompting interactively to install any missing libraries before training).
#   2. Inhibits Windows system sleep automatically while the workflow is running
#      (via Win32 SetThreadExecutionState, automatically restored upon exit).
#   3. Mirrors all live console output into ./output_collection.txt.
#   4. Executes training, 2D/3D SHAP, controlled 1985-2020 comparison, tables,
#      and figures (Scripts 01-11). Supports --skip-training and --install-packages.
# Reference: Stips et al. (2026) - Environmental Modelling & Software
# License: GPL-3.0
# ==============================================================================

args             <- commandArgs(trailingOnly = TRUE)
skip_training    <- "--skip-training"    %in% args
auto_install_pkg <- "--install-packages" %in% args

# Ensure working directory is the repository folder if sourced from elsewhere
if (!file.exists("tti_common.R") && file.exists("~/TTI_ANN_FIG/tti_common.R")) {
  setwd("~/TTI_ANN_FIG")
}

# --- 1. UP-FRONT PACKAGE VERIFICATION (requirements_R.txt) ---
check_r_requirements <- function(req_file = "requirements_R.txt", auto_install = FALSE) {
  if (!file.exists(req_file)) {
    warning("requirements_R.txt not found; skipping pre-flight package check.")
    return(invisible(TRUE))
  }

  raw_lines <- readLines(req_file, warn = FALSE, encoding = "UTF-8")
  pkgs      <- trimws(sub("#.*$", "", raw_lines))
  pkgs      <- unique(pkgs[nzchar(pkgs)])

  # Also check if 07_Plot_Fig1_Spatial_Block_Map.R requests high-res Natural Earth
  needs_hires <- FALSE
  if (file.exists("07_Plot_Fig1_Spatial_Block_Map.R")) {
    code_07 <- paste(readLines("07_Plot_Fig1_Spatial_Block_Map.R", warn = FALSE), collapse = "\n")
    if (grepl("rnaturalearthhires|scale\\s*=\\s*['\"]large['\"]", code_07)) {
      pkgs        <- unique(c(pkgs, "rnaturalearthhires"))
      needs_hires <- TRUE
    }
  }

  missing_pkgs <- pkgs[!vapply(pkgs, requireNamespace, logical(1), quietly = TRUE)]

  if (length(missing_pkgs) > 0L) {
    cat("\n======================================================================\n")
    cat("MISSING R PACKAGES DETECTED:\n  ", paste(missing_pkgs, collapse = ", "), "\n", sep = "")
    cat("======================================================================\n")

    do_install <- auto_install
    if (!do_install && interactive()) {
      ans <- trimws(readline(prompt = "Install missing R packages now before starting? [Y/n]: "))
      do_install <- (ans == "" || tolower(substr(ans, 1L, 1L)) == "y")
    }

    if (do_install) {
      repos_vec <- c("https://cloud.r-project.org")
      if (needs_hires || "rnaturalearthhires" %in% missing_pkgs) {
        repos_vec <- c("https://ropensci.r-universe.dev", repos_vec)
      }
      install.packages(missing_pkgs, repos = repos_vec, dependencies = TRUE)

      still_missing <- missing_pkgs[!vapply(missing_pkgs, requireNamespace, logical(1), quietly = TRUE)]
      if (length(still_missing) > 0L) {
        stop("Failed to install required R packages: ", paste(still_missing, collapse = ", "))
      }
      cat("All required R packages are now installed.\n")
    } else {
      stop(
        "Please install missing R packages first:\n  install.packages(c(",
        paste(sprintf('"%s"', missing_pkgs), collapse = ", "),
        '), repos = c("https://ropensci.r-universe.dev", "https://cloud.r-project.org"))'
      )
    }
  } else {
    cat("Pre-flight check passed: all ", length(pkgs), " required R packages are installed.\n", sep = "")
  }

  # Verify LibTorch C++/CUDA backend binaries are installed
  if (requireNamespace("torch", quietly = TRUE) && !torch::torch_is_installed()) {
    if (auto_install || interactive()) {
      cat("Installing LibTorch backend binaries via torch::install_torch()...\n")
      torch::install_torch()
    } else {
      stop("LibTorch backend is missing. Run torch::install_torch() in R.")
    }
  }
  invisible(TRUE)
}

check_r_requirements("requirements_R.txt", auto_install = auto_install_pkg)

# --- 2. PROCESS-SCOPED WINDOWS SLEEP INHIBITOR ---
# Uses Win32 SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED = 0x80000001)
# via a lightweight background watcher tied to R's PID. Keeps CPU/GPU awake while
# running and automatically restores normal Windows sleep as soon as R finishes/exits.
start_windows_keep_awake <- function() {
  is_win <- (.Platform$OS.type == "windows")
  has_ps <- nzchar(Sys.which("powershell.exe"))
  if (!is_win && !has_ps) return(NULL)

  r_pid   <- Sys.getpid()
  flag_fn <- normalizePath(tempfile(pattern = "tti_awake_", fileext = ".flag"), mustWork = FALSE)
  writeLines("awake", flag_fn)
  flag_ps <- gsub("\\\\", "/", flag_fn)

  if (is_win) {
    ps_cmd <- paste0(
      "Add-Type -MemberDefinition '[DllImport(\"kernel32.dll\")] public static extern uint SetThreadExecutionState(uint esFlags);' ",
      "-Name 'Win32Sleep' -Namespace 'Win32'; ",
      "try { ",
      "while ((Test-Path '", flag_ps, "') -and (Get-Process -Id ", r_pid, " -ErrorAction SilentlyContinue)) { ",
      "[Win32.Win32Sleep]::SetThreadExecutionState(2147483649) | Out-Null; Start-Sleep -Seconds 20 ",
      "} } finally { [Win32.Win32Sleep]::SetThreadExecutionState(2147483648) | Out-Null }"
    )
  } else {
    # WSL2 fallback using powershell.exe
    win_flag <- tryCatch(system2("wslpath", c("-w", flag_fn), stdout = TRUE), error = function(e) "")
    if (!length(win_flag) || !nzchar(win_flag)) return(NULL)
    ps_cmd <- paste0(
      "Add-Type -MemberDefinition '[DllImport(\"kernel32.dll\")] public static extern uint SetThreadExecutionState(uint esFlags);' ",
      "-Name 'Win32Sleep' -Namespace 'Win32'; ",
      "try { while (Test-Path '", win_flag, "') { ",
      "[Win32.Win32Sleep]::SetThreadExecutionState(2147483649) | Out-Null; Start-Sleep -Seconds 20 ",
      "} } finally { [Win32.Win32Sleep]::SetThreadExecutionState(2147483648) | Out-Null }"
    )
  }

  tryCatch({
    system2(
      "powershell.exe",
      args   = c("-NoProfile", "-NonInteractive", "-WindowStyle", "Hidden", "-Command", shQuote(ps_cmd)),
      wait   = FALSE,
      stdout = FALSE,
      stderr = FALSE
    )
    list(flag_file = flag_fn)
  }, error = function(e) {
    if (file.exists(flag_fn)) unlink(flag_fn)
    NULL
  })
}

stop_windows_keep_awake <- function(handle) {
  if (!is.null(handle) && !is.null(handle$flag_file) && file.exists(handle$flag_file)) {
    unlink(handle$flag_file, force = TRUE)
  }
}

# --- 3. CONSOLE LOGGING TO output_collection.txt & CLEANUP ---
run_master_pipeline <- function() {
  workflow_start <- Sys.time()
  awake_handle   <- start_windows_keep_awake()

  log_file      <- "./output_collection.txt"
  sink_depth_0  <- sink.number()
  log_con       <- file(log_file, open = "wt", encoding = "UTF-8")
  sink(log_con, type = "output", split = TRUE)

  on.exit({
    while (sink.number() > sink_depth_0) {
      sink(type = "output")
    }
    try(close(log_con), silent = TRUE)
    stop_windows_keep_awake(awake_handle)
    cat("Sleep lock released and full console transcript saved to: ", log_file, "\n", sep = "")
  }, add = TRUE)

  cat("======================================================================\n")
  cat("TTI_ANN_FIG MASTER WORKFLOW LOG\n")
  cat(sprintf("Started at : %s\n", format(workflow_start, "%Y-%m-%d %H:%M:%S %Z")))
  cat(sprintf("R Version  : %s (%s)\n", R.version.string, R.version$platform))
  if (requireNamespace("torch", quietly = TRUE) && torch::cuda_is_available()) {
    gpu_name <- tryCatch(torch::cuda_get_device_name(1), error = function(e) "CUDA GPU")
    cat(sprintf("GPU Device : %s (CUDA %s)\n", gpu_name, as.character(torch::cuda_runtime_version())))
  } else {
    cat("GPU Device : CPU\n")
  }
  if (!is.null(awake_handle)) {
    cat("Sleep Guard: Active (Windows ES_SYSTEM_REQUIRED held until completion)\n")
  }
  cat("======================================================================\n")

  run_step <- function(script_name) {
    if (!file.exists(script_name)) {
      cat("WARNING: Skipping missing script: ", script_name, "\n", sep = "")
      return(invisible(NULL))
    }
    cat("\n======================================================================\n")
    cat(sprintf("EXECUTING: %s | Started at: %s\n", script_name, format(Sys.time(), "%H:%M:%S")))
    cat("======================================================================\n")
    t0 <- Sys.time()
    source(script_name, local = new.env(parent = globalenv()))
    dt <- as.numeric(difftime(Sys.time(), t0, units = "mins"))
    cat(sprintf("COMPLETED: %s in %.2f minutes.\n", script_name, dt))
    gc()
    if (requireNamespace("torch", quietly = TRUE) && torch::cuda_is_available()) {
      torch::cuda_empty_cache()
    }
  }

  training_scripts <- c(
    "01_Kfold_MLP_SPAT.R",
    "02_Kfold_LSTM_SPAT.R",
    "03_Rolling_MLP_TIME.R",
    "04_Rolling_LSTM_TIME.R",
    "05_Spatial_Ensemble_MLP_SPAT.R",
    "11_Controlled_SPAT_Comparison_SM.R"
  )

  post_scripts <- c(
    "06_Generate_Manuscript_Tables.R",
    "07_Plot_Fig1_Spatial_Block_Map.R",
    "08_Plot_Figs2_3_4_SHAP_Analysis.R",
    "09_Plot_Figs5_6_S3_Spatial_Ensemble.R",
    "10_Plot_FigsS1_S2_Confusion_Matrices.R"
  )

  if (!skip_training) {
    for (scr in training_scripts) run_step(scr)
  } else {
    cat("\nSkipping training scripts (01-05, 11); regenerating tables and figures...\n")
  }

  for (scr in post_scripts) run_step(scr)

  total_mins <- as.numeric(difftime(Sys.time(), workflow_start, units = "mins"))
  cat("\n======================================================================\n")
  cat(sprintf("ALL R PIPELINE STEPS COMPLETED SUCCESSFULLY in %.2f minutes.\n", total_mins))
  cat(sprintf("Finished at: %s\n", format(Sys.time(), "%Y-%m-%d %H:%M:%S %Z")))
  cat("======================================================================\n")
}

run_master_pipeline()
