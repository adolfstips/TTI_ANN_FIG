# ==============================================================================
# Script: 06_Generate_Manuscript_Tables.R
# Title: Compile and Export Manuscript Tables 2, 3, and 4
# Description: Aggregates summary outputs from Scripts 01-04 into publication-
#              ready CSV and Word (.docx) tables for Sections 3.1, 3.2, and 3.3.
# Reference: Stips et al. (2026) - Environmental Modelling & Software
# License: GPL-3.0
# ==============================================================================

library(dplyr)
library(tidyr)
library(tibble)

in_dir  <- if (dir.exists("./Output")) "./Output" else "./"
tab_dir <- "./Tables"
if (!dir.exists(tab_dir)) dir.create(tab_dir, recursive = TRUE)

mlp_spat  <- readRDS(file.path(in_dir, "Summary_MLP_SPAT.rds"))
lstm_spat <- readRDS(file.path(in_dir, "Summary_LSTM_SPAT.rds"))
mlp_time  <- readRDS(file.path(in_dir, "Summary_MLP_TIME.rds"))
lstm_time <- readRDS(file.path(in_dir, "Summary_LSTM_TIME.rds"))

scenario_order <- c("Comprehensive", "MSFD_Baseline", "Remote_Sensing")

format_perf_table <- function(df_lstm, name_lstm, df_mlp, name_mlp) {
  bind_rows(
    df_lstm$metrics %>% mutate(Architecture = name_lstm),
    df_mlp$metrics  %>% mutate(Architecture = name_mlp)
  ) %>%
    mutate(
      Architecture = factor(Architecture, levels = c(name_lstm, name_mlp)),
      Scenario     = factor(Scenario, levels = scenario_order)
    ) %>%
    arrange(Architecture, Scenario) %>%
    transmute(
      Architecture = as.character(Architecture),
      Scenario     = as.character(Scenario),
      Accuracy     = sprintf("%.3f (±%.3f)", ACC_Mean,  ACC_CI),
      F1_Score     = sprintf("%.3f (±%.3f)", F1_Mean,   F1_CI),
      RMSE         = sprintf("%.3f (±%.3f)", RMSE_Mean, RMSE_CI),
      R2           = sprintf("%.3f (±%.3f)", R2_Mean,   R2_CI)
    )
}

# --- TABLE 2: SPATIAL EXTRAPOLATION PERFORMANCE ---
table2_df <- format_perf_table(lstm_spat, "LSTM_SPAT", mlp_spat, "MLP_SPAT")

# --- TABLE 3: OUT-OF-SAMPLE TEMPORAL EXTRAPOLATION PERFORMANCE ---
table3_df <- format_perf_table(lstm_time, "LSTM_TIME", mlp_time, "MLP_TIME")

# --- TABLE 4: GLOBAL FEATURE IMPORTANCE (COMPREHENSIVE SCENARIO) ---
format_shap_col <- function(summary_obj, col_name) {
  summary_obj$final_shap %>%
    filter(Scenario == "Comprehensive") %>%
    transmute(
      Feature   = Feature,
      !!col_name := sprintf("%.4f (±%.4f)", SHAP_Mean, SHAP_CI)
    )
}

feat_order <- mlp_spat$final_shap %>%
  filter(Scenario == "Comprehensive") %>%
  arrange(desc(SHAP_Mean)) %>%
  pull(Feature)

table4_df <- tibble(Feature = feat_order) %>%
  left_join(format_shap_col(mlp_spat,  "MLP_SPAT"),  by = "Feature") %>%
  left_join(format_shap_col(lstm_spat, "LSTM_SPAT"), by = "Feature") %>%
  left_join(format_shap_col(mlp_time,  "MLP_TIME"),  by = "Feature") %>%
  left_join(format_shap_col(lstm_time, "LSTM_TIME"), by = "Feature")

cat("
==================================================================
")
cat("TABLE 2: SPATIAL EXTRAPOLATION PERFORMANCE (SECTION 3.1)
")
cat("==================================================================
")
print(as_tibble(table2_df), width = Inf)

cat("
==================================================================
")
cat("TABLE 3: OUT-OF-SAMPLE TEMPORAL EXTRAPOLATION PERFORMANCE (SECTION 3.2)
")
cat("==================================================================
")
print(as_tibble(table3_df), width = Inf)

cat("
==================================================================
")
cat("TABLE 4: GLOBAL FEATURE IMPORTANCE - SHAP (SECTION 3.3)
")
cat("==================================================================
")
print(as_tibble(table4_df), width = Inf)

write.csv(table2_df, file.path(tab_dir, "Table_2_Spatial_Performance.csv"), row.names = FALSE)
write.csv(table3_df, file.path(tab_dir, "Table_3_Temporal_Performance.csv"), row.names = FALSE)
write.csv(table4_df, file.path(tab_dir, "Table_4_SHAP_Feature_Importance.csv"), row.names = FALSE)

if (requireNamespace("gt", quietly = TRUE)) {
  tryCatch({
    gt::gtsave(
      table2_df %>% gt::gt(groupname_col = "Architecture") %>%
        gt::tab_header(
          title    = "Table 2: Spatial Extrapolation Performance",
          subtitle = "10-Fold Spatial Block Cross-Validation (Means ± 95% CI)"
        ),
      file.path(tab_dir, "Table_2_Spatial_Performance.docx")
    )
    gt::gtsave(
      table3_df %>% gt::gt(groupname_col = "Architecture") %>%
        gt::tab_header(
          title    = "Table 3: Out-of-Sample Temporal Extrapolation Performance",
          subtitle = "30-Year Rolling-Origin Evaluation (Means ± 95% CI across 6 unseen target pentads)"
        ),
      file.path(tab_dir, "Table_3_Temporal_Performance.docx")
    )
    gt::gtsave(
      table4_df %>% gt::gt() %>%
        gt::tab_header(
          title    = "Table 4: Global Feature Importance (Comprehensive Scenario)",
          subtitle = "Mean Absolute SHAP Value (± 95% CI) in continuous TTI units"
        ),
      file.path(tab_dir, "Table_4_SHAP_Feature_Importance.docx")
    )
  }, error = function(e) {
    message("Note: Could not write .docx (check if file is open in Word): ", e$message)
  })
}

cat("
All manuscript tables (Tables 2, 3, and 4) successfully saved to: ", tab_dir, "
", sep = "")
