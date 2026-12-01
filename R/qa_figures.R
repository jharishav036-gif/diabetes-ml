## Quick-look QA figures (publication figures are produced separately).
## Generates four diagnostic plots into figures/ from the result tables.
if (!nzchar(Sys.getenv("DML_ROOT"))) Sys.setenv(DML_ROOT = getwd())
source(file.path(Sys.getenv("DML_ROOT"), "R", "00_setup.R"))
suppressPackageStartupMessages({
  library(ggplot2)
  library(data.table)
})

## 1. ROC curves (top models)
roc <- fread(file.path(DIR_TEST, "roc_curves.csv.gz"))
sel <- c("XGB", "STACKp", "STACK", "MEAN3", "LR", "RF", "KNN")
p1 <- ggplot(roc[model %in% sel],
             aes(1 - specificity, sensitivity, colour = model)) +
  geom_line(linewidth = 0.6) +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed", colour = "grey60") +
  scale_colour_brewer(palette = "Set1") +
  coord_equal() +
  labs(title = "Test-set ROC curves (n = 76,105)",
       x = "1 - Specificity", y = "Sensitivity", colour = NULL) +
  theme_minimal(base_size = 11)
ggsave(file.path(DIR_FIG, "qa_roc_curves.png"), p1, width = 6, height = 5, dpi = 150)

## 2. Calibration (deciles + loess for key models)
bins <- fread(file.path(DIR_TEST, "calibration_bins.csv"))
los <- fread(file.path(DIR_TEST, "calibration_loess.csv"))
p2 <- ggplot(bins[model %in% c("STACK", "STACKp", "XGB", "MLP")],
             aes(mean_pred, obs_rate, colour = model)) +
  geom_point(size = 1.8) +
  geom_line(data = los[model %in% c("STACK", "STACKp", "XGB", "MLP")],
            aes(pred, smooth, colour = model), linewidth = 0.6, na.rm = TRUE) +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed", colour = "grey60") +
  scale_colour_brewer(palette = "Set1") +
  labs(title = "Calibration on the test set (deciles and loess)",
       x = "Predicted probability", y = "Observed rate", colour = NULL) +
  theme_minimal(base_size = 11)
ggsave(file.path(DIR_FIG, "qa_calibration.png"), p2, width = 6, height = 5, dpi = 150)

## 3. SHAP global importance (bar)
imp <- fread(file.path(DIR_SHAP, "shap_importance.csv"))
imp[, feature := factor(feature, levels = rev(feature))]
p3 <- ggplot(head(imp, 12), aes(mean_abs_shap, feature)) +
  geom_col(fill = "#2166AC") +
  labs(title = "XGBoost TreeSHAP global importance (test set)",
       x = "Mean |SHAP value|", y = NULL) +
  theme_minimal(base_size = 11)
ggsave(file.path(DIR_FIG, "qa_shap_importance.png"), p3, width = 6.5, height = 5, dpi = 150)

## 4. Decision curves
dca <- fread(file.path(DIR_TEST, "dca.csv"))
p4 <- ggplot(dca[model %in% c("STACK", "STACKp", "XGB", "LR", "Treat all")],
             aes(threshold, net_benefit, colour = model)) +
  geom_line(linewidth = 0.6) +
  geom_hline(yintercept = 0, linetype = "dashed", colour = "grey50") +
  scale_colour_brewer(palette = "Set1") +
  coord_cartesian(xlim = c(0.02, 0.45), ylim = c(-0.05, 0.16)) +
  labs(title = "Decision curve analysis (test set)",
       x = "Threshold probability", y = "Net benefit", colour = NULL) +
  theme_minimal(base_size = 11)
ggsave(file.path(DIR_FIG, "qa_dca.png"), p4, width = 6.5, height = 5, dpi = 150)

message("QA figures written to figures/.")
