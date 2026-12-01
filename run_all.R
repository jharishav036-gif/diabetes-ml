## =========================================================================
## run_all.R
## Master script: executes the full pipeline in order, one Rscript process
## per stage (clean logs, resume-safe via checkpoint files, FORCE=1 to rerun).
##
## Usage:  Rscript run_all.R            # from the repository root
##         FORCE=1 Rscript run_all.R    # ignore checkpoints and rerun
##
## Approximate runtime on 2 cores: 3-5 hours total (05, 06 and 09 dominate).
## =========================================================================
Sys.setenv(DML_ROOT = getwd())
stages <- c(
  "01_data.R",            # load + verify + audit
  "02_splits.R",          # fixed splits and fold IDs
  "03_tune_glmnet_cart.R",# EN + CART tuning
  "04_tune_knn_svm.R",    # KNN + SVM tuning
  "05_tune_rf_mlp_xgb.R", # RF + MLP + XGB tuning (long)
  "06_cv_comparison.R",   # repeated CV, OOF predictions (long)
  "07_stacking.R",        # hybrid ensemble + thresholds
  "08_final_fit.R",       # final fits + test predictions
  "09_evaluation.R",      # metrics, bootstrap, DeLong, calibration, DCA (long)
  "10_shap.R",            # TreeSHAP + importances
  "11_session.R"          # provenance
)

t_start <- Sys.time()
for (s in stages) {
  cat("\n", strrep("=", 70), "\n  STAGE: ", s, "\n", strrep("=", 70), "\n", sep = "")
  t0 <- Sys.time()
  rc <- system2("Rscript", file.path("R", s))
  if (rc != 0) stop(sprintf("Stage %s failed with exit code %d. Check the log above.", s, rc))
  cat(sprintf("  Stage %s completed in %.1f min.\n", s,
              as.numeric(difftime(Sys.time(), t0, units = "mins"))))
}
cat(sprintf("\nPipeline complete. Total: %.1f hours.\n",
            as.numeric(difftime(Sys.time(), t_start, units = "hours"))))
