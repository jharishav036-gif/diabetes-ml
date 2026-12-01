## =========================================================================
## 07_stacking.R
## Hybrid stacked ensemble construction (Wolpert's stacked generalization):
##   - meta-features: out-of-fold probabilities of the 7 diverse base
##     learners, averaged across the N_REPS CV repeats (no leakage:
##     each training row's meta-features come from folds where it was held out)
##   - meta-learner: logistic regression (STACK); variant also entering the
##     raw predictors (STACKp)
##   - reference ensembles: simple mean of 7, AUC-weighted mean of 7,
##     simple mean of the top-3 base learners
## Also derives the operating thresholds (Youden; >=90% sensitivity) from the
## out-of-fold predictions of every model.
## =========================================================================
if (!nzchar(Sys.getenv("DML_ROOT"))) Sys.setenv(DML_ROOT = getwd())
source(file.path(Sys.getenv("DML_ROOT"), "R", "00_setup.R"))

tm <- t0()
oof_long <- fread(file.path(DIR_CV, "oof_predictions.csv.gz"))
cv_summ  <- fread(file.path(DIR_CV, "cv_summary.csv"))
dt       <- load_analysis()
tr_ids   <- fread(file.path(DIR_DERIVED, "train_ids.csv"))

## ---- Mean OOF probability per (row, model) --------------------------------
oof_mean <- dcast(oof_long, row_id ~ model, value.var = "pred", fun.aggregate = mean)
stopifnot(nrow(oof_mean) == nrow(tr_ids))
meta <- merge(oof_mean, dt[, c("row_id", TARGET, FEATURES), with = FALSE], by = "row_id")
setnames(meta, TARGET, "y")
meta[, y := as.numeric(y)]

## base models in the primary stack (CART is used only in an ablation variant)
SB <- MODELS_STACKED
stopifnot(all(SB %in% names(meta)))

## ---- Meta-learners --------------------------------------------------------
mf <- meta[, ..SB]
colnames(mf) <- paste0("p_", SB)
meta_df <- data.frame(y = meta$y, mf)
meta_glm <- glm(y ~ ., data = meta_df, family = binomial())

raw_cols <- meta[, ..FEATURES]
stackp_df <- data.frame(y = meta$y, mf, raw_cols)
stackp_glm <- suppressWarnings(glm(y ~ ., data = stackp_df, family = binomial()))

## ---- Reference ensembles (no fitting) -------------------------------------
aucs_cv <- setNames(cv_summ$mean_auc, cv_summ$model)
top3    <- names(sort(aucs_cv[SB], decreasing = TRUE))[1:3]
w_raw   <- (aucs_cv[SB] - 0.5); w_raw[w_raw < 0] <- 1e-6
w_norm  <- w_raw / sum(w_raw)
meta[, STACKoof  := as.numeric(predict(meta_glm, newdata = meta_df, type = "response"))]
meta[, STACKp_oof := as.numeric(predict(stackp_glm, newdata = stackp_df, type = "response"))]
meta[, MEAN7 := rowMeans(meta[, ..SB])]
meta[, WMEAN := as.matrix(meta[, ..SB]) %*% w_norm]
meta[, MEAN3 := rowMeans(meta[, ..top3])]

## NOTE: STACKoof/STACKp_oof are in-sample for the meta-learner (meta trained
## on these very OOF features); they are used ONLY to choose operating
## thresholds, never as performance estimates. Performance is judged on the
## untouched test set in 09_evaluation.R.

## ---- Operating thresholds from OOF predictions ----------------------------
## base-learner OOF probabilities (all 8) come from the CV stage; the stack
## and ensemble OOF columns live in the meta table
oof_mean_all <- dcast(oof_long, row_id ~ model, value.var = "pred", fun.aggregate = mean)
oof_thr <- merge(meta[, .(row_id, y, STACKoof, STACKp_oof, MEAN7, WMEAN, MEAN3)],
                 oof_mean_all, by = "row_id")
thr_models <- c(MODELS_BASE, "STACKoof", "STACKp_oof", "MEAN7", "WMEAN", "MEAN3")
thr_rows <- rbindlist(lapply(thr_models, function(m) {
  data.table(model = m,
             thr_youden = youden_threshold(oof_thr$y, oof_thr[[m]]),
             thr_sens90 = threshold_for_sens(oof_thr$y, oof_thr[[m]], target = 0.90))
}))
fwrite(thr_rows, file.path(DIR_STACK, "thresholds_oof.csv"))

## ---- Meta-learner coefficients (explanation of the hybrid) ----------------
sm <- summary(meta_glm)$coefficients
ci <- suppressMessages(confint.default(meta_glm))
coefs <- data.table(
  base_learner = rownames(sm),
  log_odds = sm[, "Estimate"], se = sm[, "Std. Error"],
  or = exp(sm[, "Estimate"]),
  or_low = exp(ci[, 1]), or_high = exp(ci[, 2]),
  p_value = sm[, "Pr(>|z|)"]
)
fwrite(coefs, file.path(DIR_STACK, "meta_coefficients.csv"))

## ---- Base learner agreement (correlation of OOF probabilities) ------------
cm <- cor(as.matrix(meta[, ..SB]))
fwrite(data.table(base1 = SB[row(cm)], base2 = SB[col(cm)], cor = as.vector(cm)),
       file.path(DIR_STACK, "base_oof_correlation.csv"))

## ---- Persist ---------------------------------------------------------------
saveRDS(list(
  stack_bases = SB, top3 = top3, w_norm = w_norm,
  meta_glm = meta_glm, stackp_glm = stackp_glm,
  meta_features = paste0("p_", SB), raw_features = FEATURES
), file.path(DIR_STACK, "stack_objects.rds"))

keep <- c("row_id", "y", SB, "STACKoof", "STACKp_oof", "MEAN7", "WMEAN", "MEAN3")
fwrite(meta[, ..keep], file.path(DIR_STACK, "stack_meta_table.csv.gz"))

message(sprintf("07_stacking: meta-learner built on %d rows x %d base learners; top-3 = %s.",
                nrow(meta), length(SB), paste(top3, collapse = ", ")))
message("Meta-learner coefficients (odds ratios):")
print(coefs[])
log_time("07_stacking", elapsed(tm), "stack construction + thresholds")
message("07_stacking.R done.")
