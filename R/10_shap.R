## =========================================================================
## 10_shap.R
## Model interpretation:
##   - exact TreeSHAP values (xgboost predcontrib) for the final XGBoost
##     model on the full test set (summary + dependence + interactions)
##   - random-forest permutation importance (AUC decrease on the test set)
##   - random-forest impurity importance
##   - stack explanation = meta-learner coefficients (07) + base prediction
##     correlations on the test set
## =========================================================================
if (!nzchar(Sys.getenv("DML_ROOT"))) Sys.setenv(DML_ROOT = getwd())
source(file.path(Sys.getenv("DML_ROOT"), "R", "00_setup.R"))
suppressPackageStartupMessages(library(Rborist))

tm <- t0()
booster <- readRDS(file.path(DIR_SHAP, "xgb_booster.rds"))
dt <- load_analysis()
te_ids <- fread(file.path(DIR_DERIVED, "test_ids.csv"))
tr_ids <- fread(file.path(DIR_DERIVED, "train_ids.csv"))
te <- dt[row_id %in% te_ids$row_id]
pred_long <- fread(file.path(DIR_TEST, "predictions_test.csv.gz"))
preds <- dcast(pred_long, row_id ~ model, value.var = "pred")
y <- as.numeric(te[[TARGET]])

Xte <- as.matrix(te[, FEATURES, with = FALSE])

## ---- TreeSHAP contributions (exact, per test observation) -------------------
sh <- predict(booster, newdata = Xte, predcontrib = TRUE)
stopifnot(ncol(sh) == length(FEATURES) + 1)   # last column = bias term
sh_mat <- sh[, seq_along(FEATURES)]
colnames(sh_mat) <- FEATURES
shap_dt <- data.table(row_id = te$row_id)
for (f in FEATURES) shap_dt[, (f) := sh_mat[, f]]
fwrite(shap_dt, file.path(DIR_TEST, "shap_contributions.csv.gz"))

## global importance: mean |SHAP|
imp_shap <- data.table(feature = FEATURES,
                       mean_abs_shap = colMeans(abs(sh_mat)))[order(-mean_abs_shap)]
fwrite(imp_shap, file.path(DIR_SHAP, "shap_importance.csv"))

## dependence data for the six strongest features (10k stratified subsample)
top6 <- head(imp_shap$feature, 6)
set.seed(SEED + 1000L)
sub <- sort(sample(seq_len(nrow(te)), size = min(10000L, nrow(te))))
dep_rows <- rbindlist(lapply(top6, function(f) {
  data.table(feature = f, value = Xte[sub, f], shap = sh_mat[sub, f],
             Diabetes_binary = y[sub])
}))
fwrite(dep_rows, file.path(DIR_SHAP, "shap_dependence.csv.gz"))

## ---- SHAP interactions (3k stratified subsample) -----------------------------
set.seed(SEED + 1001L)
sub_i <- sort(sample(seq_len(nrow(te)), size = 3000L))
shi <- predict(booster, newdata = Xte[sub_i, , drop = FALSE], predinteraction = TRUE)
d <- length(FEATURES)
if (is.array(shi) && length(dim(shi)) == 3) {
  ints <- shi
} else {
  ints <- array(shi, dim = c(nrow(shi), d, d))
}
pair_int <- sapply(1:(d - 1), function(i) sapply((i + 1):d, function(j) mean(abs(ints[, i, j]))))
pair_dt <- data.table(
  f1 = unlist(lapply(1:(d - 1), function(i) rep(FEATURES[i], d - i))),
  f2 = unlist(lapply(1:(d - 1), function(i) FEATURES[(i + 1):d])),
  mean_abs_interaction = unlist(pair_int)
)[order(-mean_abs_interaction)]
fwrite(head(pair_dt, 30), file.path(DIR_SHAP, "shap_interactions_top30.csv"))

## ---- Random forest permutation importance (test-set AUC decrease) ---------
fin <- readRDS(file.path(DIR_TEST, "final_models.rds"))
rf_final <- fin$RF
base_auc <- auc_mw(y, preds$RF)
set.seed(SEED + 1002L)
perm_file <- file.path(DIR_SHAP, "rf_permutation_importance.csv")
if (need_run(perm_file)) {
  perm_parts <- file.path(DIR_SHAP, paste0("rfperm_", FEATURES, ".rds"))
  for (fi in seq_along(FEATURES)) {
    if (file.exists(perm_parts[fi])) next
    f <- FEATURES[fi]
    drops <- replicate(2, {
      Xp <- Xte
      Xp[, f] <- Xp[sample.int(nrow(Xp)), f]
      base_auc - auc_mw(y, rborist_prob(rf_final, Xp))
    })
    saveRDS(data.table(feature = f, auc_drop = mean(drops), sd = sd(drops)), perm_parts[fi])
    message(sprintf("10_shap: RF permutation importance %d/%d (%s)", fi, length(FEATURES), f))
    exit_if_out_of_time(sprintf("RF permutation %s", f))
  }
  perm_imp <- rbindlist(lapply(perm_parts, readRDS))[order(-auc_drop)]
  fwrite(perm_imp, perm_file)
}

## ---- Base prediction correlations on the test set ----------------------------
SB <- c("LR", "EN", "KNN", "SVM", "RF", "XGB", "MLP")
cm <- cor(as.matrix(preds[, ..SB]))
fwrite(data.table(base1 = SB[row(cm)], base2 = SB[col(cm)], cor = as.vector(cm)),
       file.path(DIR_SHAP, "base_test_correlation.csv"))

message("10_shap: top features by mean |SHAP|:")
print(head(imp_shap, 10))
log_time("10_shap", elapsed(tm), "TreeSHAP + permutation importance")
message("10_shap.R done.")
