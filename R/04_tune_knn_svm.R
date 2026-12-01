## =========================================================================
## 04_tune_knn_svm.R
## Hyperparameter tuning for the two hand-rolled learners:
##   kNN  (FNN kd-tree search; standardized features; uniform neighbour
##         voting; one neighbour search per fold serves every candidate k;
##         neighbour library capped at KNN_LIB_N stratified rows)
##   SVM  (LiblineaR L2-regularized L2-loss SVC, primal; cost selected on
##         the AUC of decision values, invariant to the monotone Platt
##         transform applied later for probability outputs)
## Checkpointed per fold (TIME_LIMIT-aware).
## =========================================================================
if (!nzchar(Sys.getenv("DML_ROOT"))) Sys.setenv(DML_ROOT = getwd())
source(file.path(Sys.getenv("DML_ROOT"), "R", "00_setup.R"))
suppressPackageStartupMessages(library(FNN))

tm <- t0()
dt     <- load_analysis()
tr_ids <- fread(file.path(DIR_DERIVED, "train_ids.csv"))
tune_f <- fread(file.path(DIR_DERIVED, "tuning_folds.csv"))
tr     <- merge(dt[row_id %in% tr_ids$row_id], tune_f, by = "row_id")

X  <- as.matrix(tr[, FEATURES, with = FALSE])
y  <- as.numeric(tr[[TARGET]])
fn <- tr$fold

## ---------------------------------------------------------------------------
## kNN: one kd-tree query per fold at k = max(KNN_KS); every candidate k is a
## prefix average of the same sorted neighbour list. Checkpoint per fold.
## ---------------------------------------------------------------------------
out_knn <- file.path(DIR_TUNING, "tuning_candidates_KNN.csv")
if (need_run(out_knn)) {
  kmax <- max(KNN_KS)
  knn_parts <- file.path(DIR_TUNING, sprintf("knn_fold%d.rds", sort(unique(fn))))
  for (k in sort(unique(fn))) {
    if (file.exists(knn_parts[k])) next
    va <- which(fn == k); an <- which(fn != k)
    lib <- knn_fit_lib(X[an, , drop = FALSE], y[an],
                       seed = SEED + 400L + k * 10L)
    pk <- knn_predict_probs(lib, X[va, , drop = FALSE], KNN_KS)
    res <- data.table(fold = k, k = KNN_KS,
                      auc = apply(pk, 2, function(p) auc_mw(y[va], p)),
                      ap = apply(pk, 2, function(p) avg_precision(y[va], p)),
                      brier = apply(pk, 2, function(p) brier_score(y[va], p)))
    saveRDS(res, knn_parts[k])
    message(sprintf("04_tune KNN: fold %d done (%.0fs)", k, elapsed(tm)))
    exit_if_out_of_time(sprintf("KNN tuning fold %d", k))
  }
  per_fold <- rbindlist(lapply(knn_parts, readRDS))
  agg <- per_fold[, .(mean_auc = mean(auc), sd_auc = sd(auc), mean_ap = mean(ap),
                      mean_brier = mean(brier)), by = k][order(-mean_auc)]
  fwrite(agg, out_knn)
  best_k <- as.integer(agg[1, k])
  fwrite(data.table(model = "KNN", param = "k", value = best_k, auc = agg[1, mean_auc]),
         file.path(DIR_TUNING, "best_params.csv"), append = TRUE)
  saveRDS(list(best_k = best_k), file.path(DIR_TUNING, "best_KNN.rds"))
  message(sprintf("04_tune: KNN best k = %d (AUC %.4f)", best_k, agg[1, mean_auc]))
}

## ---------------------------------------------------------------------------
## SVM: cost tuning on decision-value AUC (monotone-invariant to Platt).
## Checkpoint per fold.
## ---------------------------------------------------------------------------
out_svm <- file.path(DIR_TUNING, "tuning_candidates_SVM.csv")
if (need_run(out_svm)) {
  svm_parts <- file.path(DIR_TUNING, sprintf("svm_fold%d.rds", sort(unique(fn))))
  for (k in sort(unique(fn))) {
    if (file.exists(svm_parts[k])) next
    va <- which(fn == k); an <- which(fn != k)
    mu <- colMeans(X[an, , drop = FALSE]); sdd <- apply(X[an, , drop = FALSE], 2, sd)
    sdd[sdd == 0] <- 1
    Xan <- scale_with(X[an, , drop = FALSE], mu, sdd)
    Xva <- scale_with(X[va, , drop = FALSE], mu, sdd)
    res <- rbindlist(lapply(SVM_COSTS, function(cc) {
      m <- LiblineaR::LiblineaR(data = Xan,
                                target = factor(y[an], levels = c(0, 1)),
                                type = SVM_TYPE, cost = cc, bias = TRUE, verbose = 0)
      pv <- predict(m, Xva, decisionValues = TRUE)
      dv <- svm_decision_values(pv)
      data.table(fold = k, cost = cc, auc = auc_mw(y[va], dv),
                 ap = avg_precision(y[va], dv))
    }))
    saveRDS(res, svm_parts[k])
    message(sprintf("04_tune SVM: fold %d done (%.0fs)", k, elapsed(tm)))
    exit_if_out_of_time(sprintf("SVM tuning fold %d", k))
  }
  per_fold <- rbindlist(lapply(svm_parts, readRDS))
  agg <- per_fold[, .(mean_auc = mean(auc), sd_auc = sd(auc), mean_ap = mean(ap)),
                  by = cost][order(-mean_auc)]
  fwrite(agg, out_svm)
  best_cost <- agg[1, cost]
  fwrite(data.table(model = "SVM", param = "cost", value = best_cost, auc = agg[1, mean_auc]),
         file.path(DIR_TUNING, "best_params.csv"), append = TRUE)
  saveRDS(list(best_cost = best_cost), file.path(DIR_TUNING, "best_SVM.rds"))
  message(sprintf("04_tune: SVM best cost = %g (AUC %.4f)", best_cost, agg[1, mean_auc]))
}
log_time("04_tune_knn_svm", elapsed(tm), "KNN + SVM tuning")
message("04_tune_knn_svm.R done.")
