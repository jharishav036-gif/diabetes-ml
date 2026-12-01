## =========================================================================
## 05_tune_rf_mlp_xgb.R
## Hyperparameter tuning for the three heavyweight learners:
##   RF  - random forest (Rborist): mtry x min_n, RF_TREES_TUNE trees,
##         hand-rolled loop over the saved tuning folds (checkpoint per combo)
##   MLP - single-hidden-layer neural network (nnet): units x weight decay,
##         chunked grid search via tune_grid (checkpoint per chunk)
##   XGB - gradient boosting (xgboost): 7 hyperparameters, Latin hypercube,
##         chunked grid search via tune_grid (checkpoint per chunk)
## Selection by mean ROC AUC on the identical 5-fold tuning splits.
## =========================================================================
if (!nzchar(Sys.getenv("DML_ROOT"))) Sys.setenv(DML_ROOT = getwd())
source(file.path(Sys.getenv("DML_ROOT"), "R", "00_setup.R"))

suppressPackageStartupMessages({
  library(tidymodels)
  library(Rborist)
})
tidymodels_prefer()

run_tune <- function(wf, rset, grid, seed) {
  set.seed(seed)
  tune_grid(wf, resamples = rset, grid = grid,
            metrics = metric_set(roc_auc, pr_auc),
            control = control_grid(verbose = FALSE))
}

tm <- t0()
dt     <- load_analysis()
tr_ids <- fread(file.path(DIR_DERIVED, "train_ids.csv"))
tune_f <- fread(file.path(DIR_DERIVED, "tuning_folds.csv"))
tr     <- merge(dt[row_id %in% tr_ids$row_id], tune_f, by = "row_id")

X <- as.matrix(tr[, FEATURES, with = FALSE])
y <- as.numeric(tr[[TARGET]])
fn <- tr$fold
tr_model <- data.frame(y = y_factor(y), tr[, FEATURES, with = FALSE])

splits <- lapply(seq_len(N_FOLD_TUNE), function(k) {
  idx <- which(tr$fold == k)
  rsample::make_splits(list(analysis = setdiff(seq_len(nrow(tr)), idx),
                            assessment = idx), data = tr_model)
})
rset_tune <- rsample::manual_rset(splits, ids = paste0("Fold", seq_len(N_FOLD_TUNE)))

append_best <- function(model, param, value, auc) {
  fwrite(data.table(model = model, param = param, value = value, auc = auc),
         file.path(DIR_TUNING, "best_params.csv"), append = TRUE)
}

## ---- Random forest (Rborist): custom loop, checkpoint per combination ------
out_rf <- file.path(DIR_TUNING, "tuning_candidates_RF.csv")
if (need_run(out_rf)) {
  rf_grid <- tidyr::crossing(mtry = c(3L, 6L, 9L, 12L), min_n = c(1L, 10L))
  ## per-(combo x fold) checkpoints: fine-grained resume under TIME_LIMIT
  part_files <- unlist(lapply(seq_len(nrow(rf_grid)), function(i) {
    g <- rf_grid[i, ]
    file.path(DIR_TUNING, sprintf("rf_mtry%d_minn%d.rds", g$mtry, g$min_n))
  }))
  for (i in seq_len(nrow(rf_grid))) {
    g <- rf_grid[i, ]
    fold_files <- file.path(DIR_TUNING,
      sprintf("rf_mtry%d_minn%d_fold%d.rds", g$mtry, g$min_n, sort(unique(fn))))
    for (k in sort(unique(fn))) {
      if (file.exists(fold_files[k])) next
      va <- which(fn == k); an <- which(fn != k)
      set.seed(SEED + 500L + i * 10L + k)
      m <- rborist_fit(X[an, , drop = FALSE], y[an], mtry = g$mtry,
                       min_n = g$min_n, n_tree = RF_TREES_TUNE)
      p <- rborist_prob(m, X[va, , drop = FALSE])
      saveRDS(data.table(fold = k, mtry = g$mtry, min_n = g$min_n,
                         auc = auc_mw(y[va], p), ap = avg_precision(y[va], p),
                         brier = brier_score(y[va], p)), fold_files[k])
      message(sprintf("05_tune RF: mtry=%d min_n=%d fold %d (%.0fs)",
                      g$mtry, g$min_n, k, elapsed(tm)))
      exit_if_out_of_time(sprintf("RF tuning combo %d fold %d", i, k))
    }
    saveRDS(rbindlist(lapply(fold_files, readRDS)), part_files[i])
  }
  per_fold <- rbindlist(lapply(part_files, readRDS))
  agg <- per_fold[, .(mean_auc = mean(auc), sd_auc = sd(auc), mean_ap = mean(ap),
                      mean_brier = mean(brier)),
                  by = .(mtry, min_n)][order(-mean_auc)]
  fwrite(agg, out_rf)
  fwrite(per_fold, file.path(DIR_TUNING, "tuning_folds_RF.csv"))
  best_rf <- list(mtry = agg[1, mtry], min_n = agg[1, min_n])
  append_best("RF", "mtry; min_n", sprintf("%d; %d", best_rf$mtry, best_rf$min_n),
              agg[1, mean_auc])
  saveRDS(best_rf, file.path(DIR_TUNING, "best_RF.rds"))
  message(sprintf("05_tune: RF best mtry = %d, min_n = %d (AUC %.4f)",
                  best_rf$mtry, best_rf$min_n, agg[1, mean_auc]))
}

## ---- Neural network (nnet): chunked grid search -----------------------------
out_mlp <- file.path(DIR_TUNING, "tuning_candidates_MLP.csv")
if (need_run(out_mlp)) {
  rec_mlp <- recipe(y ~ ., data = tr_model) %>% step_normalize(all_numeric_predictors())
  spec_mlp <- mlp(hidden_units = tune(), penalty = tune(), epochs = 200,
                 activation = "logistic") %>%
    set_engine("nnet", trace = FALSE) %>% set_mode("classification")
  wf_mlp <- workflow() %>% add_recipe(rec_mlp) %>% add_model(spec_mlp)
  grid_mlp <- tidyr::crossing(hidden_units = c(3L, 5L, 8L),
                              penalty = c(1e-4, 1e-3, 1e-2))
  chunks <- split(grid_mlp, ceiling(seq_len(nrow(grid_mlp)) / 2))
  for (i in seq_along(chunks)) {
    f <- file.path(DIR_TUNING, sprintf("mlp_chunk%d.rds", i))
    if (file.exists(f)) next
    res <- suppressWarnings(run_tune(wf_mlp, rset_tune, as.data.frame(chunks[[i]]),
                                     seed = SEED + 512L + i))
    cand <- as.data.table(collect_metrics(res, summarize = TRUE))
    saveRDS(cand, f)
    message(sprintf("05_tune MLP: chunk %d/%d done (%.0fs)", i, length(chunks), elapsed(tm)))
    exit_if_out_of_time(sprintf("MLP tuning chunk %d", i))
  }
  cand_mlp <- rbindlist(lapply(file.path(DIR_TUNING,
    sprintf("mlp_chunk%d.rds", seq_along(chunks))), readRDS))
  fwrite(cand_mlp, out_mlp)
  b <- cand_mlp[.metric == "roc_auc"][order(-mean)][1]
  best_mlp <- list(hidden_units = b$hidden_units, penalty = b$penalty)
  append_best("MLP", "units; decay",
              sprintf("%d; %.0e", best_mlp$hidden_units, best_mlp$penalty), b$mean)
  saveRDS(best_mlp, file.path(DIR_TUNING, "best_MLP.rds"))
  message(sprintf("05_tune: MLP best units = %d, decay = %.0e (AUC %.4f)",
                  best_mlp$hidden_units, best_mlp$penalty, b$mean))
}

## ---- XGBoost: chunked Latin-hypercube grid search ----------------------------
out_xgb <- file.path(DIR_TUNING, "tuning_candidates_XGB.csv")
if (need_run(out_xgb)) {
  spec_xgb <- boost_tree(trees = tune(), tree_depth = tune(), learn_rate = tune(),
                         loss_reduction = tune(), min_n = tune(),
                         sample_size = tune(), mtry = tune()) %>%
    set_engine("xgboost", nthread = THREADS) %>% set_mode("classification")
  wf_xgb <- workflow() %>% add_recipe(recipe(y ~ ., data = tr_model)) %>% add_model(spec_xgb)
  ## engine-aware parameter set: sample_size is already a proportion [0.5, 1]
  ## for the xgboost engine and must not be overridden
  params_xgb <- extract_parameter_set_dials(spec_xgb) %>%
    update(trees = trees(range = c(200L, 700L)),
           tree_depth = tree_depth(range = c(3L, 7L)),
           learn_rate = learn_rate(range = c(-2, -1)),
           min_n = min_n(range = c(1L, 20L)),
           loss_reduction = loss_reduction(range = c(-10, 1.5)),
           mtry = mtry(range = c(5L, 21L)))
  set.seed(SEED + 523L)
  grid_xgb <- grid_latin_hypercube(params_xgb, size = 20)
  chunks <- split(grid_xgb, ceiling(seq_len(nrow(grid_xgb)) / 5))
  for (i in seq_along(chunks)) {
    f <- file.path(DIR_TUNING, sprintf("xgb_chunk%d.rds", i))
    if (file.exists(f)) next
    res <- run_tune(wf_xgb, rset_tune, as.data.frame(chunks[[i]]),
                    seed = SEED + 524L + i)
    cand <- as.data.table(collect_metrics(res, summarize = TRUE))
    saveRDS(cand, f)
    message(sprintf("05_tune XGB: chunk %d/%d done (%.0fs)", i, length(chunks), elapsed(tm)))
    exit_if_out_of_time(sprintf("XGB tuning chunk %d", i))
  }
  cand_xgb <- rbindlist(lapply(file.path(DIR_TUNING,
    sprintf("xgb_chunk%d.rds", seq_along(chunks))), readRDS))
  fwrite(cand_xgb, out_xgb)
  b <- cand_xgb[.metric == "roc_auc"][order(-mean)][1]
  best_xgb <- list(trees = b$trees, tree_depth = b$tree_depth,
                   learn_rate = b$learn_rate, loss_reduction = b$loss_reduction,
                   min_n = b$min_n, sample_size = b$sample_size, mtry = b$mtry)
  append_best("XGB", "trees; depth; lr; min_n; gamma; subsample; mtry",
              sprintf("%d; %d; %.3f; %d; %.3f; %.2f; %d",
                      best_xgb$trees, best_xgb$tree_depth, best_xgb$learn_rate,
                      best_xgb$min_n, best_xgb$loss_reduction,
                      best_xgb$sample_size, best_xgb$mtry), b$mean)
  saveRDS(best_xgb, file.path(DIR_TUNING, "best_XGB.rds"))
  message(sprintf("05_tune: XGB best: trees=%d depth=%d lr=%.3f min_n=%d gamma=%.3f subsample=%.2f mtry=%d (AUC %.4f)",
                  best_xgb$trees, best_xgb$tree_depth, best_xgb$learn_rate,
                  best_xgb$min_n, best_xgb$loss_reduction, best_xgb$sample_size,
                  best_xgb$mtry, b$mean))
}
log_time("05_tune_rf_mlp_xgb", elapsed(tm), "RF + MLP + XGB tuning")
message("05_tune_rf_mlp_xgb.R done.")
