## =========================================================================
## 03_tune_glmnet_cart.R
## Hyperparameter tuning (cheap models): elastic-net logistic regression and
## the classification tree. Tuning uses the saved 5-fold stratified splits,
## races candidates with ANOVA screening when `finetune` is available, and
## selects by mean ROC AUC. All candidates are archived.
## =========================================================================
if (!nzchar(Sys.getenv("DML_ROOT"))) Sys.setenv(DML_ROOT = getwd())
source(file.path(Sys.getenv("DML_ROOT"), "R", "00_setup.R"))

suppressPackageStartupMessages({
  library(tidymodels)
})
tidymodels_prefer()

## Sequential grid search (fully deterministic; heavy engines keep 2 threads).
## Note: finetune's ANOVA racing is incompatible with tune >= 2.1's control
## API, so plain grid search is used - grids here are modest in size.
run_tune <- function(wf, rset, grid, seed) {
  set.seed(seed)
  tune_grid(wf, resamples = rset, grid = grid,
            metrics = metric_set(roc_auc, pr_auc),
            control = control_grid(verbose = FALSE))
}

tm <- t0()
BEST_FILE <- file.path(DIR_TUNING, "best_params.csv")

dt        <- load_analysis()
tr_ids    <- fread(file.path(DIR_DERIVED, "train_ids.csv"))
tune_f    <- fread(file.path(DIR_DERIVED, "tuning_folds.csv"))
tr        <- merge(dt[row_id %in% tr_ids$row_id], tune_f, by = "row_id")

## Modelling frame: factor outcome + predictors (row_id excluded)
tr_model <- data.frame(y = y_factor(tr[[TARGET]]), tr[, FEATURES, with = FALSE])

## Build the rset from the SAVED tuning folds (identical for every model)
splits <- lapply(seq_len(N_FOLD_TUNE), function(k) {
  idx <- which(tr$fold == k)
  rsample::make_splits(list(analysis = setdiff(seq_len(nrow(tr)), idx),
                            assessment = idx), data = tr_model)
})
rset_tune <- rsample::manual_rset(splits, ids = paste0("Fold", seq_len(N_FOLD_TUNE)))

best_rows <- list()

## ---- Elastic-net logistic regression (chunked grid, checkpointed) --------
out_en <- file.path(DIR_TUNING, "tuning_candidates_EN.csv")
if (need_run(out_en)) {
  rec_en <- recipe(y ~ ., data = tr_model) %>%
    step_normalize(all_numeric_predictors())
  spec_en <- logistic_reg(penalty = tune(), mixture = tune()) %>% set_engine("glmnet")
  wf_en <- workflow() %>% add_recipe(rec_en) %>% add_model(spec_en)
  grid_en <- tidyr::crossing(penalty = 10^seq(-6, -0.5, length.out = 8),
                             mixture = c(0, 0.25, 0.5, 0.75, 1))
  chunks <- split(grid_en, ceiling(seq_len(nrow(grid_en)) / 10))
  for (i in seq_along(chunks)) {
    f <- file.path(DIR_TUNING, sprintf("en_chunk%d.rds", i))
    if (file.exists(f)) next
    res_i <- run_tune(wf_en, rset_tune, as.data.frame(chunks[[i]]), seed = SEED + 301L + i)
    saveRDS(as.data.table(collect_metrics(res_i, summarize = TRUE)), f)
    message(sprintf("03_tune EN: chunk %d/%d done", i, length(chunks)))
    exit_if_out_of_time(sprintf("EN tuning chunk %d", i))
  }
  cand_en <- rbindlist(lapply(file.path(DIR_TUNING,
    sprintf("en_chunk%d.rds", seq_along(chunks))), readRDS))
  fwrite(cand_en, out_en)
  b <- cand_en[.metric == "roc_auc"][order(-mean)][1]
  best_en <- list(penalty = b$penalty, mixture = b$mixture)
  best_rows$EN <- data.table(model = "EN", param = "penalty; mixture",
                             value = sprintf("%.6g; %.2f", best_en$penalty, best_en$mixture),
                             auc = b$mean)
  fwrite(best_rows$EN, BEST_FILE, append = file.exists(BEST_FILE))
  message(sprintf("03_tune: EN best penalty = %.6g, mixture = %.2f (AUC %.4f)",
                  best_en$penalty, best_en$mixture, b$mean))
  saveRDS(best_en, file.path(DIR_TUNING, "best_EN.rds"))
}

## ---- Classification tree (CART) ------------------------------------------
out_cart <- file.path(DIR_TUNING, "tuning_candidates_CART.csv")
if (need_run(out_cart)) {
  rec_cart <- recipe(y ~ ., data = tr_model)
  spec_cart <- decision_tree(cost_complexity = tune(), tree_depth = tune(),
                             min_n = tune()) %>% set_engine("rpart") %>%
    set_mode("classification")
  wf_cart <- workflow() %>% add_recipe(rec_cart) %>% add_model(spec_cart)
  grid_cart <- tidyr::crossing(cost_complexity = c(1e-4, 1e-3, 1e-2),
                               tree_depth = c(6, 10, 16),
                               min_n = c(10, 30))
  chunks <- split(grid_cart, ceiling(seq_len(nrow(grid_cart)) / 9))
  cand_cart_list <- list()
  for (i in seq_along(chunks)) {
    f <- file.path(DIR_TUNING, sprintf("cart_chunk%d.rds", i))
    if (file.exists(f)) { cand_cart_list[[i]] <- readRDS(f); next }
    res_i <- run_tune(wf_cart, rset_tune, as.data.frame(chunks[[i]]), seed = SEED + 302L + i)
    cand_i <- as.data.table(collect_metrics(res_i, summarize = TRUE))
    saveRDS(cand_i, f)
    cand_cart_list[[i]] <- cand_i
    message(sprintf("03_tune CART: chunk %d/%d done", i, length(chunks)))
    exit_if_out_of_time(sprintf("CART tuning chunk %d", i))
  }
  cand_cart <- rbindlist(cand_cart_list)
  fwrite(cand_cart, out_cart)
  b <- cand_cart[.metric == "roc_auc"][order(-mean)][1]
  best_cart <- list(cost_complexity = b$cost_complexity, tree_depth = b$tree_depth,
                    min_n = b$min_n)
  best_rows$CART <- data.table(model = "CART",
                               param = "cp; depth; min_n",
                               value = sprintf("%.6g; %d; %d", best_cart$cost_complexity,
                                               best_cart$tree_depth, best_cart$min_n),
                               auc = b$mean)
  fwrite(best_rows$CART, BEST_FILE, append = file.exists(BEST_FILE))
  message(sprintf("03_tune: CART best cp = %.6g, depth = %d, min_n = %d (AUC %.4f)",
                  best_cart$cost_complexity, best_cart$tree_depth, best_cart$min_n,
                  b$mean))
  saveRDS(best_cart, file.path(DIR_TUNING, "best_CART.rds"))
}

if (length(best_rows) > 0) {
  fwrite(rbindlist(best_rows), BEST_FILE, append = file.exists(BEST_FILE))
}
log_time("03_tune_glmnet_cart", elapsed(tm), "EN + CART tuning")
message("03_tune_glmnet_cart.R done.")
