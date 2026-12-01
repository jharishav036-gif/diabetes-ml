## =========================================================================
## 06_cv_comparison.R
## Model comparison by repeated stratified cross-validation on the training
## set: 10-fold x N_REPS, IDENTICAL folds for every model (loaded from
## data/derived/cv_folds.csv). Checkpointed per fold: with TIME_LIMIT set the
## script saves state and exits with status 42; rerunning continues.
## Produces:
##   - outputs/cv/cv_metrics.csv          per fold-model AUC / AP / Brier
##   - outputs/cv/cv_summary.csv          aggregated comparison table
##   - outputs/cv/oof_predictions.csv.gz  all out-of-fold probabilities
##     (substrate for the stacked ensemble and paired analyses)
## =========================================================================
if (!nzchar(Sys.getenv("DML_ROOT"))) Sys.setenv(DML_ROOT = getwd())
source(file.path(Sys.getenv("DML_ROOT"), "R", "00_setup.R"))

suppressPackageStartupMessages({
  library(tidymodels)
  library(FNN)
  library(Rborist)
})
tidymodels_prefer()

tm_all <- t0()
dt     <- load_analysis()
tr_ids <- fread(file.path(DIR_DERIVED, "train_ids.csv"))
cvf    <- fread(file.path(DIR_DERIVED, "cv_folds.csv"))
dir_parts <- file.path(DIR_CV, "parts")
dir.create(dir_parts, showWarnings = FALSE)

best_EN   <- readRDS(file.path(DIR_TUNING, "best_EN.rds"))
best_CART <- readRDS(file.path(DIR_TUNING, "best_CART.rds"))
best_KNN  <- readRDS(file.path(DIR_TUNING, "best_KNN.rds"))$best_k
best_SVM  <- readRDS(file.path(DIR_TUNING, "best_SVM.rds"))$best_cost
best_RF   <- readRDS(file.path(DIR_TUNING, "best_RF.rds"))
best_MLP  <- readRDS(file.path(DIR_TUNING, "best_MLP.rds"))
best_XGB  <- readRDS(file.path(DIR_TUNING, "best_XGB.rds"))

## ---- Tuned parsnip model specifications -----------------------------------
mk_EN <- function() {
  logistic_reg(penalty = best_EN$penalty, mixture = best_EN$mixture) %>%
    set_engine("glmnet")
}
mk_CART <- function() {
  decision_tree(cost_complexity = best_CART$cost_complexity,
                tree_depth = best_CART$tree_depth, min_n = best_CART$min_n) %>%
    set_engine("rpart") %>% set_mode("classification")
}
mk_MLP <- function() {
  mlp(hidden_units = best_MLP$hidden_units, penalty = best_MLP$penalty,
      epochs = 200, activation = "logistic") %>%
    set_engine("nnet", trace = FALSE) %>% set_mode("classification")
}
mk_XGB <- function() {
  boost_tree(trees = best_XGB$trees, tree_depth = best_XGB$tree_depth,
             learn_rate = best_XGB$learn_rate,
             loss_reduction = best_XGB$loss_reduction,
             min_n = best_XGB$min_n, sample_size = best_XGB$sample_size,
             mtry = best_XGB$mtry) %>%
    set_engine("xgboost", nthread = THREADS) %>% set_mode("classification")
}

## Recipes: identical preprocessing to the tuning stage
rec_norm_t <- data.frame(y = y_factor(rep(0, 1)), dt[1, FEATURES, with = FALSE])
rec_norm <- recipe(y ~ ., data = rec_norm_t) %>% step_normalize(all_numeric_predictors())
rec_raw  <- recipe(y ~ ., data = rec_norm_t)

## ---- SVM with Platt scaling (internal 5-fold OOF decision values) --------
svm_platt_fit <- function(Xtr, ytr, cost, seed) {
  mu <- colMeans(Xtr); sdd <- apply(Xtr, 2, sd); sdd[sdd == 0] <- 1
  Xs <- scale_with(Xtr, mu, sdd)
  fold <- make_folds_stratified(ytr, 5, seed = seed)
  dv_oof <- numeric(nrow(Xs))
  for (f in sort(unique(fold))) {
    tr <- fold != f
    m <- LiblineaR::LiblineaR(data = Xs[tr, , drop = FALSE],
                              target = factor(ytr[tr], levels = c(0, 1)),
                              type = SVM_TYPE, cost = cost, bias = TRUE, verbose = 0)
    pv <- predict(m, Xs[!tr, , drop = FALSE], decisionValues = TRUE)
    dv_oof[!tr] <- svm_decision_values(pv)
  }
  platt <- suppressWarnings(glm(ytr ~ dv_oof, family = binomial()))
  final <- LiblineaR::LiblineaR(data = Xs,
                                target = factor(ytr, levels = c(0, 1)),
                                type = SVM_TYPE, cost = cost, bias = TRUE, verbose = 0)
  list(final = final, platt = platt, mu = mu, sd = sdd)
}
svm_platt_predict <- function(obj, Xnew) {
  Xs <- scale_with(Xnew, obj$mu, obj$sd)
  pv <- predict(obj$final, Xs, decisionValues = TRUE)
  dv <- svm_decision_values(pv)
  as.numeric(predict(obj$platt, newdata = data.frame(dv_oof = dv), type = "response"))
}

## ---- Main loop (checkpoint per rep x fold) ---------------------------------
per_model_time <- setNames(numeric(length(MODELS_BASE)), MODELS_BASE)

for (r in seq_len(N_REPS)) {
  out_rep <- file.path(DIR_CV, sprintf("oof_rep%d.rds", r))
  if (!need_run(out_rep)) {
    message(sprintf("06_cv: repeat %d already complete; skipping.", r)); next
  }
  rep_ids  <- cvf[rep == r, row_id]
  rep_folds <- cvf[rep == r, fold]
  trr <- dt[row_id %in% rep_ids]
  setkey(trr, row_id)
  trr <- trr[J(rep_ids)]
  stopifnot(identical(trr$row_id, rep_ids))
  fold <- rep_folds

  X <- as.matrix(trr[, FEATURES, with = FALSE])
  y <- as.numeric(trr[[TARGET]])
  yf <- y_factor(y)
  tr_model <- data.frame(y = yf, trr[, FEATURES, with = FALSE])
  rownames(tr_model) <- NULL
  message(sprintf("06_cv: repeat %d/%d (%d rows, prevalence %.3f)",
                  r, N_REPS, nrow(trr), mean(y)))

  oof_list <- vector("list", N_FOLD)
  fold_metrics <- list()

  for (k in seq_len(N_FOLD)) {
    part_file <- file.path(dir_parts, sprintf("rep%d_fold%d.rds", r, k))
    if (file.exists(part_file)) {
      part <- readRDS(part_file)
    } else {
      va <- which(fold == k); an <- which(fold != k)
      df_an <- tr_model[an, , drop = FALSE]
      df_va <- tr_model[va, setdiff(names(tr_model), "y"), drop = FALSE]
      Xan <- X[an, , drop = FALSE]; Xva <- X[va, , drop = FALSE]
      yan <- y[an]; yva <- y[va]
      preds <- data.table(row_id = trr$row_id[va])
      t0f <- t0()

      ## LR
      tt <- t0()
      m <- glm(y ~ ., data = df_an, family = binomial())
      preds[, LR := predict(m, df_va, type = "response")]
      per_model_time["LR"] <- per_model_time["LR"] + elapsed(tt)

      ## EN (normalized inputs, as during tuning)
      tt <- t0()
      wf_en <- workflow() %>% add_recipe(rec_norm) %>% add_model(mk_EN())
      fit_en <- fit(wf_en, data = df_an)
      preds[, EN := event_prob(predict(fit_en, df_va, type = "prob"))]
      per_model_time["EN"] <- per_model_time["EN"] + elapsed(tt)

      ## KNN (standardized features, capped neighbour library)
      tt <- t0()
      lib <- knn_fit_lib(Xan, yan, seed = SEED + 750L + r * 100L + k)
      preds[, KNN := as.numeric(knn_predict_probs(lib, Xva, best_KNN))]
      per_model_time["KNN"] <- per_model_time["KNN"] + elapsed(tt)

      ## SVM (with internal Platt scaling)
      tt <- t0()
      svm_obj <- svm_platt_fit(Xan, yan, best_SVM, seed = SEED + 700L + r * 100L + k)
      preds[, SVM := svm_platt_predict(svm_obj, Xva)]
      per_model_time["SVM"] <- per_model_time["SVM"] + elapsed(tt)

      ## CART
      tt <- t0()
      wf_cart <- workflow() %>% add_recipe(rec_raw) %>% add_model(mk_CART())
      fit_cart <- fit(wf_cart, data = df_an)
      preds[, CART := event_prob(predict(fit_cart, df_va, type = "prob"))]
      per_model_time["CART"] <- per_model_time["CART"] + elapsed(tt)

      ## RF (Rborist)
      tt <- t0()
      set.seed(SEED + 800L + r * 100L + k)
      rf_m <- rborist_fit(Xan, yan, mtry = best_RF$mtry, min_n = best_RF$min_n,
                          n_tree = RF_TREES_CV)
      preds[, RF := rborist_prob(rf_m, Xva)]
      per_model_time["RF"] <- per_model_time["RF"] + elapsed(tt)

      ## XGB
      tt <- t0()
      wf_xgb <- workflow() %>% add_recipe(rec_raw) %>% add_model(mk_XGB())
      fit_xgb <- fit(wf_xgb, data = df_an)
      preds[, XGB := event_prob(predict(fit_xgb, df_va, type = "prob"))]
      per_model_time["XGB"] <- per_model_time["XGB"] + elapsed(tt)

      ## MLP (normalized inputs, as during tuning)
      tt <- t0()
      wf_mlp <- workflow() %>% add_recipe(rec_norm) %>% add_model(mk_MLP())
      fit_mlp <- suppressWarnings(fit(wf_mlp, data = df_an))
      preds[, MLP := event_prob(predict(fit_mlp, df_va, type = "prob"))]
      per_model_time["MLP"] <- per_model_time["MLP"] + elapsed(tt)

      for (m in MODELS_BASE) stopifnot(all(preds[[m]] >= 0 & preds[[m]] <= 1))

      part <- list(preds = preds, secs = elapsed(t0f))
      saveRDS(part, part_file)
      message(sprintf("  fold %2d done in %.0fs.", k, elapsed(t0f)))
      exit_if_out_of_time(sprintf("rep %d fold %d", r, k))
    }

    oof_list[[k]] <- part$preds
    fold_metrics[[k]] <- rbindlist(lapply(MODELS_BASE, function(m) {
      data.table(rep = r, fold = k, model = m,
                 auc = auc_mw(y[fold == k], part$preds[[m]]),
                 ap = avg_precision(y[fold == k], part$preds[[m]]),
                 brier = brier_score(y[fold == k], part$preds[[m]]))
    }))
  }

  saveRDS(list(oof = rbindlist(oof_list), metrics = rbindlist(fold_metrics),
               model_times = per_model_time), out_rep)
  message(sprintf("06_cv: repeat %d assembled.", r))
}

## ---- Combine repeats --------------------------------------------------------
oof_files <- file.path(DIR_CV, sprintf("oof_rep%d.rds", seq_len(N_REPS)))
stopifnot(all(file.exists(oof_files)))
oof_all <- rbindlist(lapply(oof_files, function(f) readRDS(f)$oof))
met_all <- rbindlist(lapply(oof_files, function(f) readRDS(f)$metrics))

fwrite(met_all, file.path(DIR_CV, "cv_metrics.csv"))
oof_long <- melt(oof_all, id.vars = "row_id", variable.name = "model",
                 variable.factor = FALSE, value.name = "pred")
fwrite(oof_long, file.path(DIR_CV, "oof_predictions.csv.gz"))

summ <- met_all[, .(mean_auc = mean(auc), sd_auc = sd(auc),
                    mean_ap = mean(ap), sd_ap = sd(ap),
                    mean_brier = mean(brier), sd_brier = sd(brier)),
                by = model][order(-mean_auc)]
summ[, model_name := MODELS_NICE[model]]
fwrite(summ, file.path(DIR_CV, "cv_summary.csv"))

mt <- rbindlist(lapply(oof_files, function(f) {
  v <- readRDS(f)$model_times
  data.table(model = names(v), secs = unname(v))
}))
fwrite(mt[, .(total_fit_secs = sum(secs)), by = model][order(-total_fit_secs)],
       file.path(DIR_CV, "cv_fit_times.csv"))

message("06_cv: cross-validation summary (mean over ", N_REPS * N_FOLD, " folds):")
print(summ[])
log_time("06_cv_comparison", elapsed(tm_all),
         sprintf("%d reps x %d folds x %d models", N_REPS, N_FOLD, length(MODELS_BASE)))
message("06_cv_comparison.R done.")
