## =========================================================================
## 08_final_fit.R
## Refit every base learner on the FULL training set with its tuned
## hyperparameters, predict the untouched test set, and persist:
##   - outputs/test/predictions_test.csv.gz  (row_id, model, pred)
##   - outputs/test/final_fit_times.csv
##   - final model objects for interpretation (09/10)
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
dt      <- load_analysis()
tr_ids  <- fread(file.path(DIR_DERIVED, "train_ids.csv"))
te_ids  <- fread(file.path(DIR_DERIVED, "test_ids.csv"))

best_EN   <- readRDS(file.path(DIR_TUNING, "best_EN.rds"))
best_CART <- readRDS(file.path(DIR_TUNING, "best_CART.rds"))
best_KNN  <- readRDS(file.path(DIR_TUNING, "best_KNN.rds"))$best_k
best_SVM  <- readRDS(file.path(DIR_TUNING, "best_SVM.rds"))$best_cost
best_RF   <- readRDS(file.path(DIR_TUNING, "best_RF.rds"))
best_MLP  <- readRDS(file.path(DIR_TUNING, "best_MLP.rds"))
best_XGB  <- readRDS(file.path(DIR_TUNING, "best_XGB.rds"))

tr <- dt[row_id %in% tr_ids$row_id]
te <- dt[row_id %in% te_ids$row_id]
tr_model <- data.frame(y = y_factor(tr[[TARGET]]), tr[, FEATURES, with = FALSE])
rownames(tr_model) <- NULL
te_model <- te[, FEATURES, with = FALSE]

Xtr <- as.matrix(tr[, FEATURES, with = FALSE]); ytr <- as.numeric(tr[[TARGET]])
Xte <- as.matrix(te[, FEATURES, with = FALSE]); yte <- as.numeric(te[[TARGET]])

out_pred <- file.path(DIR_TEST, "predictions_test.csv.gz")
preds <- data.table(row_id = te$row_id)
fit_times <- numeric(0)

## ---- LR --------------------------------------------------------------------
tt <- t0()
m_lr <- glm(y ~ ., data = tr_model, family = binomial())
preds[, LR := predict(m_lr, te_model, type = "response")]
fit_times["LR"] <- elapsed(tt)

## Recipes: identical preprocessing to the tuning stage
rec_norm <- recipe(y ~ ., data = tr_model) %>% step_normalize(all_numeric_predictors())
rec_raw  <- recipe(y ~ ., data = tr_model)

## ---- EN (normalized inputs, as during tuning) ------------------------------
tt <- t0()
wf_en <- workflow() %>% add_recipe(rec_norm) %>% add_model(
  logistic_reg(penalty = best_EN$penalty, mixture = best_EN$mixture) %>%
    set_engine("glmnet"))
fit_en <- fit(wf_en, data = tr_model)
preds[, EN := event_prob(predict(fit_en, as.data.frame(te_model), type = "prob"))]
fit_times["EN"] <- elapsed(tt)

## ---- KNN (standardized features, capped neighbour library) ----------------
tt <- t0()
knn_lib <- knn_fit_lib(Xtr, ytr, seed = SEED + 950L)
preds[, KNN := as.numeric(knn_predict_probs(knn_lib, Xte, best_KNN))]
fit_times["KNN"] <- elapsed(tt)

## ---- SVM (Platt-scaled) ----------------------------------------------------
tt <- t0()
svm_platt_fit <- function(Xtr, ytr, cost, seed) {
  mu <- colMeans(Xtr); sdd <- apply(Xtr, 2, sd); sdd[sdd == 0] <- 1
  Xs <- sweep(sweep(Xtr, 2, mu, "-"), 2, sdd, "/")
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
svm_final <- svm_platt_fit(Xtr, ytr, best_SVM, seed = SEED + 900L)
Xs_te <- scale_with(Xte, svm_final$mu, svm_final$sd)
dv_te <- svm_decision_values(predict(svm_final$final, Xs_te, decisionValues = TRUE))
preds[, SVM := as.numeric(predict(svm_final$platt, newdata = data.frame(dv_oof = dv_te),
                                  type = "response"))]
fit_times["SVM"] <- elapsed(tt)

## ---- CART ------------------------------------------------------------------
tt <- t0()
wf_cart <- workflow() %>% add_recipe(rec_raw) %>% add_model(
  decision_tree(cost_complexity = best_CART$cost_complexity,
                tree_depth = best_CART$tree_depth,
                min_n = best_CART$min_n) %>%
    set_engine("rpart") %>% set_mode("classification"))
fit_cart <- fit(wf_cart, data = tr_model)
preds[, CART := event_prob(predict(fit_cart, as.data.frame(te_model), type = "prob"))]
fit_times["CART"] <- elapsed(tt)

## ---- RF (Rborist, 500 trees) ------------------------------------------------
tt <- t0()
set.seed(SEED + 901L)
rf_final <- rborist_fit(Xtr, ytr, mtry = best_RF$mtry, min_n = best_RF$min_n,
                        n_tree = RF_TREES_FINAL)
preds[, RF := rborist_prob(rf_final, Xte)]
fit_times["RF"] <- elapsed(tt)

## ---- XGB -------------------------------------------------------------------
tt <- t0()
wf_xgb <- workflow() %>% add_recipe(rec_raw) %>% add_model(
  boost_tree(trees = best_XGB$trees, tree_depth = best_XGB$tree_depth,
             learn_rate = best_XGB$learn_rate,
             loss_reduction = best_XGB$loss_reduction,
             min_n = best_XGB$min_n,
             sample_size = best_XGB$sample_size,
             mtry = best_XGB$mtry) %>%
    set_engine("xgboost", nthread = THREADS) %>% set_mode("classification"))
fit_xgb <- fit(wf_xgb, data = tr_model)
preds[, XGB := event_prob(predict(fit_xgb, as.data.frame(te_model), type = "prob"))]
fit_times["XGB"] <- elapsed(tt)

## ---- MLP (normalized inputs, as during tuning) -----------------------------
tt <- t0()
wf_mlp <- workflow() %>% add_recipe(rec_norm) %>% add_model(
  mlp(hidden_units = best_MLP$hidden_units, penalty = best_MLP$penalty,
      epochs = 200, activation = "logistic") %>%
    set_engine("nnet", trace = FALSE) %>% set_mode("classification"))
fit_mlp <- suppressWarnings(fit(wf_mlp, data = tr_model))
preds[, MLP := event_prob(predict(fit_mlp, as.data.frame(te_model), type = "prob"))]
fit_times["MLP"] <- elapsed(tt)

## ---- Checks & persist ------------------------------------------------------
for (m in MODELS_BASE) {
  stopifnot(all(preds[[m]] >= 0 & preds[[m]] <= 1))
  r <- pROC::roc(yte, preds[[m]], levels = c(0, 1), direction = "<", quiet = TRUE)
  message(sprintf("  final %-4s test AUC = %.4f", m, as.numeric(r$auc)))
}
fwrite(melt(preds, id.vars = "row_id", variable.name = "model",
            variable.factor = FALSE, value.name = "pred"), out_pred)
fwrite(data.table(model = names(fit_times),
                  fit_secs = round(unname(fit_times), 1)),
       file.path(DIR_TEST, "final_fit_times.csv"))

saveRDS(list(LR = m_lr, EN = fit_en, CART = fit_cart, RF = rf_final,
             MLP = fit_mlp, SVM = svm_final,
             KNN = list(Xtr = Xtr, ytr = ytr, k = best_KNN)),
        file.path(DIR_TEST, "final_models.rds"))

## XGBoost booster kept separately for TreeSHAP (10_shap.R)
xgb_booster <- hardhat::extract_fit_engine(fit_xgb)
saveRDS(xgb_booster, file.path(DIR_SHAP, "xgb_booster.rds"))

log_time("08_final_fit", elapsed(tm_all), "final fits on full training set")
message("08_final_fit.R done.")
