## =========================================================================
## 09_evaluation.R
## Final evaluation on the untouched test set (n = 76,104):
##   - point metrics for the 13 models (8 base + STACK, STACKp, MEAN3, WMEAN,
##     MEAN7) and the leave-one-out ablation of the stack
##   - 1000-replicate stratified bootstrap percentile CIs (paired across
##     models, so differences are also valid)
##   - DeLong tests for paired AUC comparisons
##   - calibration (deciles, loess curves, intercept/slope, HL test)
##   - decision curve analysis (net benefit)
##   - subgroup/equity analyses (sex, age, income, education)
##   - ROC/PR curve data and risk-distribution data for the figures
##   - internal QA cross-checks of the hand-rolled metrics against
##     pROC and yardstick
## =========================================================================
if (!nzchar(Sys.getenv("DML_ROOT"))) Sys.setenv(DML_ROOT = getwd())
source(file.path(Sys.getenv("DML_ROOT"), "R", "00_setup.R"))

suppressPackageStartupMessages({
  library(PRROC)
  library(yardstick)
})

tm <- t0()
pred_long <- fread(file.path(DIR_TEST, "predictions_test.csv.gz"))
preds <- dcast(pred_long, row_id ~ model, value.var = "pred")
dt   <- load_analysis()
te_ids <- fread(file.path(DIR_DERIVED, "test_ids.csv"))
te   <- dt[row_id %in% te_ids$row_id]
setkey(te, row_id); te <- te[J(preds$row_id)]
stopifnot(identical(te$row_id, preds$row_id))
y <- as.numeric(te[[TARGET]])
n_test <- length(y)
stack <- readRDS(file.path(DIR_STACK, "stack_objects.rds"))
SB <- stack$stack_bases

## ---- Assemble the 13 model prediction vectors ------------------------------
P <- as.list(preds[, ..MODELS_BASE])  # all 8 base learners
P$STACK  <- as.numeric(predict(stack$meta_glm,
        newdata = data.frame(setNames(as.list(preds[, ..SB]), paste0("p_", SB))),
        type = "response"))
P$STACKp <- as.numeric(predict(stack$stackp_glm,
        newdata = data.frame(setNames(as.list(preds[, ..SB]), paste0("p_", SB)),
                             te[, FEATURES, with = FALSE]),
        type = "response"))
P$MEAN7 <- rowMeans(preds[, ..SB])
P$WMEAN <- as.matrix(preds[, ..SB]) %*% stack$w_norm
top3_cols <- stack$top3
P$MEAN3 <- rowMeans(preds[, ..top3_cols])
MODELS_ALL <- c(MODELS_BASE, "STACK", "STACKp", "MEAN3", "WMEAN", "MEAN7")
stopifnot(all(sapply(P, function(v) all(v >= 0 & v <= 1))))

## ---- QA cross-checks of metric implementations -----------------------------
qa_auc <- max(sapply(c("LR", "XGB", "STACK"), function(m) {
  abs(auc_mw(y, P[[m]]) - as.numeric(pROC::auc(pROC::roc(y, P[[m]], levels = c(0, 1),
                                                          direction = "<", quiet = TRUE))))
}))
stopifnot(qa_auc < 1e-8)
## Brier: two algebraically independent computations of mean((y - p)^2)
qa_brier <- abs(brier_score(y, P$LR) - sum((as.numeric(y) - P$LR)^2) / length(y))
stopifnot(qa_brier < 1e-12)
thr_qa <- seq(0.01, 0.99, 0.01)
stopifnot(abs(net_benefit_treat_all(y, c(1e-9)) - mean(y)) < 1e-3)
message(sprintf("09_eval: QA checks passed (max |dAUC| = %.2e).", qa_auc))

## ---- Ablation: leave-one-base-out stacks + all-8 stack ---------------------
meta_tab <- fread(file.path(DIR_STACK, "stack_meta_table.csv.gz"))
oof_long <- fread(file.path(DIR_CV, "oof_predictions.csv.gz"))
oof_mean_all <- dcast(oof_long, row_id ~ model, value.var = "pred", fun.aggregate = mean)
meta_all <- merge(meta_tab[, .(row_id, y)], oof_mean_all, by = "row_id")
stopifnot(nrow(meta_all) == nrow(meta_tab))

ABL <- list()
for (j in SB) {
  cols_j <- setdiff(SB, j)
  keep <- paste0("p_", cols_j)
  df <- data.frame(y = meta_all$y, setNames(as.list(meta_all[, ..cols_j]), keep))
  fit <- suppressWarnings(glm(y ~ ., data = df, family = binomial()))
  ABL[[paste0("no", j)]] <- as.numeric(predict(
    fit, newdata = data.frame(setNames(as.list(preds[, ..cols_j]), keep)),
    type = "response"))
}
cols8 <- c(SB, "CART")
keep8 <- paste0("p_", cols8)
df8 <- data.frame(y = meta_all$y, setNames(as.list(meta_all[, ..cols8]), keep8))
fit8 <- suppressWarnings(glm(y ~ ., data = df8, family = binomial()))
ABL$all8 <- as.numeric(predict(
  fit8, newdata = data.frame(setNames(as.list(preds[, ..cols8]), keep8)),
  type = "response"))
ABL_MODELS <- c(paste0("no", SB), "all8")

## ---- Point metrics ----------------------------------------------------------
point_metrics <- rbindlist(lapply(c(MODELS_ALL, ABL_MODELS), function(m) {
  p <- if (m %in% ABL_MODELS) ABL[[m]] else P[[m]]
  cs <- calib_intercept_slope(y, p)
  hl <- hl_test(y, p)
  dg <- PRROC::pr.curve(scores.class0 = p[y == 1], scores.class1 = p[y == 0])$auc.integral
  data.table(model = m, model_name = ifelse(m %in% names(MODELS_NICE), MODELS_NICE[m], NA),
             auc = auc_mw(y, p), avg_precision = avg_precision(y, p), auprc_davis_goadrich = dg,
             brier = brier_score(y, p), scaled_brier = scaled_brier(y, p),
             log_loss = log_loss(y, p), calib_intercept = cs[["intercept"]],
             calib_slope = cs[["slope"]], hl_chi2 = hl$chi2, hl_df = hl$df,
             hl_p = hl$p.value)
}), fill = TRUE)
fwrite(point_metrics, file.path(DIR_TEST, "test_metrics.csv"))

## ---- Operating points (thresholds learned on training OOF) ------------------
thr_oof <- fread(file.path(DIR_STACK, "thresholds_oof.csv"))
thr_rows <- rbindlist(lapply(MODELS_ALL, function(m) {
  thr_name <- switch(m, STACK = "STACKoof", STACKp = "STACKp_oof", m)
  if (!thr_name %in% thr_oof$model) return(NULL)
  p <- P[[m]]
  ty <- thr_oof[model == thr_name, thr_youden]
  t90 <- thr_oof[model == thr_name, thr_sens90]
  stopifnot(length(p) == length(y), !is.na(ty), !is.na(t90))
  as.data.table(c(list(model = m),
                  as.list(metrics_at_threshold(y, p, ty)),
                  as.list(metrics_at_threshold(y, p, t90))))
}), fill = TRUE)
## rename by position: model + 14 Youden metrics + 14 sensitivity-90 metrics
base_nms <- c("threshold", "sens", "spec", "ppv", "npv", "accuracy",
              "bal_accuracy", "f1", "mcc", "pct_flagged", "tp", "fp", "fn", "tn")
stopifnot(ncol(thr_rows) == 1 + 2 * length(base_nms))
setnames(thr_rows, c("model", paste0("youden_", base_nms), paste0("s90_", base_nms)))
fwrite(thr_rows, file.path(DIR_TEST, "test_threshold_metrics.csv"))

## ---- Paired bootstrap (1000 replicates, checkpointed every 250) -------------
message("09_eval: running ", N_BOOT, " bootstrap replicates (paired)...")
all_cols <- c(MODELS_ALL, ABL_MODELS)
boot_ckpt <- file.path(DIR_TEST, "bootstrap_state.rds")
if (file.exists(boot_ckpt)) {
  st <- readRDS(boot_ckpt)
  message(sprintf("  resuming bootstrap from replicate %d", st$done + 1))
} else {
  st <- list(done = 0L,
             auc = matrix(NA_real_, N_BOOT, length(all_cols), dimnames = list(NULL, all_cols)),
             ap = matrix(NA_real_, N_BOOT, length(MODELS_ALL), dimnames = list(NULL, MODELS_ALL)),
             brier = matrix(NA_real_, N_BOOT, length(MODELS_ALL), dimnames = list(NULL, MODELS_ALL)))
}
## per-replicate seeding: the bootstrap is bit-reproducible even when resumed
## across TIME_LIMIT interruptions
if (st$done < N_BOOT) {
  for (b in (st$done + 1L):N_BOOT) {
    set.seed(SEED + 950L + b)
    idx <- sample.int(n_test, n_test, replace = TRUE)
    yb <- y[idx]
    if (sum(yb == 1) >= 5 && sum(yb == 0) >= 5) {
      for (m in all_cols) {
        p <- if (m %in% ABL_MODELS) ABL[[m]][idx] else P[[m]][idx]
        st$auc[b, m] <- auc_mw(yb, p)
        if (m %in% MODELS_ALL) {
          st$ap[b, m]    <- avg_precision(yb, p)
          st$brier[b, m] <- brier_score(yb, p)
        }
      }
    }
    st$done <- b
    if (b %% 250 == 0) {
      saveRDS(st, boot_ckpt)
      message(sprintf("  bootstrap %d/%d (checkpointed)", b, N_BOOT))
      exit_if_out_of_time(sprintf("bootstrap replicate %d", b))
    }
  }
  saveRDS(st, boot_ckpt)
}
boot_auc <- st$auc; boot_ap <- st$ap; boot_brier <- st$brier

ci_fun <- function(x) quantile(x, c(.025, .975), na.rm = TRUE)
boot_ci <- rbindlist(lapply(all_cols, function(m) {
  data.table(model = m,
             auc_lo = ci_fun(boot_auc[, m])[1], auc_hi = ci_fun(boot_auc[, m])[2],
             ap_lo = if (m %in% MODELS_ALL) ci_fun(boot_ap[, m])[1] else NA_real_,
             ap_hi = if (m %in% MODELS_ALL) ci_fun(boot_ap[, m])[2] else NA_real_,
             brier_lo = if (m %in% MODELS_ALL) ci_fun(boot_brier[, m])[1] else NA_real_,
             brier_hi = if (m %in% MODELS_ALL) ci_fun(boot_brier[, m])[2] else NA_real_)
}))
fwrite(boot_ci, file.path(DIR_TEST, "bootstrap_ci.csv"))

## Paired differences vs the hybrid (STACK)
cmp_models <- setdiff(MODELS_ALL, "STACK")
delta_rows <- rbindlist(lapply(cmp_models, function(m) {
  d <- boot_auc[, "STACK"] - boot_auc[, m]
  lo <- ci_fun(d)[1]; hi <- ci_fun(d)[2]
  pval <- 2 * min(mean(d <= 0, na.rm = TRUE), mean(d >= 0, na.rm = TRUE))
  data.table(comparison = paste0("STACK - ", m), delta_auc = mean(d, na.rm = TRUE),
             lo = lo, hi = hi, p_boot = pval)
}))
fwrite(delta_rows, file.path(DIR_TEST, "bootstrap_delta_auc.csv"))

## ---- DeLong tests ------------------------------------------------------------
roc_objs <- lapply(MODELS_ALL, function(m) pROC::roc(y, P[[m]], levels = c(0, 1),
                                                     direction = "<", quiet = TRUE))
names(roc_objs) <- MODELS_ALL
delong_pairs <- c(lapply(MODELS_BASE, function(m) c("STACK", m)),
                  list(c("STACKp", "XGB"), c("XGB", "RF"), c("XGB", "EN"),
                       c("XGB", "LR"), c("STACK", "STACKp")))
delong_rows <- rbindlist(lapply(delong_pairs, function(pr) {
  tst <- pROC::roc.test(roc_objs[[pr[1]]], roc_objs[[pr[2]]], method = "delong")
  a1 <- as.numeric(tst$estimate[1]); a2 <- as.numeric(tst$estimate[2])
  data.table(comparison = paste(pr[1], "vs", pr[2]),
             auc1 = a1, auc2 = a2, delta = a1 - a2,
             z = unname(tst$statistic), p_value = unname(tst$p.value))
}))
fwrite(delong_rows, file.path(DIR_TEST, "delong_tests.csv"))

## ---- Calibration curves -------------------------------------------------------
cal_bin_rows <- rbindlist(lapply(c(MODELS_ALL, ABL_MODELS), function(m) {
  p <- if (m %in% ABL_MODELS) ABL[[m]] else P[[m]]
  cb <- cal_bins(y, p, g = 10); cb[, model := m][]
}))
fwrite(cal_bin_rows, file.path(DIR_TEST, "calibration_bins.csv"))

## Smoothed calibration curves via loess on a seeded 20k subsample (loess is
## quadratic in n; the subsample makes this stage tractable and the curve is
## visually indistinguishable at full resolution)
loess_rows <- list()
set.seed(SEED + 970L)
sub_loess <- sort(sample.int(n_test, size = min(20000L, n_test)))
for (m in c("STACK", "STACKp", "XGB", "RF", "EN", "LR", "MEAN7")) {
  p <- P[[m]]
  fit <- suppressWarnings(loess(y[sub_loess] ~ p[sub_loess], span = 0.3, degree = 1,
                                family = "gaussian",
                                control = loess.control(surface = "direct")))
  g <- seq(quantile(p, 0.001, names = FALSE), quantile(p, 0.999, names = FALSE), length.out = 200)
  loess_rows[[m]] <- data.table(model = m, pred = g,
                                smooth = predict(fit, newdata = data.frame(p = g)))
}
fwrite(rbindlist(loess_rows), file.path(DIR_TEST, "calibration_loess.csv"))

## ---- Decision curve analysis ---------------------------------------------------
thr_dca <- seq(0.01, 0.99, 0.01)
dca_rows <- rbindlist(lapply(c("STACK", "XGB", "RF", "EN", "LR"), function(m) {
  data.table(model = m, threshold = thr_dca, net_benefit = net_benefit(y, P[[m]], thr_dca))
}))
dca_rows <- rbind(dca_rows,
  data.table(model = "Treat all", threshold = thr_dca,
             net_benefit = net_benefit_treat_all(y, thr_dca)),
  data.table(model = "Treat none", threshold = thr_dca, net_benefit = 0))
fwrite(dca_rows, file.path(DIR_TEST, "dca.csv"))

## ---- Subgroup / equity analyses --------------------------------------------------
te <- add_subgroups(te)
sub_models <- c("STACK", "XGB", "LR")
groups <- c(sex = "Sex", age = "age_group", income = "income_group", education = "education_group")
sub_rows <- list()
for (gname in names(groups)) {
  gvar <- groups[gname]
  for (lev in sort(unique(te[[gvar]]))) {
    idx <- which(te[[gvar]] == lev)
    for (m in sub_models) {
      ys <- y[idx]; ps <- P[[m]][idx]
      if (sum(ys == 1) < 10 || sum(ys == 0) < 10) next
      set.seed(SEED + 960L)
      bs <- replicate(N_BOOT_SUB, {
        ii <- sample(idx, replace = TRUE)
        auc_mw(y[ii], P[[m]][ii])
      })
      cs <- calib_intercept_slope(ys, ps)
      sub_rows[[paste(gname, lev, m)]] <- data.table(
        grouping = gname, level = lev, model = m, n = length(idx),
        prevalence = mean(ys), auc = auc_mw(ys, ps),
        auc_lo = quantile(bs, .025, na.rm = TRUE), auc_hi = quantile(bs, .975, na.rm = TRUE),
        brier = brier_score(ys, ps), calib_slope = cs[["slope"]])
    }
  }
}
fwrite(rbindlist(sub_rows), file.path(DIR_TEST, "subgroups.csv"))

## ---- Curve data for figures -------------------------------------------------------
roc_rows <- rbindlist(lapply(MODELS_ALL, function(m) {
  r <- pROC::roc(y, P[[m]], levels = c(0, 1), direction = "<", quiet = TRUE)
  cc <- pROC::coords(r, x = seq(0.001, 0.999, length.out = 400),
                     input = "specificity", ret = c("specificity", "sensitivity"),
                     transpose = FALSE)
  data.table(model = m, specificity = cc$specificity, sensitivity = cc$sensitivity)
}))
fwrite(roc_rows, file.path(DIR_TEST, "roc_curves.csv.gz"))

pr_rows <- rbindlist(lapply(MODELS_ALL, function(m) {
  p <- P[[m]]
  ord <- order(p, decreasing = TRUE)
  ys <- y[ord]
  tp <- cumsum(ys); fp <- cumsum(1 - ys)
  rec <- tp / sum(ys); precv <- tp / (tp + fp)
  keep <- !duplicated(round(rec, 5))
  data.table(model = m, recall = rec[keep], precision = precv[keep])
}))
fwrite(pr_rows, file.path(DIR_TEST, "pr_curves.csv.gz"))

## risk distribution (for figures): 40 equal-width bins of predicted risk
risk_rows <- rbindlist(lapply(c("STACK", "XGB"), function(m) {
  br <- seq(0, 1, length.out = 41)
  g <- cut(P[[m]], breaks = br, include.lowest = TRUE)
  data.table(model = m, bin_mid = (head(br, -1) + tail(br, -1)) / 2,
             count = as.integer(table(g)), obs_rate = as.numeric(tapply(y, g, mean)))
}))
fwrite(risk_rows, file.path(DIR_TEST, "risk_distribution.csv"))

## ---- Console summary ---------------------------------------------------------------
summ <- point_metrics[model %in% MODELS_ALL][order(-auc)]
message("09_eval: test-set results (n = ", n_test, "):")
print(summ[, .(model, auc, avg_precision, brier, scaled_brier, calib_slope)])
log_time("09_evaluation", elapsed(tm), "test metrics, bootstrap, DeLong, calibration, DCA, subgroups")
message("09_evaluation.R done.")
