## =========================================================================
## 00_setup.R
## Diabetes risk prediction from CDC BRFSS 2015 health indicators.
##
## Global configuration, random seeds, directory layout, and reusable
## helper functions (metrics, thresholds, calibration, decision analysis).
##
## Every pipeline script starts with:
##   source("R/00_setup.R")
## =========================================================================

suppressPackageStartupMessages(library(data.table))
data.table::setDTthreads(threads = max(1L, min(2L, parallel::detectCores())))
options(width = 120, warn = 1)

## ---- Project root --------------------------------------------------------
PROJ <- Sys.getenv("DML_ROOT")
if (!nzchar(PROJ)) {
  cand <- getwd()
  if (!dir.exists(file.path(cand, "outputs"))) cand <- dirname(cand)
  PROJ <- normalizePath(cand, mustWork = FALSE)
}
if (!dir.exists(file.path(PROJ, "outputs"))) {
  stop("Project root not found. Run from the repository root or set DML_ROOT.")
}

DIR_RAW     <- file.path(PROJ, "data", "raw")
DIR_DERIVED <- file.path(PROJ, "data", "derived")
DIR_AUDIT   <- file.path(PROJ, "outputs", "audit")
DIR_TUNING  <- file.path(PROJ, "outputs", "tuning")
DIR_CV      <- file.path(PROJ, "outputs", "cv")
DIR_STACK   <- file.path(PROJ, "outputs", "stack")
DIR_TEST    <- file.path(PROJ, "outputs", "test")
DIR_SHAP    <- file.path(PROJ, "outputs", "shap")
DIR_LOG     <- file.path(PROJ, "outputs", "logs")
DIR_FIG     <- file.path(PROJ, "figures")
for (d in c(DIR_RAW, DIR_DERIVED, DIR_AUDIT, DIR_TUNING, DIR_CV, DIR_STACK,
            DIR_TEST, DIR_SHAP, DIR_LOG, DIR_FIG)) {
  dir.create(d, showWarnings = FALSE, recursive = TRUE)
}

## ---- Reproducibility knobs (all defaults; override via environment) ------
SEED         <- as.integer(Sys.getenv("SEED", "20251201"))  # master seed
FORCE        <- identical(Sys.getenv("FORCE", "0"), "1")    # FORCE=1 reruns stages
N_BOOT       <- as.integer(Sys.getenv("N_BOOT", "1000"))    # test-set bootstrap replicates
N_BOOT_SUB   <- as.integer(Sys.getenv("N_BOOT_SUB", "500")) # subgroup bootstrap replicates
N_REPS       <- as.integer(Sys.getenv("N_REPS", "3"))       # CV repeats (model comparison)
N_FOLD       <- as.integer(Sys.getenv("N_FOLD", "10"))      # CV folds
N_FOLD_TUNE  <- as.integer(Sys.getenv("N_FOLD_TUNE", "5"))  # tuning folds
THREADS      <- max(1L, min(2L, parallel::detectCores()))

## ---- Data schema ---------------------------------------------------------
TARGET    <- "Diabetes_binary"
FEATURES  <- c("HighBP", "HighChol", "CholCheck", "BMI", "Smoker", "Stroke",
               "HeartDiseaseorAttack", "PhysActivity", "Fruits", "Veggies",
               "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost", "GenHlth",
               "MentHlth", "PhysHlth", "DiffWalk", "Sex", "Age", "Education",
               "Income")
BINARY_FEATS  <- c("HighBP", "HighChol", "CholCheck", "Smoker", "Stroke",
                   "HeartDiseaseorAttack", "PhysActivity", "Fruits", "Veggies",
                   "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost",
                   "DiffWalk", "Sex")
ORDINAL_FEATS <- c("GenHlth", "Age", "Education", "Income")  # treated as numeric scores
COUNT_FEATS   <- c("MentHlth", "PhysHlth")                   # days, 0-30
CONT_FEATS    <- c("BMI")

EXPECTED_N    <- 253680L
EXPECTED_COLS <- 22L

## Outcome factor: event ("yes") is the SECOND level, which is the default
## event level for yardstick and pROC.
Y_LEVELS <- c("no", "yes")

## Model identifiers used throughout the project
MODELS_BASE      <- c("LR", "EN", "KNN", "SVM", "CART", "RF", "XGB", "MLP")
MODELS_STACKED   <- c("LR", "EN", "KNN", "SVM", "RF", "XGB", "MLP")  # primary stack bases
MODELS_NICE <- c(
  LR = "Logistic regression", EN = "Elastic-net logistic regression",
  KNN = "k-nearest neighbours", SVM = "Linear SVM (Platt-scaled)",
  CART = "Classification tree", RF = "Random forest",
  XGB = "XGBoost", MLP = "Neural network (single hidden layer)",
  STACK = "Stacked ensemble (7 base learners)", STACKp = "Stacked ensemble + raw features",
  MEAN3 = "Simple average (top 3)", WMEAN = "AUC-weighted average (7)",
  MEAN7 = "Simple average (7)"
)

## kNN candidate neighbourhood sizes and SVM candidate costs
KNN_KS     <- c(15, 25, 35, 50, 75, 100)
SVM_COSTS  <- c(0.01, 0.1, 0.3, 1, 3, 10)
SVM_TYPE   <- 2  # LiblineaR type 2: L2-regularized L2-loss SVC (primal)

## kNN neighbour-library cap (memory-based learner; the library is capped to a
## stratified subsample for tractability - neighbour search is O(n*m) - and is
## documented in the manuscript)
KNN_LIB_N    <- 40000L
## Random-forest tree counts by stage (forest error converges well below 200
## trees at this sample size; tree counts are reduced in cross-validation and
## tuning folds for tractability, and the final model uses the full 500)
RF_TREES_TUNE  <- 150L
RF_TREES_CV    <- 200L
RF_TREES_FINAL <- 500L

## ---- Execution time budget (for constrained environments) ------------------
## When TIME_LIMIT (seconds) is set, stages save their state at the next
## checkpoint and exit with status 42; rerunning the same script continues
## from the last checkpoint. Default: run to completion.
TIME_LIMIT <- as.numeric(Sys.getenv("TIME_LIMIT", "Inf"))
.stage_clock <- NULL
start_stage_clock <- function() .stage_clock <<- proc.time()
out_of_time <- function() {
  is.finite(TIME_LIMIT) && !is.null(.stage_clock) &&
    as.numeric((proc.time() - .stage_clock)["elapsed"]) > TIME_LIMIT
}
exit_if_out_of_time <- function(where) {
  if (out_of_time()) {
    message("TIME_LIMIT reached at: ", where,
            " - state saved, rerun this script to continue.")
    quit(status = 42L)
  }
}
start_stage_clock()

## ---- Learner helpers (kNN and random forest) -------------------------------
scale_with <- function(X, mu, sdd) sweep(sweep(as.matrix(X), 2, mu, "-"), 2, sdd, "/")

## Build a kNN neighbour library: standardized features (analysis-set
## statistics only - leakage-safe) and a capped stratified subsample.
knn_fit_lib <- function(Xan, yan, lib_n = KNN_LIB_N, seed) {
  mu <- colMeans(Xan); sdd <- apply(Xan, 2, sd); sdd[sdd == 0] <- 1
  Za <- scale_with(Xan, mu, sdd)
  if (nrow(Za) > lib_n) {
    set.seed(seed)
    idx <- unlist(lapply(c(0, 1), function(cl) {
      ii <- which(yan == cl)
      sz <- min(length(ii), max(1L, as.integer(round(as.numeric(lib_n) *
             length(ii) / length(yan)))))
      sample(ii, size = sz)
    }))
    list(Z = Za[idx, , drop = FALSE], y = yan[idx], mu = mu, sd = sdd)
  } else {
    list(Z = Za, y = yan, mu = mu, sd = sdd)
  }
}

## Predicted event probability for one or more k from a single neighbour search
knn_predict_probs <- function(lib, Xnew, ks) {
  Zv <- scale_with(Xnew, lib$mu, lib$sd)
  nn <- FNN::get.knnx(data = lib$Z, query = Zv, k = max(ks), algorithm = "kd_tree")
  ## rebuild the n_query x k label matrix (as.vector unwraps column-major,
  ## matrix() refills column-major -> exact inverse)
  ynn <- matrix(lib$y[as.vector(nn$nn.index)],
                nrow = nrow(nn$nn.index), ncol = ncol(nn$nn.index))
  sapply(ks, function(k) rowSums(ynn[, seq_len(k), drop = FALSE]) / k)
}

## Random forest via Rborist (deterministic given the R seed; probabilities
## from the per-class vote census)
rborist_fit <- function(X, y, mtry, min_n, n_tree, n_thread = THREADS) {
  Rborist::Rborist(as.matrix(X), factor(y, levels = c(0, 1)), nTree = n_tree,
                   predFixed = mtry, minNode = min_n, nThread = n_thread)
}
rborist_prob <- function(m, X, n_thread = THREADS) {
  pr <- predict(m, as.matrix(X), nThread = n_thread)
  v <- pr$census
  as.numeric(v[, 2] / rowSums(v))
}

## LiblineaR decision values, oriented toward the EVENT class ("1").
## Binary LiblineaR builds return one decision column per class; in the
## current build the first-level column carries the score (oriented toward
## the FIRST level) and the other is a zero filler. We take the informative
## column and orient it by sign-agreement with the predicted labels.
svm_decision_values <- function(pv) {
  dm <- pv$decisionValues
  if (is.null(dm)) stop("LiblineaR predict returned no decisionValues")
  if (!is.matrix(dm) || ncol(dm) == 1) return(as.numeric(dm))
  j <- which.max(apply(dm, 2, var))
  dv <- as.numeric(dm[, j, drop = TRUE])
  pred_pos <- as.character(pv$predictions) == "1"
  agree <- mean((dv > 0) == pred_pos)
  if (is.na(agree) || agree < 0.5) dv <- -dv
  dv
}

## ---- Small utilities -----------------------------------------------------
need_run <- function(outfile, force = FORCE) force || !file.exists(outfile)

timings_file <- function() file.path(DIR_LOG, "timings.csv")

log_time <- function(stage, elapsed_secs, detail = "") {
  dt <- data.table(stage = stage, elapsed_secs = round(as.numeric(elapsed_secs), 2),
                   detail = detail, timestamp = format(Sys.time(), "%Y-%m-%d %H:%M:%S"))
  fwrite(dt, timings_file(), append = file.exists(timings_file()))
}

t0 <- function() proc.time()
elapsed <- function(tm) as.numeric((proc.time() - tm)["elapsed"])

## ---- Data loading --------------------------------------------------------
load_analysis <- function() {
  stopifnot(file.exists(file.path(DIR_DERIVED, "analysis.rds")))
  readRDS(file.path(DIR_DERIVED, "analysis.rds"))
}

## Outcome factor helper (event = second level)
y_factor <- function(y_num) factor(ifelse(y_num == 1, "yes", "no"), levels = Y_LEVELS)

## Probability of the event from a parsnip/glmnet prediction frame
event_prob <- function(pred_df, col = NULL) {
  if (is.null(col)) col <- grep("^\\.pred_yes$", names(pred_df), value = TRUE)
  as.numeric(pred_df[[col]])
}

## ---- Stratified fold assignment ------------------------------------------
make_folds_stratified <- function(y, k, seed) {
  set.seed(seed)
  y <- as.numeric(y)
  fold <- integer(length(y))
  for (cl in sort(unique(y))) {
    idx <- which(y == cl)
    idx <- sample(idx)
    fold[idx] <- rep(seq_len(k), length.out = length(idx))
  }
  fold
}

## ---- Core metrics (all implemented in closed form; cross-validated
##      against pROC / yardstick in 09_evaluation.R) ------------------------

## Area under the ROC curve via the (tie-corrected) Mann-Whitney statistic.
auc_mw <- function(y, p) {
  y <- as.numeric(y)
  n1 <- sum(y == 1); n0 <- sum(y == 0)
  if (n1 == 0 || n0 == 0) return(NA_real_)
  r <- data.table::frank(p, ties.method = "average")
  (sum(r[y == 1]) - n1 * (n1 + 1) / 2) / (n1 * n0)
}

## Average precision (step-wise area under the precision-recall curve).
avg_precision <- function(y, p) {
  y <- as.numeric(y)
  n_pos <- sum(y == 1)
  if (n_pos == 0) return(NA_real_)
  ord <- order(p, decreasing = TRUE)
  ys <- y[ord]
  tp <- cumsum(ys)
  sum((tp / seq_along(ys)) * ys) / n_pos
}

brier_score    <- function(y, p) mean((as.numeric(y) - p)^2)
scaled_brier   <- function(y, p) {
  b <- brier_score(y, p); m <- mean(as.numeric(y))
  if (m %in% c(0, 1)) return(NA_real_)
  1 - b / (m * (1 - m))
}
log_loss <- function(y, p) {
  p <- pmin(pmax(p, 1e-15), 1 - 1e-15)
  -mean(as.numeric(y) * log(p) + (1 - as.numeric(y)) * log(1 - p))
}

## Calibration intercept and slope on the logit scale (Cox calibration).
## Perfect calibration: intercept 0, slope 1.
calib_intercept_slope <- function(y, p) {
  lp <- qlogis(pmin(pmax(p, 1e-15), 1 - 1e-15))
  fit <- suppressWarnings(glm(as.numeric(y) ~ lp, family = binomial()))
  c(intercept = unname(coef(fit)[1]), slope = unname(coef(fit)[2]))
}

## Hosmer-Lemeshow chi-square test on g quantile bins (reported with the
## usual caveat: it conflates sample size with miscalibration).
hl_test <- function(y, p, g = 10) {
  p <- as.numeric(p); y <- as.numeric(y)
  q <- quantile(p, probs = seq(0, 1, length.out = g + 1), names = FALSE)
  q[1] <- -Inf; q[length(q)] <- Inf
  q <- unique(q)
  bins <- cut(p, breaks = q, include.lowest = TRUE)
  chi <- 0; df <- 0
  for (idx in split(seq_along(p), bins)) {
    n_i <- length(idx); pbar <- mean(p[idx]); o_i <- sum(y[idx])
    denom <- n_i * pbar * (1 - pbar)
    if (denom > 1e-12) {
      chi <- chi + (o_i - n_i * pbar)^2 / denom
      df <- df + 1
    }
  }
  df <- max(df - 2, 1)
  list(chi2 = chi, df = df, p.value = pchisq(chi, df, lower.tail = FALSE))
}

## Calibration table: equal-size bins by predicted risk.
cal_bins <- function(y, p, g = 10) {
  p <- as.numeric(p); y <- as.numeric(y)
  q <- quantile(p, probs = seq(0, 1, length.out = g + 1), names = FALSE)
  q[1] <- -Inf; q[length(q)] <- Inf
  bins <- cut(p, breaks = unique(q), include.lowest = TRUE)
  data.table(bin = seq_len(length(levels(bins))),
             n = as.integer(table(bins)),
             mean_pred = as.numeric(tapply(p, bins, mean)),
             obs_rate = as.numeric(tapply(y, bins, mean)))
}

## ---- Operating points ----------------------------------------------------
## Youden J threshold from (out-of-fold) predictions.
youden_threshold <- function(y, p) {
  r <- pROC::roc(response = as.numeric(y), predictor = as.numeric(p),
                 levels = c(0, 1), direction = "<", quiet = TRUE)
  as.numeric(pROC::coords(r, x = "best", best.method = "youden",
                          ret = "threshold", transpose = FALSE))
}

## Threshold guaranteeing sensitivity >= target: the (1-target) quantile of
## predicted risk among observed cases (inverse ECDF; screening orientation).
threshold_for_sens <- function(y, p, target = 0.90) {
  unname(quantile(p[as.numeric(y) == 1], probs = 1 - target, type = 1))
}

## Classification metrics at a fixed threshold.
metrics_at_threshold <- function(y, p, thr) {
  y <- as.numeric(y); d <- as.numeric(p >= thr)
  tp <- sum(d == 1 & y == 1) + 0.0; fp <- sum(d == 1 & y == 0) + 0.0
  fn <- sum(d == 0 & y == 1) + 0.0; tn <- sum(d == 0 & y == 0) + 0.0
  n <- length(y)
  sens <- tp / (tp + fn); spec <- tn / (tn + fp)
  ppv  <- if (tp + fp > 0) tp / (tp + fp) else NA_real_
  npv  <- if (tn + fn > 0) tn / (tn + fn) else NA_real_
  prec <- ppv; rec <- sens
  f1   <- if (prec + rec > 0) 2 * prec * rec / (prec + rec) else NA_real_
  mcc_d <- sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))  # numeric, no overflow
  mcc  <- if (!is.na(mcc_d) && mcc_d > 0) (tp * tn - fp * fn) / mcc_d else NA_real_
  list(threshold = thr, sens = sens, spec = spec, ppv = ppv, npv = npv,
       accuracy = (tp + tn) / n, bal_accuracy = (sens + spec) / 2,
       f1 = f1, mcc = mcc, pct_flagged = mean(d), tp = tp, fp = fp, fn = fn, tn = tn)
}

## ---- Decision curve analysis (Vickers et al.) ----------------------------
## Net benefit at threshold t: TP/n - FP/n * t/(1-t).
net_benefit <- function(y, p, thresholds) {
  y <- as.numeric(y); n <- length(y)
  sapply(thresholds, function(t) {
    d <- as.numeric(p >= t)
    (sum(d & y == 1) - sum(d & y == 0) * t / (1 - t)) / n
  })
}
## "Treat all" strategy: everyone is flagged positive.
net_benefit_treat_all <- function(y, thresholds) {
  prev <- mean(as.numeric(y)); n <- length(y)
  sapply(thresholds, function(t) prev - (1 - prev) * t / (1 - t))
}

## ---- Subgroup definitions (for equity analyses) --------------------------
add_subgroups <- function(dt) {
  dt[, age_group := fcase(Age <= 6, "18-44", Age <= 9, "45-64", default = "65+")]
  dt[, income_group := fcase(Income <= 4, "Lower (<=$20k)", Income <= 6, "Middle", default = "Higher ($50k+)")]
  dt[, education_group := fcase(Education <= 4, "<= High school", default = "> High school")]
  dt[]
}

message("00_setup.R loaded. PROJ = ", PROJ, " | SEED = ", SEED, " | THREADS = ", THREADS)
