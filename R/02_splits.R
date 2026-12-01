## =========================================================================
## 02_splits.R
## Fixed, saved, and reused-everywhere split structure:
##   1. stratified 70/30 train/test split           -> train_ids / test_ids
##   2. stratified 5-fold assignment for tuning     -> tuning_folds
##   3. stratified 10-fold x N_REPS for comparison  -> cv_folds
## Saving fold IDs to disk guarantees that every model is evaluated on
## IDENTICAL partitions (paired comparisons, no fold luck).
## =========================================================================
if (!nzchar(Sys.getenv("DML_ROOT"))) Sys.setenv(DML_ROOT = getwd())
source(file.path(Sys.getenv("DML_ROOT"), "R", "00_setup.R"))

tm <- t0()
OUT_TRAIN <- file.path(DIR_DERIVED, "train_ids.csv")
OUT_TEST  <- file.path(DIR_DERIVED, "test_ids.csv")
OUT_TUNE  <- file.path(DIR_DERIVED, "tuning_folds.csv")
OUT_CVF   <- file.path(DIR_DERIVED, "cv_folds.csv")
OUT_SUM   <- file.path(DIR_AUDIT, "splits_summary.csv")

if (!need_run(OUT_CVF)) {
  message("02_splits.R: outputs exist; skipping (FORCE=1 to rerun).")
} else {
  dt <- load_analysis()
  y  <- dt[[TARGET]]

  ## ---- 1. Stratified 70/30 split ----------------------------------------
  set.seed(SEED)
  train_idx <- unlist(lapply(c(0, 1), function(cl) {
    idx <- which(y == cl)
    sample(idx, size = floor(0.7 * length(idx)))
  }))
  test_idx <- setdiff(dt$row_id, train_idx)
  stopifnot(length(intersect(train_idx, test_idx)) == 0)
  fwrite(dt[row_id %in% train_idx, .(row_id, y = get(TARGET))], OUT_TRAIN)
  fwrite(dt[row_id %in% test_idx,  .(row_id, y = get(TARGET))], OUT_TEST)

  ## ---- 2. Tuning folds (5-fold, stratified, training set only) -----------
  ytr <- y[dt$row_id %in% train_idx]
  ids_tr <- dt[row_id %in% train_idx, row_id]
  tf <- make_folds_stratified(ytr, N_FOLD_TUNE, seed = SEED + 1L)
  fwrite(data.table(row_id = ids_tr, fold = tf), OUT_TUNE)

  ## ---- 3. Comparison CV folds (10-fold x N_REPS, stratified) -------------
  cv_list <- lapply(seq_len(N_REPS), function(r) {
    f <- make_folds_stratified(ytr, N_FOLD, seed = SEED + 10L + r)
    data.table(row_id = ids_tr, rep = r, fold = f)
  })
  cvf <- rbindlist(cv_list)
  fwrite(cvf, OUT_CVF)

  ## ---- Summary ------------------------------------------------------------
  summ <- data.table(
    split = c("train", "test", "fold_tuning", "fold_cv"),
    n = c(length(train_idx), length(test_idx), length(unique(tf)), nrow(cvf) / N_REPS * N_REPS),
    prevalence = c(mean(y[train_idx]), mean(y[test_idx]), NA, NA),
    detail = c("70% stratified", "30% stratified", "5 folds, 1 repeat",
               paste0(N_FOLD, " folds x ", N_REPS, " repeats"))
  )
  fwrite(summ, OUT_SUM)
  message(sprintf("02_splits.R: train n = %d (prev %.3f), test n = %d (prev %.3f).",
                  length(train_idx), mean(y[train_idx]),
                  length(test_idx),  mean(y[test_idx])))
}
log_time("02_splits", elapsed(tm), "train/test split + fold IDs")
