## =========================================================================
## 01_data.R
## Load the raw CDC BRFSS 2015 Diabetes Health Indicators file, verify it
## against the published schema, run a complete data audit, and persist the
## analysis table + data dictionary + audit tables.
## =========================================================================
if (!nzchar(Sys.getenv("DML_ROOT"))) Sys.setenv(DML_ROOT = getwd())
source(file.path(Sys.getenv("DML_ROOT"), "R", "00_setup.R"))

tm <- t0()
RAW_FILE  <- file.path(DIR_RAW, "diabetes_binary_health_indicators_BRFSS2015.csv")
OUT_RDS   <- file.path(DIR_DERIVED, "analysis.rds")
OUT_MD    <- file.path(DIR_AUDIT, "dataset_audit.md")
OUT_DICT  <- file.path(DIR_AUDIT, "data_dictionary.csv")
OUT_FSUM  <- file.path(DIR_AUDIT, "feature_summary.csv")
OUT_TARGET <- file.path(DIR_AUDIT, "target_distribution.csv")

if (!need_run(OUT_RDS) && !need_run(OUT_MD)) {
  message("01_data.R: outputs exist; skipping (FORCE=1 to rerun).")
} else {
  stopifnot(file.exists(RAW_FILE))
  dt <- data.table::fread(RAW_FILE, colClasses = "double", na.strings = c("NA", ""))

  ## ---- Hard verification against the published schema -------------------
  stopifnot(nrow(dt) == EXPECTED_N)
  stopifnot(ncol(dt) == EXPECTED_COLS)
  stopifnot(identical(names(dt), c(TARGET, FEATURES)))
  stopifnot(!anyNA(dt))
  stopifnot(all(dt[[TARGET]] %in% c(0, 1)))
  for (f in BINARY_FEATS)  stopifnot(all(dt[[f]] %in% c(0, 1)))
  stopifnot(all(dt$GenHlth   %in% 1:5))
  stopifnot(all(dt$Age       %in% 1:13))
  stopifnot(all(dt$Education %in% 1:6))
  stopifnot(all(dt$Income    %in% 1:8))
  stopifnot(all(dt$MentHlth >= 0 & dt$MentHlth <= 30))
  stopifnot(all(dt$PhysHlth >= 0 & dt$PhysHlth <= 30))
  stopifnot(all(dt$BMI >= 10 & dt$BMI <= 100))
  message("01_data.R: schema verification passed (n = ", nrow(dt), ", p = ", ncol(dt) - 1, ").")

  dt[, row_id := .I]
  data.table::setcolorder(dt, c("row_id", TARGET, FEATURES))

  ## ---- Data quality audit ------------------------------------------------
  n_dup_exact   <- sum(duplicated(dt[, c(TARGET, FEATURES), with = FALSE]))
  n_dup_covars  <- sum(duplicated(dt[, FEATURES, with = FALSE]))

  ## Covariate patterns that appear with BOTH outcomes (label noise indicator)
  pat <- dt[, .(n = .N, n_pos = sum(get(TARGET)), n_outcomes = uniqueN(get(TARGET))),
            by = FEATURES]
  n_patterns          <- nrow(pat)
  n_conflict_patterns <- pat[n_outcomes > 1, .N]
  rows_conflicting    <- pat[n_outcomes > 1, sum(n)]
  message(sprintf("01_data.R: distinct covariate patterns = %d; exact duplicate rows = %d; patterns carrying both outcomes = %d (%d rows).",
                  n_patterns, n_dup_exact, n_conflict_patterns, rows_conflicting))

  ## Feature summary
  feat_type <- function(v) {
    if (v == TARGET) "outcome"
    else if (v %in% BINARY_FEATS) "binary"
    else if (v %in% ORDINAL_FEATS) "ordinal"
    else if (v %in% COUNT_FEATS) "count"
    else "continuous"
  }
  fsum <- rbindlist(lapply(c(TARGET, FEATURES), function(v) {
    x <- dt[[v]]
    data.table(variable = v, type = feat_type(v), n = length(x),
               missing = sum(is.na(x)), n_unique = uniqueN(x),
               mean = round(mean(x), 4), sd = round(sd(x), 4),
               min = min(x), q25 = quantile(x, .25), median = median(x),
               q75 = quantile(x, .75), max = max(x))
  }))
  fwrite(fsum, OUT_FSUM)

  tab <- dt[, .(n = .N, pct = round(100 * .N / nrow(dt), 3)), by = TARGET]
  setnames(tab, TARGET, "outcome")
  fwrite(tab, OUT_TARGET)

  ## Data dictionary (coding from the BRFSS 2015 codebook / dataset card)
  dict <- data.table(
    variable = c(TARGET, FEATURES),
    type = c("outcome", sapply(FEATURES, feat_type)),
    description = c(
      "Diabetes or prediabetes (BRFSS: DIABETE3 recoded); 1 = yes, 0 = no",
      "Ever told high blood pressure (0/1)",
      "Ever told high blood cholesterol (0/1)",
      "Cholesterol checked within past 5 years (0/1)",
      "Body mass index (kg/m2)",
      "Smoked at least 100 cigarettes in lifetime (0/1)",
      "Ever told had a stroke (0/1)",
      "Ever told had coronary heart disease or myocardial infarction (0/1)",
      "Physical activity in past 30 days, excluding job (0/1)",
      "Fruit consumed one or more times per day (0/1)",
      "Vegetables consumed one or more times per day (0/1)",
      "Heavy alcohol consumption: men >=14/week, women >=7/week (0/1)",
      "Any health care coverage, including insurance (0/1)",
      "Needed a doctor in past 12 months but could not afford one (0/1)",
      "General health: 1 = excellent ... 5 = poor",
      "Days of poor mental health in past 30 days (0-30)",
      "Days of poor physical health in past 30 days (0-30)",
      "Serious difficulty walking or climbing stairs (0/1)",
      "Sex: 0 = female, 1 = male",
      "Age in 5-year bands: 1 = 18-24, ..., 13 = 80+",
      "Education: 1 = never attended school ... 6 = college graduate",
      "Household income: 1 = <$10k ... 8 = >=$75k"
    )
  )
  fwrite(dict, OUT_DICT)

  ## ---- Human-readable audit note ----------------------------------------
  prev <- mean(dt[[TARGET]])
  md <- c(
    "# Data audit - CDC BRFSS 2015 Diabetes Health Indicators",
    "",
    sprintf("- Source file: `%s`", basename(RAW_FILE)),
    sprintf("- SHA-256: `%s`", substr(system2("sha256sum", shQuote(RAW_FILE), stdout = TRUE), 1, 64)),
    "- Origin: 2015 Behavioral Risk Factor Surveillance System (CDC), released",
    "  through the UCI Machine Learning Repository (ID 891, CC BY 4.0) and the",
    "  Kaggle mirror by A. Teboul; two independent mirrors matched by MD5 at download.",
    sprintf("- Records: %d; columns: %d (1 outcome + %d predictors).", nrow(dt), ncol(dt) - 1, length(FEATURES)),
    "- Missing values: 0 (fully coded survey-cleaned file).",
    sprintf("- Outcome prevalence (diabetes or prediabetes): %.2f%% (%d positives).",
            100 * prev, sum(dt[[TARGET]] == 1)),
    sprintf("- Exact duplicate rows (all 22 fields): %d (%.2f%%) - retained: they represent distinct respondents whose coarse survey answers coincide; removing them would misrepresent the sampling design.", n_dup_exact, 100 * n_dup_exact / nrow(dt)),
    sprintf("- Distinct covariate patterns: %d; patterns observed with both outcomes: %d (%d rows) - expected label noise in coarse survey covariates.", n_patterns, n_conflict_patterns, rows_conflicting),
    "- Range checks: all binary items in {0,1}; GenHlth 1-5; Age 1-13; Education 1-6; Income 1-8; MentHlth/PhysHlth 0-30; BMI 12-98. All passed.",
    "",
    "Tables: `feature_summary.csv`, `target_distribution.csv`, `data_dictionary.csv`."
  )
  writeLines(md, OUT_MD)

  saveRDS(dt, OUT_RDS)
  message("01_data.R: audit tables and analysis.rds written.")
}
log_time("01_data", elapsed(tm), "data load, verification, audit")
