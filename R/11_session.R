## =========================================================================
## 11_session.R
## Provenance: exact software versions, hardware, seeds, script hashes and
## stage timings -> outputs/logs/provenance.csv + session_info.txt
## =========================================================================
if (!nzchar(Sys.getenv("DML_ROOT"))) Sys.setenv(DML_ROOT = getwd())
source(file.path(Sys.getenv("DML_ROOT"), "R", "00_setup.R"))

tm <- t0()
sink(file.path(DIR_LOG, "session_info.txt"))
cat("R version:\n"); print(R.version)
cat("\nPlatform:\n"); print(Sys.info())
cat("\nLocale:\n"); print(Sys.getlocale())
cat("\nCPU:\n")
cpu <- tryCatch(readLines("/proc/cpuinfo"), error = function(e) "")
cat(unique(grep("^model name", cpu, value = TRUE)), "\n")
cat(paste("cores:", parallel::detectCores()), "\n")
cat("\nAttached packages:\n"); print(sessionInfo())
sink()

## Package versions of every package the pipeline touches
pkgs <- c("data.table", "tidymodels", "parsnip", "rsample", "recipes", "tune",
          "workflows", "yardstick", "dials", "finetune", "broom", "glmnet",
          "ranger", "xgboost", "nnet", "rpart", "RANN", "LiblineaR", "pROC",
          "PRROC", "ggplot2", "renv")
vtab <- data.table(package = pkgs, version = sapply(pkgs, function(p)
  as.character(utils::packageVersion(p))))
fwrite(vtab, file.path(DIR_LOG, "package_versions.csv"))

## SHA-256 of every pipeline script (bit-level provenance of the code)
scripts <- list.files(file.path(PROJ, "R"), pattern = "[.]R$", full.names = TRUE)
hashes <- sapply(scripts, function(f)
  substr(system2("sha256sum", shQuote(f), stdout = TRUE), 1, 64))
prov <- data.table(file = basename(scripts), sha256 = hashes,
                   bytes = file.size(scripts))
fwrite(prov, file.path(DIR_LOG, "script_hashes.csv"))

## Collect stage timings
tf <- timings_file()
if (file.exists(tf)) {
  tt <- fread(tf)
  fwrite(tt, file.path(DIR_LOG, "timings.csv"))
  message("11_session: stage timings (seconds):")
  print(tt[, .(stage, elapsed_secs, detail)])
}

## Configuration snapshot
fwrite(data.table(setting = c("SEED", "N_BOOT", "N_BOOT_SUB", "N_REPS", "N_FOLD",
                               "N_FOLD_TUNE", "R_version", "timestamp"),
                  value = c(SEED, N_BOOT, N_BOOT_SUB, N_REPS, N_FOLD, N_FOLD_TUNE,
                            paste0(R.version$major, ".", R.version$minor),
                            format(Sys.time(), "%Y-%m-%d %H:%M:%S"))),
      file.path(DIR_LOG, "run_config.csv"))

log_time("11_session", elapsed(tm), "provenance capture")
message("11_session.R done.")
