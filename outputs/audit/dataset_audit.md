# Data audit - CDC BRFSS 2015 Diabetes Health Indicators

- Source file: `diabetes_binary_health_indicators_BRFSS2015.csv`
- SHA-256: `19f367e3e3350768f0c144c5d73ee5b355f67a57eaaa86ca7bd8aec594d8b1d0`
- Origin: 2015 Behavioral Risk Factor Surveillance System (CDC), released
  through the UCI Machine Learning Repository (ID 891, CC BY 4.0) and the
  Kaggle mirror by A. Teboul; two independent mirrors matched by MD5 at download.
- Records: 253680; columns: 22 (1 outcome + 21 predictors).
- Missing values: 0 (fully coded survey-cleaned file).
- Outcome prevalence (diabetes or prediabetes): 13.93% (35346 positives).
- Exact duplicate rows (all 22 fields): 24206 (9.54%) - retained: they represent distinct respondents whose coarse survey answers coincide; removing them would misrepresent the sampling design.
- Distinct covariate patterns: 227908; patterns observed with both outcomes: 1566 (5218 rows) - expected label noise in coarse survey covariates.
- Range checks: all binary items in {0,1}; GenHlth 1-5; Age 1-13; Education 1-6; Income 1-8; MentHlth/PhysHlth 0-30; BMI 12-98. All passed.

Tables: `feature_summary.csv`, `target_distribution.csv`, `data_dictionary.csv`.
