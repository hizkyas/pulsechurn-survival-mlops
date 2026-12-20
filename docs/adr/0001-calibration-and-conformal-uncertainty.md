# ADR 0001: Isotonic Calibration + Split Conformal Prediction Bands

- **Status:** Accepted
- **Date:** 2026-12-20

## Context
Revenue-at-Risk ($ARR \times P(\text{churn})$) calculations require well-calibrated probabilities, not just high ROC-AUC ranking, plus uncertainty bounds for executive forecasting.

## Decision
Wrap the cross-validated `HistGradientBoostingClassifier` in 5-fold **Isotonic Calibration** (`CalibratedClassifierCV`) and compute an out-of-fold 90% conformal residual quantile (`|y - p|`) for per-account prediction intervals `[ci_low, ci_high]`.
