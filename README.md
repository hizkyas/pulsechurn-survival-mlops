# PulseChurn — Survival Analysis, Calibration & Churn Intelligence Platform

[![CI](https://github.com/hizkyas/pulsechurn-survival-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/hizkyas/pulsechurn-survival-mlops/actions/workflows/ci.yml)
[![CD](https://github.com/hizkyas/pulsechurn-survival-mlops/actions/workflows/cd.yml/badge.svg)](https://github.com/hizkyas/pulsechurn-survival-mlops/actions/workflows/cd.yml)
[![CodeQL](https://github.com/hizkyas/pulsechurn-survival-mlops/actions/workflows/codeql.yml/badge.svg)](https://github.com/hizkyas/pulsechurn-survival-mlops/actions/workflows/codeql.yml)

PulseChurn is an enterprise Data Science & MLOps platform combining **Kaplan-Meier Survival Analysis**, **Standardized Hazard Ratios**, **Isotonic Probability Calibration**, **90% Conformal Uncertainty Bands**, **K-Means + Isolation Forest Segmentation**, **2-Sample KS Data Drift Monitoring**, and **per-customer SHAP explainability**.

## Data Science & MLOps Architecture

- **Survival Analysis & Hazard Ratios (`backend/app/ml/survival.py`):** Product-limit Kaplan-Meier survival curves $S(t)$ stratified by contract type and risk tier, Harrell's **Concordance Index (C-index)**, and standardized hazard ratios $\exp(\beta)$.
- **Calibrated Churn + Conformal Uncertainty (`backend/app/ml/pipeline.py`):** Benchmarks `LogisticRegression`, `RandomForestClassifier`, and `HistGradientBoostingClassifier` (`ROC-AUC`, `PR-AUC`, `Brier Score`), applies **Isotonic Calibration**, and attaches 90% conformal prediction intervals `[ci_low, ci_high]` to every account's ARR-at-Risk forecast.
- **Batch CSV Scoring & 2-Sample KS Drift (`POST /api/v1/batch-score`):** Scores uploaded customer CSVs and runs Kolmogorov-Smirnov distribution drift tests per feature against the training baseline.
- **Cost-Weighted Threshold Optimizer (`POST /api/v1/simulate-threshold`):** Simulates net ARR protected vs. outreach cost across alert thresholds.
- **Production Infrastructure:** Kubernetes Helm chart with HPA (`k8s/pulsechurn/`), GHCR CD (`cd.yml`), CodeQL SAST, Dependabot, `k6` load test (`loadtests/k6_churn.js`), Grafana dashboard (`observability/grafana-dashboard.json`), and Render/Vercel configs.

## Quick Start

```bash
# Backend
cd backend && python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000

# Frontend
cd frontend && npm install && npm run dev
```

## Production Configuration, Intended Use & Limitations

- **Split & Preprocessing Hygiene:** `train_and_save()` uses a stratified 80/20 train/test split (`split_strategy: "stratified_80_20_train_test"`). Model selection, isotonic calibration, conformal quantiles, `StandardScaler`, `KMeans`, and `IsolationForest` are fit strictly on the training split, with held-out `test_roc_auc`, `test_pr_auc`, and `test_brier` recorded in `model_card.json`.
- **Artifact Compatibility:** `ensure_loaded()` validates `version` and `feature_names` on `.joblib` load and retrains cleanly if a stale schema is detected.
- **Admin Endpoint Protection:** Set `ADMIN_API_KEY` (>= 16 chars; required when `ENVIRONMENT=production`) to protect `POST /api/v1/retrain`, `POST /api/v1/retrain/challenger`, and `/api/v1/webhooks` (`X-Admin-Key` or `Authorization: Bearer`).
- **Batch CSV Limits & Configurable Drift:** `POST /api/v1/batch-score` enforces `MAX_BATCH_UPLOAD_BYTES` (default 5 MB), `MAX_BATCH_ROWS` (default 10,000), and finite-number validation (rejecting missing/empty/NaN/Inf values). KS drift thresholds are configurable via `DRIFT_P_VALUE_THRESHOLD` (default `0.05`) and `DRIFT_KS_STAT_THRESHOLD` (default `0.15`); batches with `< 5` rows mark `sample_size_sufficient: false`.
- **Intended Use & Limitations:** The built-in cohort is a **synthetic** SaaS dataset (`synthetic_data: true`) for demonstration and MLOps validation. Churn probabilities, hazard ratios, and SHAP attributions capture **predictive associations**, not causal effects of interventions.
