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
