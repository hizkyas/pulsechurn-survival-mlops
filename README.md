# PulseChurn — Survival Analysis, Calibration & Causal Uplift Studio

[![CI](https://github.com/hizkyas/pulsechurn-causal-uplift/actions/workflows/ci.yml/badge.svg)](https://github.com/hizkyas/pulsechurn-causal-uplift/actions/workflows/ci.yml)
[![CodeQL](https://github.com/hizkyas/pulsechurn-causal-uplift/actions/workflows/codeql.yml/badge.svg)](https://github.com/hizkyas/pulsechurn-causal-uplift/actions/workflows/codeql.yml)

PulseChurn goes beyond standard binary churn classifiers by combining **Kaplan-Meier Survival Analysis**, **Isotonic Probability Calibration**, **Causal Uplift Modeling (T-Learner & X-Learner)**, **Qini / AUUC ROI Optimization**, and **per-customer SHAP explainability** in a full-stack Next.js + FastAPI studio.

## Data Science Methodology

- **Survival Analysis (`backend/app/ml/survival.py`):** Exact product-limit Kaplan-Meier survival curves $S(t)$ stratified by contract type and risk tier, plus Harrell's **Concordance Index (C-index)** on right-censored SaaS cohort data (`n=3,000`).
- **Causal Uplift Modeling (`backend/app/ml/uplift.py`):** Benchmarks **T-Learner** vs. **X-Learner** (`HistGradientBoosting`) via 5-fold CV, evaluates **Qini / AUUC** curves, and segments customers into **Persuadables**, **Sure Things**, **Lost Causes**, and **Sleeping Dogs**—proving causal targeting beats naive high-churn targeting in net ROI.
- **Probability Calibration & Benchmarking (`backend/app/ml/pipeline.py`):** Compares `LogisticRegression`, `RandomForestClassifier`, and `HistGradientBoostingClassifier` (`ROC-AUC`, `PR-AUC`, `Brier Score`), applies **Isotonic Calibration**, and computes per-customer **SHAP** churn drivers.

## Quick Start

```bash
# Backend
cd backend && python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000

# Frontend
cd frontend && npm install && npm run dev
```

Open `http://localhost:3000` to explore **Causal Uplift & ROI**, **Survival Analysis**, **Calibration & Benchmarks**, and **Customer SHAP Explorer**.
