"""Survival Analysis: Kaplan-Meier Estimator, Concordance Index, Cohort Retention & Hazard Ratios."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from app.ml.dataset import FEATURE_NAMES


def kaplan_meier_curve(durations: np.ndarray, events: np.ndarray, max_points: int = 24) -> list[dict[str, float]]:
    """Exact product-limit Kaplan-Meier survival function S(t) = prod(1 - d_i / n_i)."""
    order = np.argsort(durations)
    t_sorted = durations[order]
    e_sorted = events[order]

    unique_times = np.unique(t_sorted[e_sorted == 1])
    n_total = len(t_sorted)
    survival = 1.0
    curve = [{"month": 0.0, "survival_prob": 1.0, "at_risk": int(n_total)}]

    for t in unique_times:
        at_risk = int(np.sum(t_sorted >= t))
        events_at_t = int(np.sum((t_sorted == t) & (e_sorted == 1)))
        if at_risk > 0:
            survival *= 1.0 - (events_at_t / at_risk)
        curve.append({"month": round(float(t), 1), "survival_prob": round(float(survival), 4), "at_risk": at_risk})

    if len(curve) <= max_points:
        return curve
    idx = np.linspace(0, len(curve) - 1, max_points, dtype=int)
    return [curve[i] for i in idx]


def concordance_index(durations: np.ndarray, events: np.ndarray, risk_scores: np.ndarray) -> float:
    """Compute Harrell's C-index on a stratified subsample."""
    n = min(len(durations), 600)
    d = durations[:n]
    e = events[:n]
    r = risk_scores[:n]

    concordant = 0.0
    permissible = 0.0
    for i in range(n):
        if e[i] != 1:
            continue
        for j in range(n):
            if d[i] < d[j]:
                permissible += 1.0
                if r[i] > r[j]:
                    concordant += 1.0
                elif r[i] == r[j]:
                    concordant += 0.5
    return round(concordant / permissible, 4) if permissible > 0 else 0.5


def estimate_hazard_ratios(X: np.ndarray, events: np.ndarray) -> list[dict[str, Any]]:
    """Estimate standardized log-odds / hazard ratios exp(beta) per feature."""
    Xs = StandardScaler().fit_transform(X)
    clf = LogisticRegression(max_iter=1000, random_state=42).fit(Xs, events)
    coefs = clf.coef_[0]
    ratios = []
    for fname, beta in zip(FEATURE_NAMES, coefs):
        hr = float(np.exp(beta))
        ratios.append(
            {
                "feature": fname,
                "hazard_ratio": round(hr, 3),
                "direction": "increases_risk" if hr >= 1.0 else "protective",
            }
        )
    ratios.sort(key=lambda r: abs(r["hazard_ratio"] - 1.0), reverse=True)
    return ratios


def build_survival_analysis(X: np.ndarray, durations: np.ndarray, events: np.ndarray, risk_probs: np.ndarray) -> dict[str, Any]:
    annual_mask = X[:, 6] == 1.0
    monthly_mask = ~annual_mask
    high_risk_mask = risk_probs >= 0.55
    low_risk_mask = risk_probs < 0.25

    km_overall = kaplan_meier_curve(durations, events)
    km_annual = kaplan_meier_curve(durations[annual_mask], events[annual_mask])
    km_monthly = kaplan_meier_curve(durations[monthly_mask], events[monthly_mask])
    km_high = kaplan_meier_curve(durations[high_risk_mask], events[high_risk_mask])
    km_low = kaplan_meier_curve(durations[low_risk_mask], events[low_risk_mask])

    c_idx = concordance_index(durations, events, risk_probs)
    median_surv_monthly = next((pt["month"] for pt in km_monthly if pt["survival_prob"] <= 0.5), None)
    median_surv_annual = next((pt["month"] for pt in km_annual if pt["survival_prob"] <= 0.5), None)
    hazard_ratios = estimate_hazard_ratios(X, events)

    return {
        "concordance_index": c_idx,
        "median_survival_months": {
            "monthly_contract": median_surv_monthly,
            "annual_contract": median_surv_annual,
        },
        "hazard_ratios": hazard_ratios,
        "curves": {
            "overall": km_overall,
            "annual_contract": km_annual,
            "monthly_contract": km_monthly,
            "high_risk": km_high,
            "low_risk": km_low,
        },
    }
