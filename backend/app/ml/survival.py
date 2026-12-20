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
        "cohort_heatmap": build_cohort_retention_heatmap(X, durations, events),
        "curves": {
            "overall": km_overall,
            "annual_contract": km_annual,
            "monthly_contract": km_monthly,
            "high_risk": km_high,
            "low_risk": km_low,
        },
    }


def build_cohort_retention_heatmap(X: np.ndarray, durations: np.ndarray, events: np.ndarray) -> list[dict[str, Any]]:
    """Build Signup Tenure Cohort x Month 1..12 retention % matrix."""
    cohorts = [
        ("New (1–6 mo)", X[:, 0] <= 6),
        ("Growing (7–15 mo)", (X[:, 0] > 6) & (X[:, 0] <= 15)),
        ("Established (16–30 mo)", (X[:, 0] > 15) & (X[:, 0] <= 30)),
        ("Enterprise (30+ mo)", X[:, 0] > 30),
    ]
    horizons = [1, 3, 6, 9, 12]
    rows = []
    for label, mask in cohorts:
        if int(np.sum(mask)) == 0:
            continue
        d_sub = durations[mask]
        e_sub = events[mask]
        entry: dict[str, Any] = {"cohort": label, "size": int(np.sum(mask))}
        for m in horizons:
            # Retained at month m = survived past m OR censored after m
            churned_by_m = np.sum((e_sub == 1) & (d_sub <= m))
            ret_pct = (1.0 - float(churned_by_m) / float(len(d_sub))) * 100.0
            entry[f"m{m}"] = round(ret_pct, 1)
        rows.append(entry)
    return rows


def predict_individual_survival_curve(
    base_churn_prob: float,
    is_annual: bool,
    horizon_months: int = 24,
) -> dict[str, Any]:
    """Generate per-account 24-month discrete-time survival curve S_i(t) from calibrated hazard."""
    # Convert 12-month calibrated probability into monthly hazard rate h_m, with contract decay shape
    p12 = float(np.clip(base_churn_prob, 0.01, 0.97))
    base_monthly_h = 1.0 - (1.0 - p12) ** (1.0 / 12.0)

    survival = 1.0
    curve = [{"month": 0, "survival_prob": 1.0}]
    median_month = None

    for m in range(1, horizon_months + 1):
        # Early months carry slightly higher hazard for monthly contracts; annual contracts spike near renewal (m=12, 24)
        if is_annual:
            shape = 1.35 if m in (12, 24) else 0.72
        else:
            shape = 1.15 if m <= 6 else 0.92
        h_t = float(np.clip(base_monthly_h * shape, 0.001, 0.55))
        survival *= 1.0 - h_t
        if median_month is None and survival <= 0.5:
            median_month = m
        curve.append({"month": m, "survival_prob": round(float(survival), 4)})

    return {
        "horizon_months": horizon_months,
        "median_remaining_months": median_month,
        "survival_12m": curve[12]["survival_prob"],
        "survival_24m": curve[24]["survival_prob"],
        "curve": curve,
    }
