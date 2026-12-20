"""Realistic SaaS/Subscription customer cohort generator for Survival & Churn Forecasting."""

from __future__ import annotations

import numpy as np

FEATURE_NAMES = [
    "tenure_months",
    "monthly_spend",
    "usage_drop_pct",
    "support_tickets_30d",
    "nps_score",
    "seats_active",
    "is_annual_contract",
    "auto_renew",
]


def generate_saas_cohort(n_samples: int = 3000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)

    tenure = np.clip(rng.exponential(16.0, n_samples) + 1.0, 1.0, 72.0)
    is_annual = (rng.random(n_samples) < 0.38).astype(float)
    auto_renew = np.where(is_annual == 1.0, (rng.random(n_samples) < 0.82), (rng.random(n_samples) < 0.55)).astype(float)
    seats = np.clip(rng.poisson(4.5, n_samples) + 1, 1, 40).astype(float)
    monthly_spend = np.round(np.clip(seats * rng.uniform(18.0, 42.0, n_samples) * (1.0 - 0.12 * is_annual), 19.0, 1800.0), 2)
    usage_drop = np.clip(rng.beta(2.0, 5.0, n_samples) * 100.0, 0.0, 95.0)
    tickets = np.clip(rng.poisson(1.1 + 0.03 * usage_drop, n_samples), 0, 15).astype(float)
    nps = np.clip(rng.normal(7.2 - 0.04 * usage_drop - 0.35 * tickets, 1.8), 0.0, 10.0)

    X = np.column_stack(
        [
            np.round(tenure, 1),
            monthly_spend,
            np.round(usage_drop, 1),
            tickets,
            np.round(nps, 1),
            seats,
            is_annual,
            auto_renew,
        ]
    )

    logit_churn = (
        -1.35
        - 0.038 * tenure
        + 0.044 * usage_drop
        + 0.29 * tickets
        - 0.25 * nps
        - 0.98 * is_annual
        - 0.56 * auto_renew
    )
    p_churn = np.clip(1.0 / (1.0 + np.exp(-logit_churn)), 0.01, 0.98)
    churned = (rng.random(n_samples) < p_churn).astype(int)

    hazard = np.clip(p_churn * 0.14, 0.004, 0.35)
    raw_event_time = rng.exponential(1.0 / hazard)
    censor_time = rng.uniform(6.0, 36.0, n_samples)
    duration_months = np.round(np.clip(np.minimum(raw_event_time, censor_time), 0.5, 36.0), 1)
    event_observed = ((raw_event_time <= censor_time) | (churned == 1)).astype(int)

    customer_ids = [f"CUST-{10000 + i}" for i in range(n_samples)]
    return {
        "X": X,
        "y_churn": churned,
        "duration_months": duration_months,
        "event_observed": event_observed,
        "customer_ids": customer_ids,
        "feature_names": FEATURE_NAMES,
    }
