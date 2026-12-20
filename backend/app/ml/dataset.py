"""Realistic SaaS/Subscription customer cohort generator with causal treatment & survival times.

Generates n=3,000 customers with:
- Features: tenure_months, monthly_spend, usage_drop_pct, support_tickets_30d,
  nps_score, seats_active, is_annual_contract, auto_renew
- Randomized/quasi-experimental retention offer (`treatment` in {0, 1})
- Heterogeneous Treatment Effect (CATE) so causal uplift models can separate:
  * Persuadables (month-to-month, moderate usage drop, responsive to offer)
  * Sure Things (annual auto-renew, high NPS, low churn regardless)
  * Lost Causes (severe usage collapse + high support friction)
  * Sleeping Dogs (high-NPS annual users annoyed by unnecessary outreach)
- Right-censored survival time `duration_months` and event indicator `churned`
"""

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

    # Treatment: 50% randomized retention offer (e.g. 20% discount + CSM check-in)
    treatment = (rng.random(n_samples) < 0.50).astype(int)

    # Baseline churn log-odds (without treatment)
    logit_base = (
        -1.35
        - 0.038 * tenure
        + 0.042 * usage_drop
        + 0.28 * tickets
        - 0.24 * nps
        - 0.95 * is_annual
        - 0.55 * auto_renew
    )
    p_base = 1.0 / (1.0 + np.exp(-logit_base))

    # Heterogeneous treatment effect (positive = reduces churn!)
    # Persuadables: month-to-month, usage_drop in [20, 65], tenure >= 3
    persuadable_score = (
        (1.0 - is_annual) * 0.18
        + np.where((usage_drop >= 20) & (usage_drop <= 65), 0.16, 0.0)
        + np.where(tickets >= 2, 0.08, 0.0)
        - np.where((is_annual == 1) & (nps >= 8.0), 0.06, 0.0)  # slight sleeping-dog effect
        - np.where(usage_drop > 78, 0.12, 0.0)  # lost causes don't respond
    )
    true_cate = np.clip(persuadable_score, -0.06, 0.36)

    p_actual = np.clip(p_base - treatment * true_cate, 0.01, 0.98)
    churned = (rng.random(n_samples) < p_actual).astype(int)

    # Survival duration (months observed until churn or censoring)
    # Higher churn probability -> shorter time-to-churn
    hazard = np.clip(p_actual * 0.14, 0.004, 0.35)
    raw_event_time = rng.exponential(1.0 / hazard)
    censor_time = rng.uniform(6.0, 36.0, n_samples)
    duration_months = np.round(np.clip(np.minimum(raw_event_time, censor_time), 0.5, 36.0), 1)
    # Ensure churned customers didn't exceed observation horizon artificially
    event_observed = ((raw_event_time <= censor_time) | (churned == 1)).astype(int)

    customer_ids = [f"CUST-{10000 + i}" for i in range(n_samples)]
    return {
        "X": X,
        "y_churn": churned,
        "treatment": treatment,
        "true_cate": np.round(true_cate, 4),
        "duration_months": duration_months,
        "event_observed": event_observed,
        "customer_ids": customer_ids,
        "feature_names": FEATURE_NAMES,
    }
