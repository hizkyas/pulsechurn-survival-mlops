"""Causal Uplift Modeling: T-Learner & X-Learner CATE estimation + Qini / AUUC evaluation."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import KFold


class TLearnerUplift:
    """Two-model T-Learner: CATE(x) = P(churn | x, T=0) - P(churn | x, T=1)."""

    def __init__(self) -> None:
        self.mu0 = HistGradientBoostingClassifier(max_depth=4, learning_rate=0.06, max_iter=120, random_state=42)
        self.mu1 = HistGradientBoostingClassifier(max_depth=4, learning_rate=0.06, max_iter=120, random_state=42)

    def fit(self, X: np.ndarray, treatment: np.ndarray, y_churn: np.ndarray) -> "TLearnerUplift":
        m0 = treatment == 0
        m1 = treatment == 1
        self.mu0.fit(X[m0], y_churn[m0])
        self.mu1.fit(X[m1], y_churn[m1])
        return self

    def predict_cate(self, X: np.ndarray) -> np.ndarray:
        p0 = self.mu0.predict_proba(X)[:, 1]
        p1 = self.mu1.predict_proba(X)[:, 1]
        return p0 - p1  # positive = treatment reduces churn probability


class XLearnerUplift:
    """Künzel et al. X-Learner for heterogeneous causal uplift."""

    def __init__(self) -> None:
        self.mu0 = HistGradientBoostingClassifier(max_depth=4, learning_rate=0.06, max_iter=120, random_state=42)
        self.mu1 = HistGradientBoostingClassifier(max_depth=4, learning_rate=0.06, max_iter=120, random_state=42)
        self.tau0 = HistGradientBoostingRegressor(max_depth=4, learning_rate=0.05, max_iter=100, random_state=42)
        self.tau1 = HistGradientBoostingRegressor(max_depth=4, learning_rate=0.05, max_iter=100, random_state=42)
        self.propensity = 0.5

    def fit(self, X: np.ndarray, treatment: np.ndarray, y_churn: np.ndarray) -> "XLearnerUplift":
        m0 = treatment == 0
        m1 = treatment == 1
        self.propensity = float(np.mean(treatment))
        self.mu0.fit(X[m0], y_churn[m0])
        self.mu1.fit(X[m1], y_churn[m1])

        # Imputed treatment effects (churn reduction)
        d1 = self.mu0.predict_proba(X[m1])[:, 1] - y_churn[m1]
        d0 = y_churn[m0] - self.mu1.predict_proba(X[m0])[:, 1]

        self.tau1.fit(X[m1], d1)
        self.tau0.fit(X[m0], d0)
        return self

    def predict_cate(self, X: np.ndarray) -> np.ndarray:
        g = self.propensity
        return g * self.tau0.predict(X) + (1.0 - g) * self.tau1.predict(X)


def compute_qini_curve(y_churn: np.ndarray, treatment: np.ndarray, cate: np.ndarray, n_bins: int = 10) -> dict[str, Any]:
    """Compute cumulative Qini uplift curve (incremental customers retained vs random targeting)."""
    order = np.argsort(-cate)
    y_ord = y_churn[order]
    t_ord = treatment[order]
    n = len(y_ord)

    total_t = max(int(np.sum(t_ord == 1)), 1)
    # Overall ATE in churn reduction
    overall_uplift = float(np.mean(y_ord[t_ord == 0]) - np.mean(y_ord[t_ord == 1]))

    points = [{"pct_targeted": 0, "model_uplift": 0.0, "random_uplift": 0.0}]
    auuc = 0.0
    prev_m = 0.0

    for b in range(1, n_bins + 1):
        k = int(round(n * (b / n_bins)))
        sub_y = y_ord[:k]
        sub_t = t_ord[:k]
        n_t = int(np.sum(sub_t == 1))
        n_c = int(np.sum(sub_t == 0))
        if n_t > 0 and n_c > 0:
            # Incremental retained = N_t * (rate_c - rate_t) scaled as % of cohort
            rate_c = float(np.mean(sub_y[sub_t == 0]))
            rate_t = float(np.mean(sub_y[sub_t == 1]))
            inc_retained_pct = ((rate_c - rate_t) * n_t / total_t) * 100.0
        else:
            inc_retained_pct = 0.0
        rand_pct = (b / n_bins) * overall_uplift * 100.0
        auuc += 0.5 * (prev_m + inc_retained_pct) * (1.0 / n_bins)
        prev_m = inc_retained_pct
        points.append(
            {
                "pct_targeted": int(b * 100 / n_bins),
                "model_uplift": round(inc_retained_pct, 2),
                "random_uplift": round(rand_pct, 2),
            }
        )

    return {"auuc": round(float(auuc), 3), "overall_ate_pct": round(overall_uplift * 100.0, 2), "curve": points}


def segment_customer(base_churn_prob: float, cate: float) -> str:
    if cate >= 0.08:
        return "Persuadable"
    if cate <= -0.02:
        return "Sleeping Dog"
    if base_churn_prob >= 0.55:
        return "Lost Cause"
    return "Sure Thing"


def cross_validated_uplift_eval(X: np.ndarray, treatment: np.ndarray, y_churn: np.ndarray) -> dict[str, Any]:
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    t_oof = np.zeros(len(y_churn))
    x_oof = np.zeros(len(y_churn))

    for tr, va in kf.split(X):
        tl = TLearnerUplift().fit(X[tr], treatment[tr], y_churn[tr])
        xl = XLearnerUplift().fit(X[tr], treatment[tr], y_churn[tr])
        t_oof[va] = tl.predict_cate(X[va])
        x_oof[va] = xl.predict_cate(X[va])

    q_t = compute_qini_curve(y_churn, treatment, t_oof)
    q_x = compute_qini_curve(y_churn, treatment, x_oof)
    selected = "x_learner" if q_x["auuc"] >= q_t["auuc"] else "t_learner"

    return {
        "selected_model": selected,
        "t_learner_auuc": q_t["auuc"],
        "x_learner_auuc": q_x["auuc"],
        "qini": q_x if selected == "x_learner" else q_t,
        "oof_cate": x_oof if selected == "x_learner" else t_oof,
    }
