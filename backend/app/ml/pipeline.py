"""End-to-end PulseChurn ML training, calibration, SHAP attribution, ROI simulation & PSI drift."""

from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.ml.dataset import FEATURE_NAMES, generate_saas_cohort
from app.ml.survival import build_survival_analysis
from app.ml.uplift import TLearnerUplift, XLearnerUplift, cross_validated_uplift_eval, segment_customer

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
BUNDLE_PATH = ARTIFACTS_DIR / "pulsechurn_bundle.joblib"
CARD_PATH = ARTIFACTS_DIR / "model_card.json"

_lock = threading.Lock()
_cache: tuple[dict[str, Any], dict[str, Any]] | None = None


def train_and_save() -> dict[str, Any]:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    ds = generate_saas_cohort(n_samples=3000, seed=42)
    X, y = ds["X"], ds["y_churn"]
    treatment = ds["treatment"]
    durations, events = ds["duration_months"], ds["event_observed"]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    candidates = {
        "logistic_regression": Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, random_state=42))]),
        "random_forest": RandomForestClassifier(n_estimators=160, max_depth=8, random_state=42, n_jobs=-1),
        "hist_gradient_boosting": HistGradientBoostingClassifier(max_depth=5, learning_rate=0.06, max_iter=150, random_state=42),
    }

    comparison = []
    best_name = ""
    best_auc = -1.0
    best_oof_probs = None

    for name, model in candidates.items():
        oof = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]
        auc = float(roc_auc_score(y, oof))
        pr_auc = float(average_precision_score(y, oof))
        brier = float(brier_score_loss(y, oof))
        comparison.append(
            {"model": name, "cv_roc_auc": round(auc, 4), "cv_pr_auc": round(pr_auc, 4), "brier_score": round(brier, 4)}
        )
        if auc > best_auc:
            best_auc = auc
            best_name = name
            best_oof_probs = oof

    # Calibrate best model with Isotonic Regression
    calibrated = CalibratedClassifierCV(candidates[best_name], method="isotonic", cv=5)
    cal_oof = cross_val_predict(calibrated, X, y, cv=cv, method="predict_proba")[:, 1]
    cal_brier = float(brier_score_loss(y, cal_oof))
    calibrated.fit(X, y)

    prob_true, prob_pred = calibration_curve(y, cal_oof, n_bins=8, strategy="uniform")
    cal_curve = [
        {"predicted": round(float(p), 3), "observed": round(float(t), 3)}
        for t, p in zip(prob_true, prob_pred)
    ]

    # Survival Analysis (Kaplan-Meier + C-index)
    survival_summary = build_survival_analysis(X, durations, events, cal_oof)

    # Causal Uplift Modeling (T-Learner vs X-Learner)
    uplift_eval = cross_validated_uplift_eval(X, treatment, y)
    uplift_model = (
        XLearnerUplift().fit(X, treatment, y)
        if uplift_eval["selected_model"] == "x_learner"
        else TLearnerUplift().fit(X, treatment, y)
    )

    oof_cate = uplift_eval["oof_cate"]
    segments = [segment_customer(float(p), float(c)) for p, c in zip(cal_oof, oof_cate)]
    seg_counts = {s: segments.count(s) for s in ("Persuadable", "Sure Thing", "Lost Cause", "Sleeping Dog")}

    # Store top customer sample records for instant Customer Explorer UI
    customers = []
    for i in range(120):
        customers.append(
            {
                "customer_id": ds["customer_ids"][i],
                "tenure_months": float(X[i, 0]),
                "monthly_spend": float(X[i, 1]),
                "usage_drop_pct": float(X[i, 2]),
                "support_tickets_30d": int(X[i, 3]),
                "nps_score": float(X[i, 4]),
                "seats_active": int(X[i, 5]),
                "contract": "Annual" if X[i, 6] == 1.0 else "Monthly",
                "churn_prob": round(float(cal_oof[i]), 4),
                "uplift_cate": round(float(oof_cate[i]), 4),
                "segment": segments[i],
                "annual_value": round(float(X[i, 1] * 12.0), 2),
            }
        )

    bundle = {
        "version": "pc-ml-v1.0.0",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "churn_model": calibrated,
        "uplift_model": uplift_model,
        "X_ref": X,
        "cal_probs_ref": cal_oof,
        "cate_ref": oof_cate,
        "customers": customers,
        "baseline_means": [round(float(v), 2) for v in np.mean(X, axis=0)],
    }
    joblib.dump(bundle, BUNDLE_PATH, compress=3)

    card = {
        "model_version": bundle["version"],
        "trained_at": bundle["trained_at"],
        "cohort_size": int(len(X)),
        "churn_rate_pct": round(float(np.mean(y) * 100.0), 2),
        "churn_classifier": {
            "selected_model": best_name,
            "calibration_method": "isotonic",
            "cv_roc_auc": round(best_auc, 4),
            "cv_pr_auc": round(float(average_precision_score(y, cal_oof)), 4),
            "raw_brier": round(float(brier_score_loss(y, best_oof_probs)), 4),
            "calibrated_brier": round(cal_brier, 4),
            "model_comparison": comparison,
            "calibration_curve": cal_curve,
        },
        "survival_analysis": survival_summary,
        "causal_uplift": {
            "selected_model": uplift_eval["selected_model"],
            "t_learner_auuc": uplift_eval["t_learner_auuc"],
            "x_learner_auuc": uplift_eval["x_learner_auuc"],
            "overall_ate_pct": uplift_eval["qini"]["overall_ate_pct"],
            "qini_curve": uplift_eval["qini"]["curve"],
            "segment_counts": seg_counts,
        },
    }
    CARD_PATH.write_text(json.dumps(card, indent=2), encoding="utf-8")
    return card


def ensure_loaded(force: bool = False) -> tuple[dict[str, Any], dict[str, Any]]:
    global _cache
    with _lock:
        if not force and _cache is not None:
            return _cache
        if not BUNDLE_PATH.exists() or not CARD_PATH.exists():
            card = train_and_save()
            bundle = joblib.load(BUNDLE_PATH)
        else:
            bundle = joblib.load(BUNDLE_PATH)
            card = json.loads(CARD_PATH.read_text(encoding="utf-8"))
        _cache = (bundle, card)
        return _cache


def explain_customer_shap(customer_idx: int) -> dict[str, Any]:
    bundle, _ = ensure_loaded()
    X = bundle["X_ref"]
    model = bundle["churn_model"]
    x_vec = X[customer_idx].copy()
    bg_mean = np.mean(X, axis=0)
    base_prob = float(model.predict_proba(bg_mean.reshape(1, -1))[0, 1])
    pred_prob = float(model.predict_proba(x_vec.reshape(1, -1))[0, 1])

    deltas = []
    for i in range(len(FEATURE_NAMES)):
        p_on = bg_mean.copy()
        p_on[i] = x_vec[i]
        d_bg = float(model.predict_proba(p_on.reshape(1, -1))[0, 1]) - base_prob
        p_off = x_vec.copy()
        p_off[i] = bg_mean[i]
        d_x = pred_prob - float(model.predict_proba(p_off.reshape(1, -1))[0, 1])
        deltas.append(0.5 * (d_bg + d_x))

    s = sum(deltas)
    if abs(s) > 1e-6:
        scale = (pred_prob - base_prob) / s
        deltas = [d * scale for d in deltas]

    items = [
        {"feature": f, "value": round(float(v), 2), "shap_contribution": round(float(d), 4)}
        for f, v, d in zip(FEATURE_NAMES, x_vec, deltas)
    ]
    items.sort(key=lambda d: abs(d["shap_contribution"]), reverse=True)
    return {
        "customer_id": bundle["customers"][customer_idx]["customer_id"],
        "base_churn_prob": round(base_prob, 4),
        "predicted_churn_prob": round(pred_prob, 4),
        "uplift_cate": bundle["customers"][customer_idx]["uplift_cate"],
        "segment": bundle["customers"][customer_idx]["segment"],
        "contributions": items,
    }


def simulate_retention_roi(budget: float, offer_cost: float = 45.0, ltv_months: int = 12) -> dict[str, Any]:
    """Compare Causal Uplift targeting vs. Naive High-Churn targeting under a fixed budget."""
    bundle, _ = ensure_loaded()
    X = bundle["X_ref"]
    probs = bundle["cal_probs_ref"]
    cates = bundle["cate_ref"]
    ltv = X[:, 1] * ltv_months

    max_targets = min(len(X), max(1, int(budget // max(offer_cost, 1.0))))
    total_spend = round(max_targets * offer_cost, 2)

    # Strategy A: Causal Uplift (maximize expected retained LTV = CATE * LTV)
    uplift_order = np.argsort(-(cates * ltv))[:max_targets]
    uplift_retained = float(np.sum(np.maximum(cates[uplift_order], 0.0)))
    uplift_saved_rev = float(np.sum(np.maximum(cates[uplift_order], 0.0) * ltv[uplift_order]))

    # Strategy B: Naive (target highest churn probability)
    naive_order = np.argsort(-probs)[:max_targets]
    naive_retained = float(np.sum(np.maximum(cates[naive_order], 0.0)))
    naive_saved_rev = float(np.sum(np.maximum(cates[naive_order], 0.0) * ltv[naive_order]))

    return {
        "budget": budget,
        "offer_cost": offer_cost,
        "customers_targeted": max_targets,
        "total_spend": total_spend,
        "uplift_strategy": {
            "expected_customers_saved": round(uplift_retained, 1),
            "expected_revenue_saved": round(uplift_saved_rev, 2),
            "net_roi_dollars": round(uplift_saved_rev - total_spend, 2),
        },
        "naive_high_churn_strategy": {
            "expected_customers_saved": round(naive_retained, 1),
            "expected_revenue_saved": round(naive_saved_rev, 2),
            "net_roi_dollars": round(naive_saved_rev - total_spend, 2),
        },
        "incremental_lift_dollars": round(uplift_saved_rev - naive_saved_rev, 2),
    }
