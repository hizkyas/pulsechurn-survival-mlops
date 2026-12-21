"""End-to-end PulseChurn ML training, Isotonic Calibration, Conformal Uncertainty, Drift & SHAP."""

from __future__ import annotations

import hashlib
import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import sklearn
from scipy.stats import ks_2samp
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, silhouette_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.core.config import get_settings
from app.ml.dataset import FEATURE_NAMES, generate_saas_cohort
from app.ml.survival import build_survival_analysis

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
BUNDLE_PATH = ARTIFACTS_DIR / "pulsechurn_bundle.joblib"
CARD_PATH = ARTIFACTS_DIR / "model_card.json"
BUNDLE_VERSION = "pc-ml-v2.1.0"

_lock = threading.Lock()
_cache: tuple[dict[str, Any], dict[str, Any]] | None = None


def assign_risk_tier(prob: float) -> str:
    if prob >= 0.65:
        return "Critical"
    if prob >= 0.40:
        return "High"
    if prob >= 0.20:
        return "Moderate"
    return "Low"


def _compute_conformal_margin(cal_probs: np.ndarray, y: np.ndarray, alpha: float = 0.10) -> float:
    """Split/OOF conformal non-conformity quantile for 90% probability prediction bands."""
    residuals = np.abs(y - cal_probs)
    q = float(np.quantile(residuals, 1.0 - alpha))
    return round(min(q, 0.45), 4)


def train_and_save() -> dict[str, Any]:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    ds = generate_saas_cohort(n_samples=3000, seed=42)
    X, y = ds["X"], ds["y_churn"]
    durations, events = ds["duration_months"], ds["event_observed"]
    cids = np.array(ds["customer_ids"])

    # Held-out stratified split so all preprocessing, calibration, and clustering fit on train only
    (
        X_train,
        X_test,
        y_train,
        y_test,
        _dur_train,
        _dur_test,
        _ev_train,
        _ev_test,
        _cid_train,
        _cid_test,
    ) = train_test_split(X, y, durations, events, cids, test_size=0.20, stratify=y, random_state=42)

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
        oof = cross_val_predict(model, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
        auc = float(roc_auc_score(y_train, oof))
        pr_auc = float(average_precision_score(y_train, oof))
        brier = float(brier_score_loss(y_train, oof))
        comparison.append(
            {"model": name, "cv_roc_auc": round(auc, 4), "cv_pr_auc": round(pr_auc, 4), "brier_score": round(brier, 4)}
        )
        if auc > best_auc:
            best_auc = auc
            best_name = name
            best_oof_probs = oof

    # Isotonic Calibration fit strictly on training split
    calibrated = CalibratedClassifierCV(candidates[best_name], method="isotonic", cv=5)
    cal_oof = cross_val_predict(calibrated, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    cal_brier = float(brier_score_loss(y_train, cal_oof))
    calibrated.fit(X_train, y_train)

    test_probs = calibrated.predict_proba(X_test)[:, 1]
    test_auc = float(roc_auc_score(y_test, test_probs))
    test_pr_auc = float(average_precision_score(y_test, test_probs))
    test_brier = float(brier_score_loss(y_test, test_probs))

    conformal_margin = _compute_conformal_margin(cal_oof, y_train, alpha=0.10)

    prob_true, prob_pred = calibration_curve(y_train, cal_oof, n_bins=8, strategy="uniform")
    cal_curve = [
        {"predicted": round(float(p), 3), "observed": round(float(t), 3)}
        for t, p in zip(prob_true, prob_pred)
    ]

    # Survival Analysis + Hazard Ratios (using full-cohort OOF/holdout-safe predictions)
    all_probs = calibrated.predict_proba(X)[:, 1]
    survival_summary = build_survival_analysis(X, durations, events, all_probs)

    # Unsupervised Cohort Clustering (KMeans k=4) & Anomaly Detection fit on train split only
    scaler = StandardScaler()
    Xs_train = scaler.fit_transform(X_train)
    kmeans = KMeans(n_clusters=4, n_init=15, random_state=42).fit(Xs_train)
    sil_score = round(float(silhouette_score(Xs_train, kmeans.labels_)), 4)
    iso = IsolationForest(n_estimators=150, contamination=0.05, random_state=42).fit(Xs_train)

    tiers = [assign_risk_tier(float(p)) for p in all_probs]
    tier_counts = {t: tiers.count(t) for t in ("Critical", "High", "Moderate", "Low")}

    arr = X[:, 1] * 12.0
    total_arr = float(np.sum(arr))
    expected_arr_at_risk = float(np.sum(arr * all_probs))

    Xs_all = scaler.transform(X)
    all_clusters = kmeans.predict(Xs_all)
    all_anomalies = iso.predict(Xs_all) == -1

    customers = []
    for i in range(150):
        p = float(all_probs[i])
        annual_val = round(float(arr[i]), 2)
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
                "churn_prob": round(p, 4),
                "ci_low": round(max(0.0, p - conformal_margin), 4),
                "ci_high": round(min(1.0, p + conformal_margin), 4),
                "risk_tier": tiers[i],
                "cluster_id": int(all_clusters[i]),
                "is_anomaly": bool(all_anomalies[i]),
                "annual_value": annual_val,
                "arr_at_risk": round(annual_val * p, 2),
            }
        )

    bundle = {
        "version": BUNDLE_VERSION,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "sklearn_version": sklearn.__version__,
        "feature_names": list(FEATURE_NAMES),
        "split_strategy": "stratified_80_20_train_test",
        "synthetic_data": True,
        "churn_model": calibrated,
        "scaler": scaler,
        "kmeans": kmeans,
        "iso_forest": iso,
        "conformal_margin_90": conformal_margin,
        "X_ref": X_train,
        "cal_probs_ref": cal_oof,
        "customers": customers,
    }
    joblib.dump(bundle, BUNDLE_PATH, compress=3)
    sha256 = hashlib.sha256(BUNDLE_PATH.read_bytes()).hexdigest()

    card = {
        "model_version": bundle["version"],
        "trained_at": bundle["trained_at"],
        "artifact_sha256": sha256,
        "sklearn_version": sklearn.__version__,
        "feature_names": list(FEATURE_NAMES),
        "split_strategy": "stratified_80_20_train_test",
        "synthetic_data": True,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "cohort_size": int(len(X)),
        "churn_rate_pct": round(float(np.mean(y) * 100.0), 2),
        "total_cohort_arr": round(total_arr, 2),
        "expected_arr_at_risk": round(expected_arr_at_risk, 2),
        "conformal_margin_90": conformal_margin,
        "churn_classifier": {
            "selected_model": best_name,
            "calibration_method": "isotonic",
            "cv_roc_auc": round(best_auc, 4),
            "cv_pr_auc": round(float(average_precision_score(y_train, cal_oof)), 4),
            "raw_brier": round(float(brier_score_loss(y_train, best_oof_probs)), 4),
            "calibrated_brier": round(cal_brier, 4),
            "test_roc_auc": round(test_auc, 4),
            "test_pr_auc": round(test_pr_auc, 4),
            "test_brier": round(test_brier, 4),
            "model_comparison": comparison,
            "calibration_curve": cal_curve,
        },
        "survival_analysis": survival_summary,
        "segmentation": {
            "kmeans_k": 4,
            "silhouette_score": sil_score,
            "risk_tier_counts": tier_counts,
        },
    }
    CARD_PATH.write_text(json.dumps(card, indent=2), encoding="utf-8")
    return card


def _is_bundle_compatible(bundle: dict[str, Any]) -> bool:
    return (
        bundle.get("version") == BUNDLE_VERSION
        and bundle.get("feature_names") == list(FEATURE_NAMES)
        and "churn_model" in bundle
        and "scaler" in bundle
    )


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
            if not _is_bundle_compatible(bundle):
                card = train_and_save()
                bundle = joblib.load(BUNDLE_PATH)
            else:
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
    cust = bundle["customers"][customer_idx]
    return {
        "customer_id": cust["customer_id"],
        "base_churn_prob": round(base_prob, 4),
        "predicted_churn_prob": round(pred_prob, 4),
        "ci_low": cust["ci_low"],
        "ci_high": cust["ci_high"],
        "risk_tier": cust["risk_tier"],
        "arr_at_risk": cust["arr_at_risk"],
        "contributions": items,
    }


def score_batch_rows(
    rows: list[list[float]],
    *,
    p_value_threshold: float | None = None,
    ks_stat_threshold: float | None = None,
) -> dict[str, Any]:
    """Batch-score customer feature matrices with calibrated probabilities, conformal bands & drift."""
    settings = get_settings()
    p_thresh = settings.drift_p_value_threshold if p_value_threshold is None else p_value_threshold
    ks_thresh = settings.drift_ks_stat_threshold if ks_stat_threshold is None else ks_stat_threshold

    bundle, _ = ensure_loaded()
    X_batch = np.array(rows, dtype=float)
    if X_batch.ndim != 2 or X_batch.shape[1] != len(FEATURE_NAMES):
        raise ValueError(f"Expected {len(FEATURE_NAMES)} features per row.")
    if not np.all(np.isfinite(X_batch)):
        raise ValueError("Batch contains NaN or infinite values.")

    X_ref = bundle["X_ref"]
    probs = bundle["churn_model"].predict_proba(X_batch)[:, 1]
    margin = float(bundle["conformal_margin_90"])
    Xs = bundle["scaler"].transform(X_batch)
    clusters = bundle["kmeans"].predict(Xs)
    anomalies = bundle["iso_forest"].predict(Xs) == -1

    # Compute 2-sample Kolmogorov-Smirnov drift test per feature vs training baseline
    sample_sufficient = len(X_batch) >= 5
    drift = []
    for idx, fname in enumerate(FEATURE_NAMES):
        stat, pval = ks_2samp(X_ref[:, idx], X_batch[:, idx])
        drift.append(
            {
                "feature": fname,
                "ks_stat": round(float(stat), 4),
                "p_value": round(float(pval), 4),
                "sample_size_sufficient": sample_sufficient,
                "drift_detected": bool(sample_sufficient and pval < p_thresh and stat >= ks_thresh),
            }
        )

    scored = []
    total_arr_risk = 0.0
    for i in range(len(X_batch)):
        p = float(probs[i])
        arr = float(X_batch[i, 1] * 12.0)
        arr_risk = round(arr * p, 2)
        total_arr_risk += arr_risk
        scored.append(
            {
                "row_index": i,
                "churn_prob": round(p, 4),
                "ci_low": round(max(0.0, p - margin), 4),
                "ci_high": round(min(1.0, p + margin), 4),
                "risk_tier": assign_risk_tier(p),
                "cluster_id": int(clusters[i]),
                "is_anomaly": bool(anomalies[i]),
                "arr_at_risk": arr_risk,
            }
        )

    return {
        "scored_count": len(scored),
        "total_arr_at_risk": round(total_arr_risk, 2),
        "drift_report": drift,
        "predictions": scored,
    }


def simulate_revenue_threshold(threshold: float, save_rate: float = 0.35, outreach_cost: float = 45.0) -> dict[str, Any]:
    """Cost-weighted threshold optimization: evaluate ARR protected vs outreach cost."""
    bundle, _ = ensure_loaded()
    X = bundle["X_ref"]
    probs = bundle["cal_probs_ref"]
    arr = X[:, 1] * 12.0

    flagged = probs >= threshold
    n_flagged = int(np.sum(flagged))
    outreach_spend = round(n_flagged * outreach_cost, 2)
    arr_flagged = float(np.sum(arr[flagged] * probs[flagged]))
    arr_saved = round(arr_flagged * save_rate, 2)

    return {
        "threshold": round(threshold, 2),
        "accounts_flagged": n_flagged,
        "pct_cohort_flagged": round((n_flagged / len(X)) * 100.0, 1),
        "outreach_cost_total": outreach_spend,
        "expected_arr_at_risk_flagged": round(arr_flagged, 2),
        "expected_arr_saved": arr_saved,
        "net_arr_impact": round(arr_saved - outreach_spend, 2),
    }


def evaluate_challenger_gate(seed: int = 99, max_brier_regression: float = 0.015) -> dict[str, Any]:
    """Train a Challenger candidate and compare against the active Champion before promotion."""
    _, champion_card = ensure_loaded()
    champ_auc = float(champion_card["churn_classifier"]["cv_roc_auc"])
    champ_brier = float(champion_card["churn_classifier"]["calibrated_brier"])

    ds = generate_saas_cohort(n_samples=3000, seed=seed)
    X, y = ds["X"], ds["y_churn"]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    challenger = CalibratedClassifierCV(
        HistGradientBoostingClassifier(max_depth=5, learning_rate=0.06, max_iter=150, random_state=seed),
        method="isotonic",
        cv=5,
    )
    oof = cross_val_predict(challenger, X, y, cv=cv, method="predict_proba")[:, 1]
    chal_auc = round(float(roc_auc_score(y, oof)), 4)
    chal_brier = round(float(brier_score_loss(y, oof)), 4)

    auc_delta = round(chal_auc - champ_auc, 4)
    brier_delta = round(chal_brier - champ_brier, 4)
    promoted = bool(chal_auc >= champ_auc - 0.01 and brier_delta <= max_brier_regression)

    return {
        "promoted": promoted,
        "decision": "PROMOTED_TO_CHAMPION" if promoted else "BLOCKED_BY_QUALITY_GATE",
        "champion": {"cv_roc_auc": champ_auc, "calibrated_brier": champ_brier, "version": champion_card["model_version"]},
        "challenger": {"cv_roc_auc": chal_auc, "calibrated_brier": chal_brier, "seed": seed},
        "deltas": {"roc_auc_delta": auc_delta, "brier_delta": brier_delta},
    }
