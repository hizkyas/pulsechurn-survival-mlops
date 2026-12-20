import csv
import io

import numpy as np
from fastapi import APIRouter, File, HTTPException, UploadFile, status
from pydantic import BaseModel, Field

from app.core.config import get_settings
from app.ml.pipeline import (
    assign_risk_tier,
    ensure_loaded,
    evaluate_challenger_gate,
    explain_customer_shap,
    score_batch_rows,
    simulate_revenue_threshold,
    train_and_save,
)
from app.ml.survival import predict_individual_survival_curve

router = APIRouter(prefix="/api/v1")


class CustomerPredictReq(BaseModel):
    tenure_months: float = Field(ge=0.5, le=120)
    monthly_spend: float = Field(ge=10, le=10000)
    usage_drop_pct: float = Field(ge=0, le=100)
    support_tickets_30d: int = Field(ge=0, le=50)
    nps_score: float = Field(ge=0, le=10)
    seats_active: int = Field(ge=1, le=200)
    is_annual_contract: bool = False
    auto_renew: bool = True


class ThresholdSimReq(BaseModel):
    threshold: float = Field(default=0.40, ge=0.05, le=0.95)
    save_rate: float = Field(default=0.35, ge=0.05, le=0.95)
    outreach_cost: float = Field(default=45.0, ge=5, le=2000)


@router.get("/health", tags=["system"])
def health():
    settings = get_settings()
    return {"status": "ok", "service": settings.app_name, "version": settings.app_version}


@router.get("/model-card", tags=["ml"])
def get_model_card():
    _, card = ensure_loaded()
    return card


@router.get("/customers", tags=["customers"])
def list_customers(risk_tier: str = ""):
    bundle, _ = ensure_loaded()
    rows = bundle["customers"]
    if risk_tier:
        rows = [c for c in rows if c["risk_tier"].lower() == risk_tier.lower()]
    return rows


@router.get("/customers/{idx}/explain", tags=["customers"])
def explain_customer(idx: int):
    bundle, _ = ensure_loaded()
    if idx < 0 or idx >= len(bundle["customers"]):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Customer index out of range.")
    c = bundle["customers"][idx]
    shap = explain_customer_shap(idx)
    surv = predict_individual_survival_curve(c["churn_prob"], is_annual=(c["contract"] == "Annual"))
    return {**shap, "individual_survival": surv}


@router.post("/predict", tags=["ml"])
def predict_customer(payload: CustomerPredictReq):
    bundle, _ = ensure_loaded()
    x = np.array(
        [
            [
                payload.tenure_months,
                payload.monthly_spend,
                payload.usage_drop_pct,
                float(payload.support_tickets_30d),
                payload.nps_score,
                float(payload.seats_active),
                1.0 if payload.is_annual_contract else 0.0,
                1.0 if payload.auto_renew else 0.0,
            ]
        ],
        dtype=float,
    )
    churn_prob = float(bundle["churn_model"].predict_proba(x)[0, 1])
    margin = float(bundle["conformal_margin_90"])
    xs = bundle["scaler"].transform(x)
    cluster_id = int(bundle["kmeans"].predict(xs)[0])
    is_anomaly = bool(bundle["iso_forest"].predict(xs)[0] == -1)
    arr = round(payload.monthly_spend * 12.0, 2)

    surv = predict_individual_survival_curve(churn_prob, is_annual=payload.is_annual_contract)
    return {
        "churn_probability": round(churn_prob, 4),
        "ci_low": round(max(0.0, churn_prob - margin), 4),
        "ci_high": round(min(1.0, churn_prob + margin), 4),
        "risk_tier": assign_risk_tier(churn_prob),
        "cluster_id": cluster_id,
        "is_anomaly": is_anomaly,
        "annual_value": arr,
        "arr_at_risk": round(arr * churn_prob, 2),
        "individual_survival": surv,
    }


@router.post("/simulate-threshold", tags=["optimization"])
def threshold_simulation(payload: ThresholdSimReq):
    return simulate_revenue_threshold(
        threshold=payload.threshold,
        save_rate=payload.save_rate,
        outreach_cost=payload.outreach_cost,
    )


@router.post("/batch-score", tags=["ml"])
async def batch_score_csv(file: UploadFile = File(...)):
    raw = (await file.read()).decode("utf-8", errors="replace")
    reader = csv.DictReader(io.StringIO(raw))
    required = [
        "tenure_months",
        "monthly_spend",
        "usage_drop_pct",
        "support_tickets_30d",
        "nps_score",
        "seats_active",
        "is_annual_contract",
        "auto_renew",
    ]
    rows: list[list[float]] = []
    for row in reader:
        try:
            rows.append([float(row[col]) for col in required])
        except (KeyError, ValueError) as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid or missing CSV column ({exc}). Required: {', '.join(required)}",
            )
    if not rows:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="CSV contains no data rows.")
    return score_batch_rows(rows)


@router.post("/retrain", tags=["ml"])
def retrain():
    card = train_and_save()
    ensure_loaded(force=True)
    return card


@router.post("/retrain/challenger", tags=["ml"])
def run_challenger_gate(seed: int = 99):
    return evaluate_challenger_gate(seed=seed)
