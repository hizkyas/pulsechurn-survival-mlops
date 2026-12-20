import numpy as np
from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field

from app.core.config import get_settings
from app.ml.pipeline import (
    ensure_loaded,
    explain_customer_shap,
    simulate_retention_roi,
    train_and_save,
)
from app.ml.uplift import segment_customer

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


class RoiSimReq(BaseModel):
    budget: float = Field(default=15000.0, ge=100, le=1_000_000)
    offer_cost: float = Field(default=45.0, ge=5, le=2000)
    ltv_months: int = Field(default=12, ge=3, le=36)


@router.get("/health", tags=["system"])
def health():
    settings = get_settings()
    return {"status": "ok", "service": settings.app_name, "version": settings.app_version}


@router.get("/model-card", tags=["ml"])
def get_model_card():
    _, card = ensure_loaded()
    return card


@router.get("/customers", tags=["customers"])
def list_customers(segment: str = ""):
    bundle, _ = ensure_loaded()
    rows = bundle["customers"]
    if segment:
        rows = [c for c in rows if c["segment"].lower() == segment.lower()]
    return rows


@router.get("/customers/{idx}/explain", tags=["customers"])
def explain_customer(idx: int):
    bundle, _ = ensure_loaded()
    if idx < 0 or idx >= len(bundle["customers"]):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Customer index out of range.")
    return explain_customer_shap(idx)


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
    cate = float(bundle["uplift_model"].predict_cate(x)[0])
    seg = segment_customer(churn_prob, cate)
    return {
        "churn_probability": round(churn_prob, 4),
        "uplift_cate": round(cate, 4),
        "segment": seg,
        "recommended_action": "Send retention offer" if seg == "Persuadable" else "Do not discount",
    }


@router.post("/simulate-roi", tags=["uplift"])
def roi_simulation(payload: RoiSimReq):
    return simulate_retention_roi(
        budget=payload.budget,
        offer_cost=payload.offer_cost,
        ltv_months=payload.ltv_months,
    )


@router.post("/retrain", tags=["ml"])
def retrain():
    card = train_and_save()
    ensure_loaded(force=True)
    return card
