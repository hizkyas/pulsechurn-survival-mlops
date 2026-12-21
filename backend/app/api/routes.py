import csv
import hmac
import io
import math
import secrets

import numpy as np
from fastapi import APIRouter, Depends, File, Header, HTTPException, UploadFile, status
from pydantic import BaseModel, Field, HttpUrl
from sqlalchemy import select, text
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.db.models import BatchAuditRun, WebhookEndpoint, get_db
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
from app.services.webhooks import dispatch_churn_alert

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


class WebhookCreateReq(BaseModel):
    url: HttpUrl


def _require_admin(
    x_admin_key: str | None = Header(default=None, alias="X-Admin-Key"),
    authorization: str | None = Header(default=None),
) -> None:
    settings = get_settings()
    expected = settings.admin_api_key.strip()
    if not expected:
        if settings.environment.lower() == "production":
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Admin API key is not configured.",
            )
        return
    provided = x_admin_key
    if not provided and authorization and authorization.lower().startswith("bearer "):
        provided = authorization[7:].strip()
    if not provided or not hmac.compare_digest(provided, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing admin credentials.",
        )


@router.get("/health", tags=["system"])
def health(db: Session = Depends(get_db)):
    settings = get_settings()
    db.execute(text("SELECT 1"))
    _, card = ensure_loaded()
    return {
        "status": "ok",
        "service": settings.app_name,
        "version": settings.app_version,
        "database": "ok",
        "model_version": card["model_version"],
    }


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
async def batch_score_csv(file: UploadFile = File(...), db: Session = Depends(get_db)):
    settings = get_settings()
    content = await file.read()
    if not content:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded CSV is empty.")
    if len(content) > settings.max_batch_upload_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"CSV exceeds {settings.max_batch_upload_bytes // (1024 * 1024)} MB limit.",
        )
    raw = content.decode("utf-8", errors="replace")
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
    for row_idx, row in enumerate(reader, start=1):
        if row_idx > settings.max_batch_rows:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail=f"CSV exceeds {settings.max_batch_rows} row limit.",
            )
        parsed_row: list[float] = []
        for col in required:
            if col not in row or row[col] is None or not str(row[col]).strip():
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Missing or empty value for '{col}' at row {row_idx}.",
                )
            try:
                val = float(row[col])
            except ValueError as exc:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Non-numeric value for '{col}' at row {row_idx} ({exc}).",
                )
            if not math.isfinite(val):
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Non-finite value (NaN/Inf) for '{col}' at row {row_idx}.",
                )
            parsed_row.append(val)
        rows.append(parsed_row)
    if not rows:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="CSV contains no data rows.")
    res = score_batch_rows(rows)

    drift_cnt = sum(1 for d in res["drift_report"] if d["drift_detected"])
    crit_cnt = sum(1 for p in res["predictions"] if p["risk_tier"] == "Critical")
    run = BatchAuditRun(
        filename=file.filename or "batch.csv",
        scored_count=res["scored_count"],
        total_arr_at_risk=res["total_arr_at_risk"],
        drift_features_count=drift_cnt,
        critical_accounts_count=crit_cnt,
    )
    db.add(run)
    db.commit()

    if drift_cnt > 0 or crit_cnt > 0:
        dispatch_churn_alert(
            db,
            "batch.risk_or_drift_detected",
            {"batch_id": run.id, "drift_features": drift_cnt, "critical_accounts": crit_cnt},
        )
    return {**res, "batch_id": run.id}


@router.get("/history", tags=["ml"])
def list_batch_history(db: Session = Depends(get_db)):
    rows = db.scalars(select(BatchAuditRun).order_by(BatchAuditRun.created_at.desc()).limit(25)).all()
    return [
        {
            "id": r.id,
            "filename": r.filename,
            "scored_count": r.scored_count,
            "total_arr_at_risk": r.total_arr_at_risk,
            "drift_features_count": r.drift_features_count,
            "critical_accounts_count": r.critical_accounts_count,
            "created_at": r.created_at,
        }
        for r in rows
    ]


@router.get("/webhooks", tags=["alerts"], dependencies=[Depends(_require_admin)])
def list_webhooks(db: Session = Depends(get_db)):
    rows = db.scalars(select(WebhookEndpoint).order_by(WebhookEndpoint.created_at.desc())).all()
    return [{"id": w.id, "url": w.url, "is_active": w.is_active, "secret_preview": f"{w.secret[:6]}..."} for w in rows]


@router.post("/webhooks", status_code=status.HTTP_201_CREATED, tags=["alerts"], dependencies=[Depends(_require_admin)])
def create_webhook(payload: WebhookCreateReq, db: Session = Depends(get_db)):
    secret = secrets.token_hex(24)
    wh = WebhookEndpoint(url=str(payload.url), secret=secret, events=["batch.risk_or_drift_detected"])
    db.add(wh)
    db.commit()
    db.refresh(wh)
    return {"id": wh.id, "url": wh.url, "secret": secret, "is_active": wh.is_active}


@router.post("/retrain", tags=["ml"], dependencies=[Depends(_require_admin)])
def retrain():
    card = train_and_save()
    ensure_loaded(force=True)
    return card


@router.post("/retrain/challenger", tags=["ml"], dependencies=[Depends(_require_admin)])
def run_challenger_gate(seed: int = 99):
    return evaluate_challenger_gate(seed=seed)
