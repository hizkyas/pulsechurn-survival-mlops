from fastapi.testclient import TestClient

from app.main import app
from app.ml.pipeline import ensure_loaded


def test_model_card_quality_gates():
    _, card = ensure_loaded()
    assert card["churn_classifier"]["cv_roc_auc"] >= 0.75
    assert card["churn_classifier"]["calibrated_brier"] <= 0.25
    assert card["survival_analysis"]["concordance_index"] >= 0.65
    assert card["causal_uplift"]["x_learner_auuc"] > 0


def test_api_endpoints_end_to_end():
    with TestClient(app) as client:
        assert client.get("/api/v1/health").status_code == 200

        mc = client.get("/api/v1/model-card")
        assert mc.status_code == 200
        assert len(mc.json()["survival_analysis"]["curves"]["overall"]) >= 5

        custs = client.get("/api/v1/customers").json()
        assert len(custs) >= 50

        shap = client.get("/api/v1/customers/0/explain").json()
        assert len(shap["contributions"]) == 8

        pred = client.post(
            "/api/v1/predict",
            json={
                "tenure_months": 4,
                "monthly_spend": 120,
                "usage_drop_pct": 42,
                "support_tickets_30d": 3,
                "nps_score": 5.5,
                "seats_active": 4,
                "is_annual_contract": False,
                "auto_renew": False,
            },
        )
        assert pred.status_code == 200
        assert pred.json()["segment"] in ("Persuadable", "Sure Thing", "Lost Cause", "Sleeping Dog")

        roi = client.post("/api/v1/simulate-roi", json={"budget": 15000, "offer_cost": 45, "ltv_months": 12}).json()
        assert roi["uplift_strategy"]["net_roi_dollars"] > roi["naive_high_churn_strategy"]["net_roi_dollars"]
        assert roi["incremental_lift_dollars"] > 0

        assert client.get("/metrics").status_code == 200
