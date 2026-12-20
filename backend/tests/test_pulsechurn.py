from fastapi.testclient import TestClient

from app.main import app
from app.ml.pipeline import ensure_loaded


def test_model_card_quality_gates():
    _, card = ensure_loaded()
    assert card["churn_classifier"]["cv_roc_auc"] >= 0.75
    assert card["churn_classifier"]["calibrated_brier"] <= 0.25
    assert card["survival_analysis"]["concordance_index"] >= 0.65
    assert len(card["survival_analysis"]["hazard_ratios"]) == 8
    assert card["segmentation"]["silhouette_score"] >= 0.15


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
        p = pred.json()
        assert p["ci_low"] <= p["churn_probability"] <= p["ci_high"]
        assert p["risk_tier"] in ("Critical", "High", "Moderate", "Low")

        th = client.post("/api/v1/simulate-threshold", json={"threshold": 0.4, "save_rate": 0.35, "outreach_cost": 45}).json()
        assert th["accounts_flagged"] > 0
        assert th["expected_arr_saved"] > 0

        csv_bytes = (
            b"tenure_months,monthly_spend,usage_drop_pct,support_tickets_30d,nps_score,seats_active,is_annual_contract,auto_renew\n"
            b"3,220,62,4,4.2,5,0,0\n"
            b"28,480,8,0,8.9,14,1,1\n"
        )
        batch = client.post("/api/v1/batch-score", files={"file": ("cohort.csv", csv_bytes, "text/csv")})
        assert batch.status_code == 200
        assert batch.json()["scored_count"] == 2
        assert len(batch.json()["drift_report"]) == 8

        assert client.get("/metrics").status_code == 200

        # Individual 24-month survival curve & cohort heatmap
        assert len(mc.json()["survival_analysis"]["cohort_heatmap"]) >= 3
        assert len(shap["individual_survival"]["curve"]) == 25
        assert len(p["individual_survival"]["curve"]) == 25

        # Champion vs Challenger gate
        gate = client.post("/api/v1/retrain/challenger?seed=99")
        assert gate.status_code == 200
        assert gate.json()["decision"] in ("PROMOTED_TO_CHAMPION", "BLOCKED_BY_QUALITY_GATE")

        # Persisted batch history & webhook registration
        hist = client.get("/api/v1/history")
        assert hist.status_code == 200
        assert len(hist.json()) >= 1

        wh = client.post("/api/v1/webhooks", json={"url": "https://example.com/churn-hook"})
        assert wh.status_code == 201
        assert wh.json()["secret"]
