import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings, get_settings
from app.main import app
from app.ml.pipeline import _is_bundle_compatible, ensure_loaded, score_batch_rows


def test_production_config_requires_admin_api_key():
    insecure = Settings(environment="production", admin_api_key="")
    with pytest.raises(ValueError, match="ADMIN_API_KEY"):
        insecure.validate_runtime_settings()

    valid = Settings(environment="production", admin_api_key="pulsechurn-admin-secret-1234")
    valid.validate_runtime_settings()


def test_admin_key_enforced_when_configured(monkeypatch):
    monkeypatch.setenv("ADMIN_API_KEY", "pulsechurn-admin-secret-1234")
    get_settings.cache_clear()
    try:
        with TestClient(app) as client:
            assert client.post("/api/v1/retrain").status_code == 401
            assert client.post("/api/v1/retrain/challenger").status_code == 401
            assert client.get("/api/v1/webhooks").status_code == 401

            headers = {"X-Admin-Key": "pulsechurn-admin-secret-1234"}
            assert client.get("/api/v1/webhooks", headers=headers).status_code == 200
            assert client.post("/api/v1/retrain/challenger?seed=99", headers=headers).status_code == 200
    finally:
        monkeypatch.delenv("ADMIN_API_KEY", raising=False)
        get_settings.cache_clear()


def test_model_card_reports_heldout_split_and_compatibility():
    bundle, card = ensure_loaded()
    assert card["split_strategy"] == "stratified_80_20_train_test"
    assert card["synthetic_data"] is True
    assert card["train_size"] == 2400
    assert card["test_size"] == 600
    assert card["churn_classifier"]["test_roc_auc"] >= 0.75
    assert _is_bundle_compatible(bundle) is True
    assert _is_bundle_compatible({"version": "old-v0", "feature_names": []}) is False


def test_batch_csv_rejects_missing_and_nonfinite_values_and_handles_small_drift():
    with TestClient(app) as client:
        # Missing value
        bad_missing = (
            b"tenure_months,monthly_spend,usage_drop_pct,support_tickets_30d,nps_score,seats_active,is_annual_contract,auto_renew\n"
            b"3,,62,4,4.2,5,0,0\n"
        )
        r_missing = client.post("/api/v1/batch-score", files={"file": ("missing.csv", bad_missing, "text/csv")})
        assert r_missing.status_code == 400

        # NaN value
        bad_nan = (
            b"tenure_months,monthly_spend,usage_drop_pct,support_tickets_30d,nps_score,seats_active,is_annual_contract,auto_renew\n"
            b"3,nan,62,4,4.2,5,0,0\n"
        )
        r_nan = client.post("/api/v1/batch-score", files={"file": ("nan.csv", bad_nan, "text/csv")})
        assert r_nan.status_code == 400

        # Small batch (< 5 rows) marks sample_size_sufficient=False and avoids spurious drift alerts
        small = score_batch_rows([[3.0, 220.0, 62.0, 4.0, 4.2, 5.0, 0.0, 0.0]])
        assert all(d["sample_size_sufficient"] is False for d in small["drift_report"])
        assert all(d["drift_detected"] is False for d in small["drift_report"])


def test_health_reports_database_and_model_version():
    with TestClient(app) as client:
        r = client.get("/api/v1/health")
        assert r.status_code == 200
        body = r.json()
        assert body["database"] == "ok"
        assert body["model_version"].startswith("pc-ml-")
