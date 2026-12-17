"""End-to-end FastAPI endpoint tests using TestClient."""

from pathlib import Path
from fastapi.testclient import TestClient

from app.auth import DEMO_EMAIL, DEMO_PASSWORD
from app.config import Settings
from app.main import create_app


def _make_client(tmp_path: Path) -> TestClient:
    settings = Settings(
        sqlite_db_path=tmp_path / "test.db",
        model_cache_path=tmp_path / "cache.joblib",
        openai_api_key="",
        enable_lstm=False,
    )
    app = create_app(settings=settings)
    return TestClient(app)


def test_api_end_to_end(tmp_path: Path):
    with _make_client(tmp_path) as client:
        # Unauthenticated browser root redirects to /login; API returns 401
        assert client.get("/", follow_redirects=False).status_code == 302
        assert client.get("/api/overview").status_code == 401
        assert client.get("/login").status_code == 200

        # Sign in with seeded local demo manager account
        login_res = client.post(
            "/api/auth/login",
            json={"email": DEMO_EMAIL, "password": DEMO_PASSWORD},
        )
        assert login_res.status_code == 200
        assert login_res.json()["ok"] is True

        # 1. Home & Health
        assert client.get("/").status_code == 200
        h = client.get("/api/health").json()
        assert h["ok"] is True
        assert h["audit"]["row_count"] == 73100

        # 2. Filters & Overview
        flt = client.get("/api/filters").json()
        assert len(flt["stores"]) == 5
        ov = client.get("/api/overview?store_id=S001").json()
        assert ov["kpis"]["filtered_rows"] == 14620

        # 3. Forecasts & Metrics
        metrics = client.get("/api/forecasts/metrics").json()
        assert len(metrics["regression_metrics"]) == 5
        fc = client.get("/api/forecasts/predict?store_id=S001&product_id=P0001&horizon_days=7").json()
        assert len(fc["forecast"]) == 7

        # 4. Recommendations & PO Draft workflow (never auto-submitted)
        recs = client.get("/api/recommendations?store_id=S001").json()
        assert len(recs["reorders"]) > 0
        first = recs["reorders"][0]
        po = client.post(
            "/api/po-drafts",
            json={
                "items": [{
                    "store_id": first["store_id"],
                    "product_id": first["product_id"],
                    "order_qty": max(10, first["suggested_reorder_qty"]),
                    "latest_price": first["latest_price"],
                    "reason": first["reason"],
                }],
                "manager_notes": "Test draft",
            },
        ).json()
        assert po["status"] == "DRAFT (Pending Manager Approval)"
        csv_export = client.get(f"/api/po-drafts/{po['id']}/export?fmt=csv")
        assert csv_export.status_code == 200
        assert "Not provided in dataset" in csv_export.text

        # 5. What-If & Reports
        wi = client.post("/api/what-if", json={"store_id": "S001", "horizon_days": 14}).json()
        assert "baseline" in wi and "simulated" in wi
        rep_html = client.get("/api/reports/generate?period=weekly&fmt=html")
        assert rep_html.status_code == 200

        # 6. Grounded Assistant (no-key local mode)
        ans_margin = client.post("/api/assistant/ask", json={"question": "What is our profit margin?"}).json()
        assert "does **not** include unit cost" in ans_margin["answer"]
        ans_risk = client.post("/api/assistant/ask", json={"question": "Which products have stockout risk?"}).json()
        assert ans_risk["mode"] == "local_analytics"

        # 7. Alerts & SQLite state persistence
        alerts_res = client.get("/api/alerts").json()
        assert len(alerts_res["alerts"]) > 0
        akey = alerts_res["alerts"][0]["alert_key"]
        client.post("/api/alerts/state", json={"alert_key": akey, "status": "acknowledged"})
        alerts_after = client.get("/api/alerts").json()
        matched = [a for a in alerts_after["alerts"] if a["alert_key"] == akey][0]
        assert matched["status"] == "acknowledged"
