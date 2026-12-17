"""Tests for secondary supplier comparison, natural-language report narrative, and integrations."""

from pathlib import Path
from fastapi.testclient import TestClient

from app.auth import DEMO_EMAIL, DEMO_PASSWORD
from app.config import Settings
from app.main import create_app


def _make_client(tmp_path: Path) -> TestClient:
    settings = Settings(
        sqlite_db_path=tmp_path / "test_sup.db",
        model_cache_path=tmp_path / "cache_sup.joblib",
        openai_api_key="",
        enable_lstm=False,
    )
    return TestClient(create_app(settings=settings))


def test_supplier_comparison_and_nl_report(tmp_path: Path):
    with _make_client(tmp_path) as client:
        assert client.post(
            "/api/auth/login",
            json={"email": DEMO_EMAIL, "password": DEMO_PASSWORD},
        ).status_code == 200

        # Empty by default (no fabricated vendor data)
        empty_cmp = client.get("/api/suppliers/compare").json()
        assert empty_cmp["empty"] is True

        # Blank template download
        tpl = client.get("/api/suppliers/template")
        assert tpl.status_code == 200
        assert "Product ID,Supplier Name,Unit Cost" in tpl.text

        # Add two user-supplied quotes and compare
        q1 = client.post(
            "/api/suppliers/quotes",
            json={
                "product_id": "P0001",
                "supplier_name": "Vendor Alpha",
                "unit_cost": 18.5,
                "lead_time_days": 2.0,
                "moq": 50,
                "on_time_rate_pct": 96.0,
            },
        )
        assert q1.status_code == 200
        q2 = client.post(
            "/api/suppliers/quotes",
            json={
                "product_id": "P0001",
                "supplier_name": "Vendor Beta",
                "unit_cost": 21.0,
                "lead_time_days": 5.0,
                "moq": 100,
                "on_time_rate_pct": 88.0,
            },
        )
        assert q2.status_code == 200

        cmp_res = client.get("/api/suppliers/compare?product_id=P0001&order_qty=120").json()
        assert cmp_res["empty"] is False
        assert len(cmp_res["items"]) == 2
        assert cmp_res["items"][0]["supplier_name"] == "Vendor Alpha"
        assert cmp_res["items"][0]["score"] > cmp_res["items"][1]["score"]

        # Upload invalid supplier CSV rejected cleanly
        bad = client.post(
            "/api/suppliers/upload",
            files={"file": ("bad.csv", b"Product ID,Supplier Name\nP0001,X\n", "text/csv")},
        )
        assert bad.status_code == 400

        # Upload valid supplier CSV
        csv_bytes = (
            b"Product ID,Supplier Name,Unit Cost,Lead Time Days,MOQ,On-Time Rate (%),Notes\n"
            b"P0002,Vendor Gamma,24.5,3,25,94,Local hub\n"
        )
        good = client.post(
            "/api/suppliers/upload",
            files={"file": ("sup.csv", csv_bytes, "text/csv")},
        )
        assert good.status_code == 200
        assert good.json()["imported_count"] == 1

        # Natural-language briefing inside report
        rep = client.get("/api/reports/generate?period=monthly&fmt=json").json()
        assert len(rep["narrative"]) == 4
        assert "Observed Sales Performance:" in rep["narrative"][0]

        # Integrations status (never exposes secrets)
        integ = client.get("/api/integrations").json()
        assert integ["llm_api"]["configured"] is False
        assert integ["supplier_secondary_data"]["quotes_loaded"] == 3
