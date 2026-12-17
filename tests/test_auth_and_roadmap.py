"""Tests for local authentication, user registration, and future roadmap endpoints."""

from pathlib import Path
from fastapi.testclient import TestClient

from app.auth import DEMO_EMAIL, DEMO_PASSWORD
from app.config import Settings
from app.main import create_app


def _make_client(tmp_path: Path) -> TestClient:
    settings = Settings(
        sqlite_db_path=tmp_path / "test_auth.db",
        model_cache_path=tmp_path / "cache_auth.joblib",
        openai_api_key="",
        enable_lstm=False,
    )
    return TestClient(create_app(settings=settings))


def test_auth_lifecycle_and_roadmap(tmp_path: Path):
    with _make_client(tmp_path) as client:
        # Wrong password rejected
        bad = client.post("/api/auth/login", json={"email": DEMO_EMAIL, "password": "wrong"})
        assert bad.status_code == 401

        # Register new user
        reg = client.post(
            "/api/auth/register",
            json={
                "email": "analyst@store.local",
                "full_name": "Asha Patel",
                "role": "Inventory Analyst",
                "password": "StrongPassword123",
            },
        )
        assert reg.status_code == 200
        assert reg.json()["user"]["role"] == "Inventory Analyst"

        me = client.get("/api/auth/me")
        assert me.status_code == 200
        assert me.json()["user"]["email"] == "analyst@store.local"

        # Test roadmap MySQL schema download
        sql = client.get("/api/roadmap/mysql-schema")
        assert sql.status_code == 200
        assert "CREATE TABLE IF NOT EXISTS retail_inventory_facts" in sql.text

        # Test POS webhook dry-run validator
        pos = client.post(
            "/api/roadmap/test-pos-payload",
            json={
                "date": "2026-12-02",
                "store_id": "S001",
                "product_id": "P0001",
                "category": "Groceries",
                "region": "North",
                "inventory_level": 120,
                "units_sold": 45,
                "price": 35.0,
                "discount": 5,
            },
        )
        assert pos.status_code == 200
        assert pos.json()["dry_run"] is True
        assert pos.json()["schema_valid"] is True

        # Test LLM connection endpoint when OPENAI_API_KEY is unset
        llm = client.post("/api/integrations/test-llm")
        assert llm.status_code == 200
        assert llm.json()["configured"] is False

        # Logout revokes session
        assert client.post("/api/auth/logout").status_code == 200
        assert client.get("/api/auth/me").status_code == 401
