"""FastAPI application entrypoint and REST API for the Retail Intelligence Platform."""

from __future__ import annotations

import argparse
import logging
import os
import socket
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import uvicorn
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from app.analytics import (
    compute_alerts,
    compute_inventory_snapshot,
    compute_overview,
    compute_recommendations,
    run_what_if_simulation,
)
from app.assistant import RetailAssistant
from app.auth import (
    DEMO_EMAIL,
    DEMO_PASSWORD,
    SESSION_COOKIE_NAME,
    authenticate_user,
    ensure_demo_user,
    hash_password,
    issue_session,
)
from app.config import BASE_DIR, Settings, resolve_csv_path
from app.data_loader import (
    DatasetBundle,
    DatasetValidationError,
    FilterParams,
    load_and_validate_csv,
)
from app.database import LocalDatabase
from app.forecasting import ForecastingEngine
from app.reports import (
    generate_business_report,
    po_draft_to_csv,
    po_draft_to_html,
    report_to_csv,
    report_to_html,
)
from app.suppliers import (
    SupplierValidationError,
    compare_supplier_quotes,
    parse_supplier_csv,
    supplier_template_csv,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("retail_platform")


class AppState:
    def __init__(self, settings: Settings | None = None, data_path: str | Path | None = None) -> None:
        self.settings = settings or Settings()
        self.db = LocalDatabase(self.settings.sqlite_db_path, self.settings)
        self.engine = ForecastingEngine(
            cache_path=self.settings.model_cache_path,
            enable_lstm=self.settings.enable_lstm,
            fallback_cache_path=BASE_DIR / "data" / "model_cache.joblib",
        )
        self.assistant = RetailAssistant(self.settings)
        self.dataset: DatasetBundle | None = None
        self.startup_error: str | None = None
        self.explicit_data_path = data_path
        self._init_lock = threading.Lock()

    def ensure_auth_ready(self) -> None:
        ensure_demo_user(self.db)

    def ensure_initialized(self) -> None:
        if self.dataset is not None and self.engine.bundle is not None:
            return
        with self._init_lock:
            if self.dataset is not None and self.engine.bundle is not None:
                return
            self.initialize()

    def initialize(self) -> None:
        try:
            self.ensure_auth_ready()
            csv_path = resolve_csv_path(self.explicit_data_path)
            logger.info("Loading dataset from %s", csv_path)
            self.dataset = load_and_validate_csv(csv_path)
            logger.info("Fitting or loading cached forecasting models...")
            self.engine.fit_or_load(self.dataset.df)
            self.startup_error = None
            logger.info("Platform initialized with %d records.", len(self.dataset.df))
        except Exception as exc:
            self.startup_error = str(exc)
            logger.exception("Initialization failed: %s", exc)


# Request models
class WhatIfRequest(BaseModel):
    store_id: str = "ALL"
    product_id: str = "ALL"
    category: str = "ALL"
    horizon_days: int = Field(14, ge=1, le=90)
    discount_pct: float | None = Field(None, ge=0, le=80)
    demand_multiplier_pct: float = Field(100.0, ge=25, le=300)
    price_change_pct: float = Field(0.0, ge=-50, le=100)
    reorder_allocation_units: float = Field(0.0, ge=0, le=100000)


class PODraftItem(BaseModel):
    store_id: str
    product_id: str
    latest_category: str = ""
    latest_region: str = ""
    current_inventory: float = 0.0
    avg_30d_sold: float = 0.0
    order_qty: int = Field(..., ge=1, le=100000)
    latest_price: float = 0.0
    reason: str = ""


class PODraftCreateRequest(BaseModel):
    items: list[PODraftItem] = Field(..., min_length=1)
    lead_time_days: float = Field(3.0, ge=0, le=60)
    safety_days: float = Field(1.5, ge=0, le=60)
    target_cover_days: float = Field(7.0, ge=1, le=90)
    manager_notes: str = Field("", max_length=1000)


class PODraftUpdateRequest(BaseModel):
    status: str = Field(..., pattern=r"^(DRAFT \(Pending Manager Approval\)|APPROVED_LOCALLY \(Export Only\)|ARCHIVED)$")
    manager_notes: str | None = Field(None, max_length=1000)


class AssistantAskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)
    date_start: str | None = None
    date_end: str | None = None
    store_id: str | None = None
    product_id: str | None = None
    category: str | None = None
    region: str | None = None


class AlertSettingsRequest(BaseModel):
    low_cover_days: float = Field(..., ge=0.5, le=30.0)
    excess_cover_days: float = Field(..., ge=2.0, le=180.0)
    demand_change_pct: float = Field(..., ge=5.0, le=300.0)


class AlertStateRequest(BaseModel):
    alert_key: str = Field(..., min_length=3, max_length=120)
    status: str = Field(..., pattern=r"^(active|acknowledged|dismissed)$")


class SupplierQuoteRequest(BaseModel):
    product_id: str = Field(..., min_length=2, max_length=32)
    supplier_name: str = Field(..., min_length=2, max_length=100)
    unit_cost: float = Field(..., gt=0, le=100000)
    lead_time_days: float = Field(..., ge=0, le=180)
    moq: int = Field(..., ge=1, le=100000)
    on_time_rate_pct: float = Field(..., ge=0, le=100)
    notes: str = Field("", max_length=300)


class LoginRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=120)
    password: str = Field(..., min_length=1, max_length=120)


class RegisterRequest(BaseModel):
    email: str = Field(..., min_length=5, max_length=120)
    full_name: str = Field(..., min_length=2, max_length=100)
    role: str = Field("Store Manager", pattern=r"^(Store Manager|Inventory Analyst|Store Owner)$")
    password: str = Field(..., min_length=6, max_length=120)


class PosDryRunRequest(BaseModel):
    date: str
    store_id: str
    product_id: str
    category: str
    region: str
    inventory_level: float = Field(..., ge=0)
    units_sold: float = Field(..., ge=0)
    price: float = Field(..., ge=0)
    discount: float = Field(0.0, ge=0, le=100)


def create_app(settings: Settings | None = None, data_path: str | Path | None = None) -> FastAPI:
    state = AppState(settings=settings, data_path=data_path)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if os.getenv("VERCEL") or os.getenv("VERCEL_ENV"):
            state.ensure_auth_ready()
        else:
            state.initialize()
        yield

    app = FastAPI(
        title="AI-Powered Retail Store Intelligence and Transformation Platform",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.platform = state

    app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")
    templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))

    PUBLIC_PATHS = {
        "/login",
        "/api/health",
        "/api/auth/login",
        "/api/auth/register",
        "/api/auth/logout",
        "/docs",
        "/openapi.json",
        "/redoc",
    }

    def _current_user(request: Request) -> dict[str, Any] | None:
        token = request.cookies.get(SESSION_COOKIE_NAME)
        if not token:
            return None
        return state.db.get_session_user(token)

    @app.middleware("http")
    async def session_auth_guard(request: Request, call_next):
        path = request.url.path
        if path in PUBLIC_PATHS or path.startswith("/static/"):
            return await call_next(request)

        user = _current_user(request)
        if user is None:
            if path.startswith("/api/"):
                return JSONResponse({"detail": "Authentication required. Please sign in."}, status_code=401)
            return RedirectResponse(url="/login", status_code=302)

        request.state.user = user
        return await call_next(request)

    def _require_dataset() -> DatasetBundle:
        state.ensure_initialized()
        if state.dataset is None:
            raise HTTPException(
                status_code=503,
                detail=state.startup_error or "Dataset is not loaded.",
            )
        return state.dataset

    def _parse_filters(
        date_start: str | None = None,
        date_end: str | None = None,
        store_id: str | None = None,
        product_id: str | None = None,
        category: str | None = None,
        region: str | None = None,
    ) -> FilterParams:
        return FilterParams(
            date_start=date_start,
            date_end=date_end,
            store_id=store_id,
            product_id=product_id,
            category=category,
            region=region,
        )

    @app.get("/", response_class=HTMLResponse)
    def index(request: Request):
        return templates.TemplateResponse(request, "index.html")

    @app.get("/login", response_class=HTMLResponse)
    def login_page(request: Request):
        if _current_user(request) is not None:
            return RedirectResponse(url="/", status_code=302)
        return templates.TemplateResponse(
            request,
            "login.html",
            {"demo_email": DEMO_EMAIL, "demo_password": DEMO_PASSWORD},
        )

    @app.post("/api/auth/login")
    def api_login(req: LoginRequest):
        user = authenticate_user(state.db, req.email, req.password)
        if not user:
            raise HTTPException(status_code=401, detail="Invalid email or password.")
        token = issue_session(state.db, user["id"])
        resp = JSONResponse({"ok": True, "user": user})
        resp.set_cookie(
            key=SESSION_COOKIE_NAME,
            value=token,
            httponly=True,
            samesite="lax",
            max_age=60 * 60 * 24,
        )
        return resp

    @app.post("/api/auth/register")
    def api_register(req: RegisterRequest):
        if state.db.get_user_by_email(req.email):
            raise HTTPException(status_code=409, detail="An account with this email already exists.")
        user = state.db.create_user(
            email=req.email,
            full_name=req.full_name,
            role=req.role,
            password_hash=hash_password(req.password),
        )
        token = issue_session(state.db, user["id"])
        resp = JSONResponse({"ok": True, "user": user})
        resp.set_cookie(
            key=SESSION_COOKIE_NAME,
            value=token,
            httponly=True,
            samesite="lax",
            max_age=60 * 60 * 24,
        )
        return resp

    @app.post("/api/auth/logout")
    def api_logout(request: Request):
        token = request.cookies.get(SESSION_COOKIE_NAME)
        if token:
            state.db.delete_session(token)
        resp = JSONResponse({"ok": True})
        resp.delete_cookie(SESSION_COOKIE_NAME)
        return resp

    @app.get("/api/auth/me")
    def api_me(request: Request) -> dict[str, Any]:
        user = getattr(request.state, "user", None) or _current_user(request)
        if not user:
            raise HTTPException(status_code=401, detail="Not authenticated.")
        return {"user": user}

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        state.ensure_initialized()
        return {
            "ok": state.dataset is not None,
            "error": state.startup_error,
            "audit": state.dataset.audit if state.dataset else None,
            "assistant": state.assistant.mode_info(),
            "lstm_status": state.engine.bundle.lstm_status if state.engine.bundle else None,
            "database": "SQLite (local zero-config store)",
        }

    @app.get("/api/filters")
    def get_filters() -> dict[str, Any]:
        ds = _require_dataset()
        return ds.filter_options

    @app.get("/api/overview")
    def get_overview(
        date_start: str | None = None,
        date_end: str | None = None,
        store_id: str | None = None,
        product_id: str | None = None,
        category: str | None = None,
        region: str | None = None,
    ) -> dict[str, Any]:
        ds = _require_dataset()
        alert_cfg = state.db.get_alert_settings()
        return compute_overview(
            ds.df,
            _parse_filters(date_start, date_end, store_id, product_id, category, region),
            bundle=state.engine.bundle,
            low_cover_days=float(alert_cfg["low_cover_days"]),
            excess_cover_days=float(alert_cfg["excess_cover_days"]),
        )

    @app.get("/api/inventory")
    def get_inventory(
        date_start: str | None = None,
        date_end: str | None = None,
        store_id: str | None = None,
        product_id: str | None = None,
        category: str | None = None,
        region: str | None = None,
        lead_time_days: float = Query(3.0, ge=0, le=60),
        safety_days: float = Query(1.5, ge=0, le=60),
        target_cover_days: float = Query(7.0, ge=1, le=90),
    ) -> dict[str, Any]:
        ds = _require_dataset()
        alert_cfg = state.db.get_alert_settings()
        rows = compute_inventory_snapshot(
            ds.df,
            _parse_filters(date_start, date_end, store_id, product_id, category, region),
            bundle=state.engine.bundle,
            lead_time_days=lead_time_days,
            safety_days=safety_days,
            target_cover_days=target_cover_days,
            low_cover_days=float(alert_cfg["low_cover_days"]),
            excess_cover_days=float(alert_cfg["excess_cover_days"]),
        )
        return {"count": len(rows), "items": rows}

    @app.get("/api/forecasts/metrics")
    def get_forecast_metrics() -> dict[str, Any]:
        _require_dataset()
        assert state.engine.bundle is not None
        b = state.engine.bundle
        return {
            "split_info": b.split_info,
            "regression_metrics": b.metrics_table,
            "stockout_metrics": b.stockout_metrics,
            "lstm_status": b.lstm_status,
        }

    @app.get("/api/forecasts/predict")
    def predict_forecast(
        store_id: str = Query("S001"),
        product_id: str = Query("P0001"),
        horizon_days: int = Query(14, ge=1, le=60),
        model_key: str = Query("xgboost_strict"),
        discount_override: float | None = Query(None, ge=0, le=80),
        holiday_override: int | None = Query(None, ge=0, le=1),
        weather_override: str | None = Query(None),
    ) -> dict[str, Any]:
        ds = _require_dataset()
        try:
            return state.engine.predict_horizon(
                ds.df,
                store_id=store_id,
                product_id=product_id,
                horizon_days=horizon_days,
                model_key=model_key,
                discount_override=discount_override,
                holiday_override=holiday_override,
                weather_override=weather_override if weather_override else None,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/recommendations")
    def get_recommendations(
        date_start: str | None = None,
        date_end: str | None = None,
        store_id: str | None = None,
        product_id: str | None = None,
        category: str | None = None,
        region: str | None = None,
        lead_time_days: float = Query(3.0, ge=0, le=60),
        safety_days: float = Query(1.5, ge=0, le=60),
        target_cover_days: float = Query(7.0, ge=1, le=90),
    ) -> dict[str, Any]:
        ds = _require_dataset()
        alert_cfg = state.db.get_alert_settings()
        return compute_recommendations(
            ds.df,
            _parse_filters(date_start, date_end, store_id, product_id, category, region),
            bundle=state.engine.bundle,
            lead_time_days=lead_time_days,
            safety_days=safety_days,
            target_cover_days=target_cover_days,
            low_cover_days=float(alert_cfg["low_cover_days"]),
            excess_cover_days=float(alert_cfg["excess_cover_days"]),
        )

    @app.post("/api/what-if")
    def what_if(req: WhatIfRequest) -> dict[str, Any]:
        ds = _require_dataset()
        try:
            return run_what_if_simulation(
                ds.df,
                store_id=req.store_id,
                product_id=req.product_id,
                category=req.category,
                horizon_days=req.horizon_days,
                discount_pct=req.discount_pct,
                demand_multiplier_pct=req.demand_multiplier_pct,
                price_change_pct=req.price_change_pct,
                reorder_allocation_units=req.reorder_allocation_units,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/reports/generate")
    def generate_report(
        period: str = Query("weekly"),
        fmt: str = Query("json"),
        date_start: str | None = None,
        date_end: str | None = None,
        store_id: str | None = None,
        product_id: str | None = None,
        category: str | None = None,
        region: str | None = None,
    ):
        ds = _require_dataset()
        try:
            report = generate_business_report(
                ds.df,
                _parse_filters(date_start, date_end, store_id, product_id, category, region),
                period=period,
                bundle=state.engine.bundle,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if fmt == "csv":
            csv_body = report_to_csv(report)
            return PlainTextResponse(
                content=csv_body,
                media_type="text/csv",
                headers={"Content-Disposition": f'attachment; filename="retail_report_{period}.csv"'},
            )
        if fmt == "html":
            html_body = report_to_html(report)
            return HTMLResponse(
                content=html_body,
                headers={"Content-Disposition": f'attachment; filename="retail_report_{period}.html"'},
            )
        return report

    @app.get("/api/po-drafts")
    def list_pos() -> dict[str, Any]:
        return {"drafts": state.db.list_po_drafts()}

    @app.post("/api/po-drafts")
    def create_po(req: PODraftCreateRequest) -> dict[str, Any]:
        items_dicts = [it.model_dump() for it in req.items]
        draft = state.db.create_po_draft(
            items=items_dicts,
            lead_time_days=req.lead_time_days,
            safety_days=req.safety_days,
            target_cover_days=req.target_cover_days,
            manager_notes=req.manager_notes,
        )
        return draft

    @app.patch("/api/po-drafts/{po_id}")
    def update_po(po_id: int, req: PODraftUpdateRequest) -> dict[str, Any]:
        updated = state.db.update_po_status(po_id, status=req.status, manager_notes=req.manager_notes)
        if not updated:
            raise HTTPException(status_code=404, detail="Purchase order draft not found.")
        return updated

    @app.delete("/api/po-drafts/{po_id}")
    def delete_po(po_id: int) -> dict[str, Any]:
        deleted = state.db.delete_po_draft(po_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Purchase order draft not found.")
        return {"deleted": True, "id": po_id}

    @app.get("/api/po-drafts/{po_id}/export")
    def export_po(po_id: int, fmt: str = Query("html")):
        po = state.db.get_po_draft(po_id)
        if not po:
            raise HTTPException(status_code=404, detail="Purchase order draft not found.")
        if fmt == "csv":
            return PlainTextResponse(
                content=po_draft_to_csv(po),
                media_type="text/csv",
                headers={"Content-Disposition": f'attachment; filename="{po["po_number"]}.csv"'},
            )
        return HTMLResponse(
            content=po_draft_to_html(po),
            headers={"Content-Disposition": f'attachment; filename="{po["po_number"]}.html"'},
        )

    @app.post("/api/assistant/ask")
    def ask_assistant(req: AssistantAskRequest) -> dict[str, Any]:
        ds = _require_dataset()
        try:
            return state.assistant.answer(
                question=req.question,
                full_df=ds.df,
                filters=_parse_filters(
                    req.date_start, req.date_end, req.store_id, req.product_id, req.category, req.region
                ),
                bundle=state.engine.bundle,
                alert_settings=state.db.get_alert_settings(),
                alert_states=state.db.get_alert_states(),
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/alerts")
    def get_alerts(
        date_start: str | None = None,
        date_end: str | None = None,
        store_id: str | None = None,
        product_id: str | None = None,
        category: str | None = None,
        region: str | None = None,
    ) -> dict[str, Any]:
        ds = _require_dataset()
        cfg = state.db.get_alert_settings()
        states = state.db.get_alert_states()
        alerts = compute_alerts(
            ds.df,
            _parse_filters(date_start, date_end, store_id, product_id, category, region),
            bundle=state.engine.bundle,
            settings_dict=cfg,
            alert_states=states,
        )
        return {"settings": cfg, "alerts": alerts}

    @app.post("/api/alerts/settings")
    def update_alert_settings(req: AlertSettingsRequest) -> dict[str, Any]:
        if req.excess_cover_days <= req.low_cover_days:
            raise HTTPException(
                status_code=400,
                detail="Excess cover days threshold must be greater than low cover days threshold.",
            )
        return state.db.update_alert_settings(
            low_cover_days=req.low_cover_days,
            excess_cover_days=req.excess_cover_days,
            demand_change_pct=req.demand_change_pct,
        )

    @app.post("/api/alerts/state")
    def update_alert_state(req: AlertStateRequest) -> dict[str, Any]:
        return state.db.set_alert_state(req.alert_key, req.status)

    @app.post("/api/dataset/upload")
    async def upload_dataset(file: UploadFile = File(...)) -> dict[str, Any]:
        if not file.filename or not file.filename.lower().endswith(".csv"):
            raise HTTPException(status_code=400, detail="Only .csv files are accepted.")

        content = await file.read()
        if len(content) > state.settings.max_upload_bytes:
            raise HTTPException(status_code=400, detail="Uploaded CSV exceeds 25 MB size limit.")

        upload_target = state.settings.artifacts_dir / "uploaded_retail_inventory.csv"
        upload_target.parent.mkdir(parents=True, exist_ok=True)
        upload_target.write_bytes(content)

        try:
            bundle = load_and_validate_csv(upload_target)
            state.engine.fit_or_load(bundle.df, force_retrain=True)
        except DatasetValidationError as exc:
            upload_target.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            upload_target.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail=f"Failed to process uploaded CSV: {exc}") from exc

        state.dataset = bundle
        state.startup_error = None
        return {"ok": True, "audit": bundle.audit}

    @app.get("/api/suppliers/template")
    def download_supplier_template():
        return PlainTextResponse(
            content=supplier_template_csv(),
            media_type="text/csv",
            headers={"Content-Disposition": 'attachment; filename="supplier_catalog_template.csv"'},
        )

    @app.get("/api/suppliers/quotes")
    def get_supplier_quotes(product_id: str | None = None) -> dict[str, Any]:
        return {"quotes": state.db.list_supplier_quotes(product_id=product_id)}

    @app.post("/api/suppliers/quotes")
    def create_supplier_quote(req: SupplierQuoteRequest) -> dict[str, Any]:
        ds = _require_dataset()
        pid = req.product_id.strip().upper()
        valid_pids = set(ds.df["Product ID"].unique().tolist())
        if pid not in valid_pids:
            raise HTTPException(
                status_code=400,
                detail=f"Product ID '{pid}' was not found in the active dataset.",
            )
        return state.db.add_supplier_quote(
            product_id=pid,
            supplier_name=req.supplier_name,
            unit_cost=req.unit_cost,
            lead_time_days=req.lead_time_days,
            moq=req.moq,
            on_time_rate_pct=req.on_time_rate_pct,
            notes=req.notes,
        )

    @app.delete("/api/suppliers/quotes/{quote_id}")
    def remove_supplier_quote(quote_id: int) -> dict[str, Any]:
        if not state.db.delete_supplier_quote(quote_id):
            raise HTTPException(status_code=404, detail="Supplier quote not found.")
        return {"deleted": True, "id": quote_id}

    @app.post("/api/suppliers/upload")
    async def upload_supplier_csv(file: UploadFile = File(...)) -> dict[str, Any]:
        ds = _require_dataset()
        if not file.filename or not file.filename.lower().endswith(".csv"):
            raise HTTPException(status_code=400, detail="Only .csv files are accepted.")
        content = await file.read()
        if len(content) > 5 * 1024 * 1024:
            raise HTTPException(status_code=400, detail="Supplier CSV exceeds 5 MB limit.")

        valid_pids = set(ds.df["Product ID"].unique().tolist())
        try:
            parsed = parse_supplier_csv(content, valid_product_ids=valid_pids)
        except SupplierValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        inserted = state.db.bulk_insert_supplier_quotes(parsed)
        return {"ok": True, "imported_count": inserted}

    @app.get("/api/suppliers/compare")
    def compare_suppliers(
        product_id: str | None = Query("ALL"),
        order_qty: int = Query(150, ge=1, le=100000),
        cost_weight: float = Query(0.5, ge=0, le=1),
        lead_weight: float = Query(0.25, ge=0, le=1),
        reliability_weight: float = Query(0.25, ge=0, le=1),
    ) -> dict[str, Any]:
        ds = _require_dataset()
        quotes = state.db.list_supplier_quotes()
        return compare_supplier_quotes(
            quotes=quotes,
            primary_df=ds.df,
            product_id=product_id,
            order_qty=order_qty,
            cost_weight=cost_weight,
            lead_weight=lead_weight,
            reliability_weight=reliability_weight,
        )

    @app.get("/api/integrations")
    def get_integrations_status() -> dict[str, Any]:
        quotes = state.db.list_supplier_quotes()
        return {
            "llm_api": {
                "configured": state.assistant.llm_configured,
                "model": state.settings.llm_model if state.assistant.llm_configured else None,
                "base_url": state.settings.llm_base_url if state.assistant.llm_configured else None,
                "env_var": "OPENAI_API_KEY",
                "status": "Active (Server-Side .env)" if state.assistant.llm_configured else "Local Grounded Mode (No API Key Required)",
            },
            "supplier_secondary_data": {
                "quotes_loaded": len(quotes),
                "status": f"{len(quotes)} user-provided quote(s) loaded" if quotes else "Not loaded (Primary CSV lacks supplier/cost columns)",
            },
            "deep_learning_lstm": state.engine.bundle.lstm_status if state.engine.bundle else {"active": False},
            "database": "SQLite local store (artifacts/retail_platform.db)",
            "external_connectors": [
                {"name": "POS / ERP Real-Time Sync", "status": "Not connected (Static CSV Prototype)"},
                {"name": "Live Weather / Holiday API", "status": "Not connected (Uses CSV Weather & Holiday columns)"},
                {"name": "Automated Supplier EDI / Payment", "status": "Disabled by design (POs stay human-approved drafts)"},
            ],
        }

    @app.post("/api/integrations/test-llm")
    def test_llm_connection() -> dict[str, Any]:
        if not state.assistant.llm_configured:
            return {
                "ok": False,
                "configured": False,
                "message": (
                    "OPENAI_API_KEY is not set in .env. The Retail Assistant is running in "
                    "Local Grounded Analytics Mode (zero external calls)."
                ),
            }
        try:
            with httpx.Client(timeout=10.0) as client:
                resp = client.post(
                    f"{state.settings.llm_base_url}/chat/completions",
                    headers={
                        "Authorization": f"Bearer {state.settings.openai_api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": state.settings.llm_model,
                        "max_tokens": 8,
                        "messages": [{"role": "user", "content": "Reply OK"}],
                    },
                )
                resp.raise_for_status()
                return {
                    "ok": True,
                    "configured": True,
                    "message": f"Connected successfully to {state.settings.llm_model}.",
                }
        except Exception as exc:
            return {
                "ok": False,
                "configured": True,
                "message": f"LLM endpoint check failed ({exc.__class__.__name__}); assistant falls back to Local Mode.",
            }

    @app.get("/api/roadmap/mysql-schema")
    def download_mysql_schema():
        ddl = """-- MySQL 8.0+ Production Migration Schema (Future Implementation)
-- Matches the local SQLite prototype tables + primary retail inventory fact table.

CREATE DATABASE IF NOT EXISTS retail_intelligence CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
USE retail_intelligence;

CREATE TABLE IF NOT EXISTS users (
  id BIGINT AUTO_INCREMENT PRIMARY KEY,
  email VARCHAR(190) NOT NULL UNIQUE,
  full_name VARCHAR(120) NOT NULL,
  role VARCHAR(40) NOT NULL,
  password_hash VARCHAR(255) NOT NULL,
  created_at DATETIME NOT NULL
);

CREATE TABLE IF NOT EXISTS retail_inventory_facts (
  id BIGINT AUTO_INCREMENT PRIMARY KEY,
  obs_date DATE NOT NULL,
  store_id VARCHAR(16) NOT NULL,
  product_id VARCHAR(16) NOT NULL,
  category VARCHAR(64) NOT NULL,
  region VARCHAR(64) NOT NULL,
  inventory_level INT NOT NULL,
  units_sold INT NOT NULL,
  units_ordered INT NOT NULL,
  demand_forecast DECIMAL(10,2) NULL,
  price DECIMAL(10,2) NOT NULL,
  discount DECIMAL(5,2) NOT NULL,
  weather_condition VARCHAR(32) NOT NULL,
  holiday_promotion TINYINT(1) NOT NULL,
  competitor_pricing DECIMAL(10,2) NOT NULL,
  seasonality VARCHAR(32) NOT NULL,
  INDEX idx_store_prod_date (store_id, product_id, obs_date)
);

CREATE TABLE IF NOT EXISTS po_drafts (
  id BIGINT AUTO_INCREMENT PRIMARY KEY,
  po_number VARCHAR(64) NOT NULL UNIQUE,
  status VARCHAR(64) NOT NULL,
  created_at DATETIME NOT NULL,
  updated_at DATETIME NOT NULL,
  lead_time_days DECIMAL(6,2) NOT NULL,
  safety_days DECIMAL(6,2) NOT NULL,
  target_cover_days DECIMAL(6,2) NOT NULL,
  manager_notes TEXT NOT NULL,
  items_json JSON NOT NULL
);

CREATE TABLE IF NOT EXISTS supplier_quotes (
  id BIGINT AUTO_INCREMENT PRIMARY KEY,
  product_id VARCHAR(16) NOT NULL,
  supplier_name VARCHAR(120) NOT NULL,
  unit_cost DECIMAL(10,2) NOT NULL,
  lead_time_days DECIMAL(6,2) NOT NULL,
  moq INT NOT NULL,
  on_time_rate_pct DECIMAL(5,2) NOT NULL,
  notes VARCHAR(300) NOT NULL,
  created_at DATETIME NOT NULL,
  INDEX idx_supplier_prod (product_id)
);

CREATE TABLE IF NOT EXISTS alert_settings (
  id TINYINT PRIMARY KEY,
  low_cover_days DECIMAL(6,2) NOT NULL,
  excess_cover_days DECIMAL(6,2) NOT NULL,
  demand_change_pct DECIMAL(6,2) NOT NULL,
  updated_at DATETIME NOT NULL
);

CREATE TABLE IF NOT EXISTS alert_states (
  alert_key VARCHAR(120) PRIMARY KEY,
  status VARCHAR(32) NOT NULL,
  updated_at DATETIME NOT NULL
);
"""
        return PlainTextResponse(
            content=ddl,
            media_type="text/sql",
            headers={"Content-Disposition": 'attachment; filename="retail_intelligence_mysql.sql"'},
        )

    @app.post("/api/roadmap/test-pos-payload")
    def test_pos_webhook_payload(req: PosDryRunRequest) -> dict[str, Any]:
        ds = _require_dataset()
        known_stores = set(ds.df["Store ID"].unique().tolist())
        known_products = set(ds.df["Product ID"].unique().tolist())
        warnings = []
        if req.store_id not in known_stores:
            warnings.append(f"Store ID '{req.store_id}' is new (not in historical CSV).")
        if req.product_id not in known_products:
            warnings.append(f"Product ID '{req.product_id}' is new (not in historical CSV).")
        if req.units_sold > req.inventory_level:
            warnings.append("Units Sold exceeds Inventory Level (check stock count / backorder sync).")
        return {
            "dry_run": True,
            "schema_valid": True,
            "persisted": False,
            "warnings": warnings,
            "message": (
                "Dry-run POS event validated against platform schema. "
                "Live POS webhook persistence is a future production connector (not active in CSV prototype)."
            ),
        }

    return app


app = create_app()


def _pick_port(host: str, preferred_port: int) -> int:
    """Return preferred_port if free; otherwise pick the next free port in [preferred_port+1, preferred_port+25]."""
    for candidate in range(preferred_port, preferred_port + 26):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind((host, candidate))
                if candidate != preferred_port:
                    logger.warning(
                        "Port %d is already in use; starting server on http://%s:%d instead.",
                        preferred_port,
                        host,
                        candidate,
                    )
                return candidate
            except OSError:
                continue
    return preferred_port


def main() -> None:
    parser = argparse.ArgumentParser(description="AI-Powered Retail Store Intelligence Platform")
    parser.add_argument("--data-path", type=str, default=None, help="Path to retail_store_inventory.csv")
    parser.add_argument("--host", type=str, default=None, help="Bind host (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=None, help="Bind port (default 8000)")
    args = parser.parse_args()

    settings = Settings()
    host = args.host or settings.app_host
    port = args.port if args.port is not None else _pick_port(host, settings.app_port)
    logger.info("Open dashboard at http://%s:%d", host, port)
    custom_app = create_app(settings=settings, data_path=args.data_path)
    uvicorn.run(
        custom_app,
        host=host,
        port=port,
        log_level="info",
    )


if __name__ == "__main__":
    main()
