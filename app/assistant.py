"""Grounded Retail Intelligence Assistant (Local Analytics RAG + Optional LLM)."""

from __future__ import annotations

import json
import re
from typing import Any

import httpx
import pandas as pd

from app.analytics import compute_alerts, compute_overview, compute_recommendations
from app.config import Settings
from app.data_loader import FilterParams
from app.forecasting import ForecastingBundle


class RetailAssistant:
    """Answers manager questions grounded strictly in filtered dataset facts & model outputs."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    @property
    def llm_configured(self) -> bool:
        return bool(self.settings.openai_api_key)

    def mode_info(self) -> dict[str, Any]:
        return {
            "llm_configured": self.llm_configured,
            "active_mode": (
                f"Optional LLM ({self.settings.llm_model}) + Local Context"
                if self.llm_configured
                else "Local Grounded Analytics Mode (No API key required)"
            ),
        }

    def answer(
        self,
        question: str,
        full_df: pd.DataFrame,
        filters: FilterParams,
        bundle: ForecastingBundle | None,
        alert_settings: dict[str, Any],
        alert_states: dict[str, str],
    ) -> dict[str, Any]:
        q_clean = question.strip()
        if not q_clean:
            raise ValueError("Please enter a question for the retail assistant.")

        # Detect any explicit Store or Product mentioned in the question to narrow context if appropriate
        store_match = re.search(r"\b(S\d{3})\b", q_clean.upper())
        prod_match = re.search(r"\b(P\d{4})\b", q_clean.upper())

        effective_filters = FilterParams(
            date_start=filters.date_start,
            date_end=filters.date_end,
            store_id=store_match.group(1) if store_match else filters.store_id,
            product_id=prod_match.group(1) if prod_match else filters.product_id,
            category=filters.category,
            region=filters.region,
        )

        context = self._build_grounded_context(
            full_df=full_df,
            filters=effective_filters,
            bundle=bundle,
            alert_settings=alert_settings,
            alert_states=alert_states,
        )

        if self.llm_configured:
            llm_reply = self._try_llm(q_clean, context)
            if llm_reply is not None:
                return {
                    "mode": f"llm:{self.settings.llm_model}",
                    "answer": llm_reply,
                    "context_scope": context["scope"],
                }

        local_reply = self._deterministic_answer(q_clean, context)
        return {
            "mode": "local_analytics",
            "answer": local_reply,
            "context_scope": context["scope"],
        }

    def _build_grounded_context(
        self,
        full_df: pd.DataFrame,
        filters: FilterParams,
        bundle: ForecastingBundle | None,
        alert_settings: dict[str, Any],
        alert_states: dict[str, str],
    ) -> dict[str, Any]:
        overview = compute_overview(
            full_df,
            filters,
            bundle=bundle,
            low_cover_days=float(alert_settings.get("low_cover_days", 2.0)),
            excess_cover_days=float(alert_settings.get("excess_cover_days", 10.0)),
        )
        recs = compute_recommendations(
            full_df,
            filters,
            bundle=bundle,
            low_cover_days=float(alert_settings.get("low_cover_days", 2.0)),
            excess_cover_days=float(alert_settings.get("excess_cover_days", 10.0)),
        )
        alerts = compute_alerts(full_df, filters, bundle, alert_settings, alert_states)

        model_summary: dict[str, Any] = {}
        if bundle is not None:
            model_summary = {
                "split": bundle.split_info,
                "regression_metrics": bundle.metrics_table,
                "stockout_classifier": bundle.stockout_metrics,
                "lstm_status": bundle.lstm_status["message"],
            }

        return {
            "scope": {
                "date_start": filters.date_start or overview.get("kpis", {}).get("date_start"),
                "date_end": filters.date_end or overview.get("kpis", {}).get("date_end"),
                "store_id": filters.store_id or "ALL",
                "product_id": filters.product_id or "ALL",
                "category": filters.category or "ALL",
                "region": filters.region or "ALL",
            },
            "empty": overview.get("empty", False),
            "kpis": overview.get("kpis", {}),
            "drivers": overview.get("drivers", {}),
            "top_reorders": recs["reorders"][:8],
            "top_slow_moving": recs["slow_moving"][:8],
            "top_transfers": recs["transfers"][:8],
            "active_alerts_count": sum(1 for a in alerts if a["status"] == "active"),
            "top_alerts": [a for a in alerts if a["status"] == "active"][:8],
            "models": model_summary,
            "unavailable_fields": [
                "Product names & store names",
                "Supplier names & lead times",
                "Unit cost, wholesale cost & profit margins",
                "Shelf life / expiration dates & geographic coordinates",
            ],
        }

    def _try_llm(self, question: str, context: dict[str, Any]) -> str | None:
        system_prompt = (
            "You are a grounded Retail Store Intelligence Assistant. "
            "Answer ONLY using the JSON context provided below. "
            "Never invent product names, store names, suppliers, unit costs, profit margins, or metrics not in the JSON. "
            "Clearly label observed facts vs model estimates vs rule-based recommendations. "
            "If the data cannot answer a question (e.g., profit margin or supplier), state that clearly."
        )
        payload = {
            "model": self.settings.llm_model,
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Context JSON:\n{json.dumps(context, default=str)}\n\nQuestion: {question}"},
            ],
        }
        try:
            with httpx.Client(timeout=20.0) as client:
                resp = client.post(
                    f"{self.settings.llm_base_url}/chat/completions",
                    headers={
                        "Authorization": f"Bearer {self.settings.openai_api_key}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                )
                resp.raise_for_status()
                data = resp.json()
                return data["choices"][0]["message"]["content"].strip()
        except Exception:
            return None

    @staticmethod
    def _deterministic_answer(question: str, ctx: dict[str, Any]) -> str:
        q = question.lower()
        scope = ctx["scope"]
        scope_label = (
            f"Scope: {scope['date_start']} to {scope['date_end']}, "
            f"Store={scope['store_id']}, Product={scope['product_id']}, "
            f"Category={scope['category']}, Region={scope['region']}."
        )

        if ctx.get("empty"):
            return (
                f"{scope_label}\n\n"
                "No historical records match these filters, so metrics cannot be computed. "
                "Try resetting or broadening the filters."
            )

        # Explicitly decline unprovided fields
        if any(w in q for w in ["margin", "profit", "cost", "supplier", "vendor", "shelf life", "expir", "latitude", "longitude", "coordinates"]):
            return (
                f"{scope_label}\n\n"
                "The supplied CSV (`retail_store_inventory.csv`) does **not** include unit cost, profit margin, "
                "supplier name, lead time, shelf life, or geographic coordinates, so I cannot compute or fabricate that metric.\n\n"
                "Available revenue metric (observed proxy): **Estimated Gross Revenue** = "
                f"**${ctx['kpis']['estimated_gross_revenue']:,.2f}** "
                "(computed strictly from listed `Price * (1 - Discount/100) * Units Sold`)."
            )

        # Model accuracy / forecast explanation
        if any(w in q for w in ["model", "accuracy", "mae", "rmse", "f1", "precision", "recall", "lstm", "forecast", "explain"]):
            models = ctx.get("models", {})
            split = models.get("split", {})
            reg_lines = "\n".join(
                f"- **{m['model_name']}** ({m['feature_scope']}): "
                f"Val MAE **{m['val_mae']}** / RMSE **{m['val_rmse']}**, "
                f"Test MAE **{m['test_mae']}** / RMSE **{m['test_rmse']}**"
                for m in models.get("regression_metrics", [])
            )
            cls = models.get("stockout_classifier", {})
            return (
                f"{scope_label}\n\n"
                "**Model Evaluation (Chronological Split — No Target Leakage):**\n"
                f"- Target: `Units Sold` (CSV `Demand Forecast` excluded from features)\n"
                f"- Train: {split.get('train_start')}..{split.get('train_end')} ({split.get('train_rows', 0):,} rows)\n"
                f"- Val: {split.get('val_start')}..{split.get('val_end')} ({split.get('val_rows', 0):,} rows)\n"
                f"- Test: {split.get('test_start')}..{split.get('test_end')} ({split.get('test_rows', 0):,} rows)\n\n"
                f"{reg_lines}\n\n"
                "**Low Ending-Stock Risk Classifier (`Inventory Level - Units Sold < 30`):**\n"
                f"- Positive rate: {cls.get('test_positive_rate_pct', 0)}% on test split\n"
                f"- Test Precision **{cls.get('test_precision', 0)}**, Recall **{cls.get('test_recall', 0)}**, F1 **{cls.get('test_f1', 0)}**\n"
                f"- Deep Learning status: {models.get('lstm_status', 'Not active')}"
            )

        # Stockout risk / low stock / alerts
        if any(w in q for w in ["stockout", "risk", "low stock", "critical", "shortage", "alert"]):
            reorders = [r for r in ctx["top_reorders"] if r["risk_status"] in {"CRITICAL_LOW_STOCK", "WATCH"}][:5]
            if not reorders:
                return f"{scope_label}\n\nNo items are currently flagged as Critical Low Stock or Watch under active thresholds."
            lines = "\n".join(
                f"- **{r['store_id']} / {r['product_id']}** ({r['risk_status']}): "
                f"On hand **{r['current_inventory']:.0f}u**, 30d avg **{r['avg_30d_sold']} u/d** "
                f"(~**{r['days_of_cover']}d** cover), model next-day est. **{r['next_day_forecast']}u**, "
                f"suggested draft reorder **{r['suggested_reorder_qty']}u** (rule estimate)."
                for r in reorders
            )
            return (
                f"{scope_label}\n\n"
                f"**Top Low-Cover / Stockout-Risk Items** (Active alerts in scope: **{ctx['active_alerts_count']}**):\n"
                f"{lines}\n\n"
                "*Note: Reorder quantities are conservative estimates using configurable lead-time/safety-day defaults.*"
            )

        # Transfers
        if any(w in q for w in ["transfer", "move", "reallocate", "between store"]):
            transfers = ctx["top_transfers"][:5]
            if not transfers:
                return f"{scope_label}\n\nNo conservative inter-store stock transfers meet the minimum surplus/deficit criteria right now."
            lines = "\n".join(
                f"- **{t['product_id']}**: Move **{t['transfer_qty']}u** from **{t['from_store']}** "
                f"({t['from_store_inventory']:.0f}u on hand, {t['from_store_cover_days']}d cover) → **{t['to_store']}** "
                f"({t['to_store_inventory']:.0f}u on hand, {t['to_store_cover_days']}d cover)."
                for t in transfers
            )
            return f"{scope_label}\n\n**Top Conserved Stock Transfer Suggestions (Rule Estimates):**\n{lines}"

        # Excess / slow-moving
        if any(w in q for w in ["excess", "slow", "overstock"]):
            slow = ctx["top_slow_moving"][:5]
            if not slow:
                return f"{scope_label}\n\nNo items meet the Excess / Slow-Moving threshold in this filtered slice."
            lines = "\n".join(
                f"- **{s['store_id']} / {s['product_id']}**: On hand **{s['current_inventory']:.0f}u**, "
                f"~**{s['days_of_cover']}d** cover, 7d vs 30d demand **{s['demand_change_pct']:+.1f}%**. "
                f"Action: {s['suggested_action']}"
                for s in slow
            )
            return f"{scope_label}\n\n**Excess & Slow-Moving Inventory:**\n{lines}"

        # Weather, holiday, discount, competitor, seasonality
        if any(w in q for w in ["weather", "holiday", "promo", "discount", "competitor", "season", "price", "driver"]):
            drv = ctx["drivers"]
            weather_s = ", ".join(f"{w['label']}: {w['avg_units_sold']} u/row" for w in drv.get("weather", []))
            holiday_s = ", ".join(f"{h['label']}: {h['avg_units_sold']} u/row" for h in drv.get("holiday", []))
            disc_s = ", ".join(f"{d['label']}: {d['avg_units_sold']} u/row" for d in drv.get("discount", []))
            comp_s = ", ".join(f"{c['label']}: {c['avg_units_sold']} u/row" for c in drv.get("competitor_price", []))
            season_s = ", ".join(f"{s['label']}: {s['avg_units_sold']} u/row" for s in drv.get("seasonality", []))
            return (
                f"{scope_label}\n\n"
                "**Observed Demand Drivers (Average Units Sold per Record):**\n"
                f"- **Weather:** {weather_s}\n"
                f"- **Holiday/Promotion:** {holiday_s}\n"
                f"- **Discount Tiers:** {disc_s}\n"
                f"- **Seasonality:** {season_s}\n"
                f"- **Competitor Price Position:** {comp_s}"
            )

        # Reorder / PO
        if any(w in q for w in ["reorder", "purchase order", "po", "order"]):
            reorders = ctx["top_reorders"][:5]
            if not reorders:
                return f"{scope_label}\n\nNo positive reorder recommendations are triggered under current thresholds."
            lines = "\n".join(
                f"- **{r['store_id']} / {r['product_id']}**: Suggest **{r['suggested_reorder_qty']}u** "
                f"(On hand {r['current_inventory']:.0f}u, 30d avg {r['avg_30d_sold']} u/d, status `{r['risk_status']}`)."
                for r in reorders
            )
            return (
                f"{scope_label}\n\n**Top Conservative Reorder Suggestions (Draft Estimates):**\n{lines}\n\n"
                "You can adjust quantities in the **Recommendations** tab and save a **Purchase Order Draft** "
                "(supplier & cost fields remain marked as not provided)."
            )

        # Default executive summary
        k = ctx["kpis"]
        top_cat = ctx["drivers"].get("category", [{}])[0]
        return (
            f"{scope_label}\n\n"
            "**Observed Business Performance Summary:**\n"
            f"- **Total Units Sold:** {k['total_units_sold']:,.0f} across {k['unique_days']} day(s) "
            f"(avg {k['avg_daily_units_sold']:,.1f} u/day)\n"
            f"- **Estimated Gross Revenue:** ${k['estimated_gross_revenue']:,.2f} (from listed price & discount; costs not in CSV)\n"
            f"- **Latest Inventory Snapshot ({k['snapshot_date']}):** {k['snapshot_inventory_units']:,.0f} units across {k['snapshot_pairs']} store-product pairs\n"
            f"- **Risk Counts:** {k['critical_low_stock_count']} critical low-stock, {k['watch_stock_count']} watch, {k['excess_slow_moving_count']} excess/slow-moving\n"
            f"- **Top Category (in scope):** {top_cat.get('label', 'N/A')} ({top_cat.get('total_units_sold', 0):,.0f} units sold)\n\n"
            "Ask me about **stockout risks**, **reorder/transfer suggestions**, **weather/holiday/discount drivers**, or **forecast model accuracy**."
        )
