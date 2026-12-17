"""Business analytics, inventory risk detection, recommendations, what-if, and alerts."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from app.data_loader import FilterParams, apply_filters
from app.forecasting import ForecastingBundle


def compute_overview(
    df: pd.DataFrame,
    filters: FilterParams,
    bundle: ForecastingBundle | None = None,
    low_cover_days: float = 2.0,
    excess_cover_days: float = 10.0,
) -> dict[str, Any]:
    """Compute overview KPIs, time-series trends, and driver breakdowns."""
    filtered = apply_filters(df, filters)
    if filtered.empty:
        return {
            "empty": True,
            "message": "No records match the selected filters. Try widening the date range or resetting filters.",
            "kpis": {},
            "daily_trend": [],
            "drivers": {},
        }

    # Latest snapshot within filtered scope: latest row per (Store ID, Product ID)
    latest_per_pair = (
        filtered.sort_values("Date")
        .groupby(["Store ID", "Product ID"], as_index=False)
        .tail(1)
    )
    snapshot_inventory = float(latest_per_pair["Inventory Level"].sum())
    snapshot_date_max = latest_per_pair["Date"].max().strftime("%Y-%m-%d")

    unique_days = max(1, int(filtered["Date"].nunique()))
    total_sold = float(filtered["Units Sold"].sum())
    total_ordered = float(filtered["Units Ordered"].sum())
    est_revenue = float(filtered["Estimated Revenue"].sum())
    stock_capped_rows = int((filtered["Units Sold"] >= filtered["Inventory Level"]).sum())

    # Risk counts from snapshot
    snapshot_rows = compute_inventory_snapshot(
        full_df=df,
        filters=filters,
        bundle=bundle,
        low_cover_days=low_cover_days,
        excess_cover_days=excess_cover_days,
    )
    low_stock_count = sum(1 for r in snapshot_rows if r["risk_status"] == "CRITICAL_LOW_STOCK")
    watch_count = sum(1 for r in snapshot_rows if r["risk_status"] == "WATCH")
    excess_count = sum(1 for r in snapshot_rows if r["risk_status"] == "EXCESS_SLOW_MOVING")

    # Daily trend
    daily = (
        filtered.groupby("Date", as_index=False)
        .agg(
            units_sold=("Units Sold", "sum"),
            inventory_level=("Inventory Level", "sum"),
            units_ordered=("Units Ordered", "sum"),
            csv_demand_forecast=("Demand Forecast", "sum"),
        )
        .sort_values("Date")
    )
    daily_trend = [
        {
            "date": r["Date"].strftime("%Y-%m-%d"),
            "units_sold": round(float(r["units_sold"]), 1),
            "inventory_level": round(float(r["inventory_level"]), 1),
            "units_ordered": round(float(r["units_ordered"]), 1),
            "csv_demand_forecast": round(float(r["csv_demand_forecast"]), 1),
        }
        for _, r in daily.iterrows()
    ]

    # Driver breakdowns
    def _group_driver(col: str) -> list[dict[str, Any]]:
        grp = (
            filtered.groupby(col, as_index=False)
            .agg(
                total_units_sold=("Units Sold", "sum"),
                avg_units_sold=("Units Sold", "mean"),
                avg_inventory=("Inventory Level", "mean"),
                est_revenue=("Estimated Revenue", "sum"),
                records=("Units Sold", "count"),
            )
            .sort_values("total_units_sold", ascending=False)
        )
        return [
            {
                "label": str(r[col]),
                "total_units_sold": round(float(r["total_units_sold"]), 1),
                "avg_units_sold": round(float(r["avg_units_sold"]), 2),
                "avg_inventory": round(float(r["avg_inventory"]), 2),
                "est_revenue": round(float(r["est_revenue"]), 2),
                "records": int(r["records"]),
            }
            for _, r in grp.iterrows()
        ]

    # Competitor price positioning bucket
    comp_df = filtered.copy()
    rel_gap = (comp_df["Price"] - comp_df["Competitor Pricing"]) / comp_df["Competitor Pricing"].clip(lower=0.01)
    comp_df["Price Position"] = np.where(
        rel_gap < -0.02,
        "Lower than Competitor (>2% cheaper)",
        np.where(rel_gap > 0.02, "Higher than Competitor (>2% pricier)", "Near Parity (+/-2%)"),
    )

    def _group_comp() -> list[dict[str, Any]]:
        grp = comp_df.groupby("Price Position", as_index=False).agg(
            avg_units_sold=("Units Sold", "mean"),
            total_units_sold=("Units Sold", "sum"),
            records=("Units Sold", "count"),
        )
        return [
            {
                "label": str(r["Price Position"]),
                "avg_units_sold": round(float(r["avg_units_sold"]), 2),
                "total_units_sold": round(float(r["total_units_sold"]), 1),
                "records": int(r["records"]),
            }
            for _, r in grp.iterrows()
        ]

    holiday_df = filtered.copy()
    holiday_df["Holiday Label"] = np.where(
        holiday_df["Holiday/Promotion"] >= 0.5, "Holiday / Promo Active", "Regular Day"
    )
    holiday_grp = holiday_df.groupby("Holiday Label", as_index=False).agg(
        avg_units_sold=("Units Sold", "mean"),
        total_units_sold=("Units Sold", "sum"),
        records=("Units Sold", "count"),
    )
    holiday_drivers = [
        {
            "label": str(r["Holiday Label"]),
            "avg_units_sold": round(float(r["avg_units_sold"]), 2),
            "total_units_sold": round(float(r["total_units_sold"]), 1),
            "records": int(r["records"]),
        }
        for _, r in holiday_grp.iterrows()
    ]

    discount_df = filtered.copy()
    discount_df["Discount Tier"] = discount_df["Discount"].astype(int).astype(str) + "%"
    discount_grp = (
        discount_df.groupby(["Discount", "Discount Tier"], as_index=False)
        .agg(
            avg_units_sold=("Units Sold", "mean"),
            total_units_sold=("Units Sold", "sum"),
            records=("Units Sold", "count"),
        )
        .sort_values("Discount")
    )
    discount_drivers = [
        {
            "label": str(r["Discount Tier"]),
            "avg_units_sold": round(float(r["avg_units_sold"]), 2),
            "total_units_sold": round(float(r["total_units_sold"]), 1),
            "records": int(r["records"]),
        }
        for _, r in discount_grp.iterrows()
    ]

    return {
        "empty": False,
        "kpis": {
            "date_start": filtered["Date"].min().strftime("%Y-%m-%d"),
            "date_end": filtered["Date"].max().strftime("%Y-%m-%d"),
            "filtered_rows": int(len(filtered)),
            "unique_days": unique_days,
            "total_units_sold": round(total_sold, 0),
            "avg_daily_units_sold": round(total_sold / unique_days, 1),
            "total_units_ordered": round(total_ordered, 0),
            "estimated_gross_revenue": round(est_revenue, 2),
            "snapshot_inventory_units": round(snapshot_inventory, 0),
            "snapshot_date": snapshot_date_max,
            "snapshot_pairs": int(len(latest_per_pair)),
            "stock_capped_rows": stock_capped_rows,
            "critical_low_stock_count": low_stock_count,
            "watch_stock_count": watch_count,
            "excess_slow_moving_count": excess_count,
        },
        "daily_trend": daily_trend,
        "drivers": {
            "category": _group_driver("Category"),
            "region": _group_driver("Region"),
            "weather": _group_driver("Weather Condition"),
            "seasonality": _group_driver("Seasonality"),
            "holiday": holiday_drivers,
            "discount": discount_drivers,
            "competitor_price": _group_comp(),
        },
    }


def compute_inventory_snapshot(
    full_df: pd.DataFrame,
    filters: FilterParams,
    bundle: ForecastingBundle | None = None,
    lead_time_days: float = 3.0,
    safety_days: float = 1.5,
    target_cover_days: float = 7.0,
    low_cover_days: float = 2.0,
    excess_cover_days: float = 10.0,
) -> list[dict[str, Any]]:
    """Build per-(Store ID, Product ID) inventory health & reorder estimate table."""
    filtered = apply_filters(full_df, filters)
    if filtered.empty:
        return []

    # Use full history up to filtered date_end per (Store, Product) for stable 7d/30d velocities
    end_cutoff = pd.to_datetime(filters.date_end) if filters.date_end else full_df["Date"].max()
    hist_scope = full_df[full_df["Date"] <= end_cutoff].sort_values(["Store ID", "Product ID", "Date"])

    latest_filtered = (
        filtered.sort_values("Date")
        .groupby(["Store ID", "Product ID"], as_index=False)
        .tail(1)
        .sort_values(["Store ID", "Product ID"])
    )

    vel_stats: dict[tuple[str, str], tuple[float, float, float]] = {}
    for (sid, pid), grp in hist_scope.groupby(["Store ID", "Product ID"], sort=False):
        tail30 = grp["Units Sold"].tail(30)
        tail7 = grp["Units Sold"].tail(7)
        avg30 = float(tail30.mean()) if len(tail30) else 0.0
        avg7 = float(tail7.mean()) if len(tail7) else 0.0
        std30 = float(tail30.std(ddof=1)) if len(tail30) > 1 else 0.0
        vel_stats[(str(sid), str(pid))] = (avg7, avg30, std30)

    total_target_days = lead_time_days + safety_days + target_cover_days
    rows: list[dict[str, Any]] = []

    for _, r in latest_filtered.iterrows():
        sid = str(r["Store ID"])
        pid = str(r["Product ID"])
        avg7, avg30, std30 = vel_stats.get((sid, pid), (float(r["Units Sold"]), float(r["Units Sold"]), 0.0))

        cur_inv = float(r["Inventory Level"])
        snap_pred = (
            bundle.latest_snapshot_predictions.get((sid, pid), {})
            if bundle is not None
            else {}
        )
        next_day_forecast = float(snap_pred.get("xgb_strict_next_day", round(avg30, 2)))
        risk_prob = float(snap_pred.get("low_stock_risk_prob", 0.0))

        effective_daily_demand = max(avg30, 1.0)
        days_of_cover = cur_inv / effective_daily_demand
        demand_change_pct = ((avg7 - avg30) / max(avg30, 1.0)) * 100.0

        # Risk classification
        if days_of_cover < low_cover_days or risk_prob >= 0.60:
            risk_status = "CRITICAL_LOW_STOCK"
            reason = (
                f"Est. {days_of_cover:.1f}d cover (< {low_cover_days:.1f}d threshold); "
                f"model depletion risk {risk_prob * 100:.0f}%."
            )
        elif days_of_cover > excess_cover_days or (days_of_cover > 5.0 and demand_change_pct <= -35.0):
            risk_status = "EXCESS_SLOW_MOVING"
            reason = (
                f"Est. {days_of_cover:.1f}d cover (> {excess_cover_days:.1f}d threshold) "
                f"with 7d velocity {avg7:.1f} vs 30d {avg30:.1f} u/day."
            )
        elif days_of_cover < (low_cover_days + 1.5):
            risk_status = "WATCH"
            reason = f"Moderate buffer ({days_of_cover:.1f}d cover); approaching reorder point."
        else:
            risk_status = "HEALTHY"
            reason = f"Balanced stock ({days_of_cover:.1f}d cover) relative to 30d demand."

        target_units = max(avg30, next_day_forecast) * total_target_days
        suggested_reorder = max(0, int(round(target_units - cur_inv))) if risk_status != "EXCESS_SLOW_MOVING" else 0

        rows.append(
            {
                "store_id": sid,
                "product_id": pid,
                "snapshot_date": r["Date"].strftime("%Y-%m-%d"),
                "latest_category": str(r["Category"]),
                "latest_region": str(r["Region"]),
                "current_inventory": round(cur_inv, 0),
                "latest_units_sold": round(float(r["Units Sold"]), 0),
                "avg_7d_sold": round(avg7, 1),
                "avg_30d_sold": round(avg30, 1),
                "std_30d_sold": round(std30, 1),
                "demand_change_pct": round(demand_change_pct, 1),
                "next_day_forecast": round(next_day_forecast, 1),
                "low_stock_risk_prob": round(risk_prob, 3),
                "days_of_cover": round(days_of_cover, 2),
                "latest_price": round(float(r["Price"]), 2),
                "latest_discount": round(float(r["Discount"]), 1),
                "risk_status": risk_status,
                "suggested_reorder_qty": suggested_reorder,
                "reason": reason,
            }
        )

    return rows


def compute_recommendations(
    full_df: pd.DataFrame,
    filters: FilterParams,
    bundle: ForecastingBundle | None = None,
    lead_time_days: float = 3.0,
    safety_days: float = 1.5,
    target_cover_days: float = 7.0,
    low_cover_days: float = 2.0,
    excess_cover_days: float = 10.0,
) -> dict[str, Any]:
    """Generate conservative reorder, slow-moving, and conserved inter-store transfer recommendations."""
    snapshot = compute_inventory_snapshot(
        full_df=full_df,
        filters=filters,
        bundle=bundle,
        lead_time_days=lead_time_days,
        safety_days=safety_days,
        target_cover_days=target_cover_days,
        low_cover_days=low_cover_days,
        excess_cover_days=excess_cover_days,
    )

    # 1. Reorder suggestions
    priority_order = {"CRITICAL_LOW_STOCK": 0, "WATCH": 1, "HEALTHY": 2, "EXCESS_SLOW_MOVING": 3}
    reorders = [
        r for r in snapshot if r["suggested_reorder_qty"] > 0
    ]
    reorders.sort(key=lambda r: (priority_order.get(r["risk_status"], 9), -r["suggested_reorder_qty"]))

    # 2. Slow-moving / excess stock suggestions
    slow_moving: list[dict[str, Any]] = []
    for r in snapshot:
        if r["risk_status"] == "EXCESS_SLOW_MOVING" or (r["days_of_cover"] >= 6.0 and r["demand_change_pct"] <= -20.0):
            action = (
                "Hold new POs; evaluate temporary 10-15% discount or inter-store reallocation."
                if r["latest_discount"] < 15
                else "Hold new POs; already discounted — prioritize inter-store transfer if another store has deficit."
            )
            slow_moving.append(
                {
                    **r,
                    "suggested_action": action,
                }
            )
    slow_moving.sort(key=lambda r: -r["days_of_cover"])

    # 3. Conserved Inter-Store Stock Transfers (across all stores for matching products in filtered scope)
    # Use unfiltered store pool (with date_end cutoff) so we can suggest real transfers between stores
    all_snapshot = compute_inventory_snapshot(
        full_df=full_df,
        filters=FilterParams(date_end=filters.date_end, product_id=filters.product_id),
        bundle=bundle,
        lead_time_days=lead_time_days,
        safety_days=safety_days,
        target_cover_days=target_cover_days,
        low_cover_days=low_cover_days,
        excess_cover_days=excess_cover_days,
    )

    protected_days = lead_time_days + safety_days + 1.5
    desired_dest_days = lead_time_days + safety_days

    transfers: list[dict[str, Any]] = []
    by_product: dict[str, list[dict[str, Any]]] = {}
    for row in all_snapshot:
        by_product.setdefault(row["product_id"], []).append(row)

    for pid, items in sorted(by_product.items()):
        surpluses = []
        deficits = []
        for item in items:
            if filters.store_id and filters.store_id.upper() != "ALL":
                # Still include if filtered store is either source or destination
                pass
            avg_d = max(item["avg_30d_sold"], 1.0)
            protected_stock = avg_d * protected_days
            desired_stock = avg_d * desired_dest_days
            cur = item["current_inventory"]
            if cur > protected_stock + 15:
                surpluses.append(
                    {
                        "item": item,
                        "available": int(np.floor(cur - protected_stock)),
                    }
                )
            elif cur < desired_stock - 10:
                deficits.append(
                    {
                        "item": item,
                        "needed": int(np.ceil(desired_stock - cur)),
                    }
                )

        surpluses.sort(key=lambda x: -x["available"])
        deficits.sort(key=lambda x: -x["needed"])

        for d_entry in deficits:
            for s_entry in surpluses:
                if d_entry["needed"] <= 0:
                    break
                if s_entry["available"] <= 0:
                    continue
                qty = min(d_entry["needed"], s_entry["available"])
                if qty < 10:
                    continue
                src = s_entry["item"]
                dst = d_entry["item"]
                if filters.store_id and filters.store_id.upper() != "ALL":
                    if src["store_id"] != filters.store_id and dst["store_id"] != filters.store_id:
                        continue
                transfers.append(
                    {
                        "product_id": pid,
                        "from_store": src["store_id"],
                        "to_store": dst["store_id"],
                        "transfer_qty": int(qty),
                        "from_store_inventory": src["current_inventory"],
                        "from_store_avg_30d": src["avg_30d_sold"],
                        "from_store_cover_days": src["days_of_cover"],
                        "to_store_inventory": dst["current_inventory"],
                        "to_store_avg_30d": dst["avg_30d_sold"],
                        "to_store_cover_days": dst["days_of_cover"],
                        "rationale": (
                            f"{src['store_id']} holds {src['current_inventory']:.0f}u "
                            f"({src['days_of_cover']:.1f}d cover) vs {dst['store_id']} holding "
                            f"{dst['current_inventory']:.0f}u ({dst['days_of_cover']:.1f}d cover). "
                            f"Moving {qty}u preserves >= {protected_days:.1f}d cover at source."
                        ),
                    }
                )
                s_entry["available"] -= qty
                d_entry["needed"] -= qty

    transfers.sort(key=lambda t: -t["transfer_qty"])

    return {
        "assumptions": {
            "lead_time_days": lead_time_days,
            "safety_days": safety_days,
            "target_cover_days": target_cover_days,
            "note": (
                "Supplier lead time, MOQ, unit cost, and inter-store transport distance/cost are not in the CSV; "
                "quantities are conservative estimates using configurable day-cover defaults."
            ),
        },
        "reorders": reorders,
        "slow_moving": slow_moving,
        "transfers": transfers,
    }


def run_what_if_simulation(
    full_df: pd.DataFrame,
    store_id: str = "ALL",
    product_id: str = "ALL",
    category: str = "ALL",
    horizon_days: int = 14,
    discount_pct: float | None = None,
    demand_multiplier_pct: float = 100.0,
    price_change_pct: float = 0.0,
    reorder_allocation_units: float = 0.0,
) -> dict[str, Any]:
    """Simulate scenario impact on projected demand, ending stock, stockout shortfall, and revenue."""
    filters = FilterParams(store_id=store_id, product_id=product_id, category=category)
    scoped = apply_filters(full_df, filters)
    if scoped.empty:
        raise ValueError("No records match the selected What-If scope.")

    latest_per_pair = (
        scoped.sort_values("Date")
        .groupby(["Store ID", "Product ID"], as_index=False)
        .tail(1)
    )
    starting_inventory = float(latest_per_pair["Inventory Level"].sum())
    avg_list_price = float(latest_per_pair["Price"].mean())
    base_discount = float(latest_per_pair["Discount"].mean())

    # Trailing 30-day average daily demand across the matching pairs
    max_date = scoped["Date"].max()
    last30 = scoped[scoped["Date"] > (max_date - pd.Timedelta(days=30))]
    daily_totals = last30.groupby("Date")["Units Sold"].sum()
    base_daily_demand = float(daily_totals.mean()) if len(daily_totals) else float(scoped["Units Sold"].mean())

    baseline_projected_demand = base_daily_demand * horizon_days
    baseline_effective_price = avg_list_price * (1.0 - base_discount / 100.0)
    baseline_fulfillable = min(starting_inventory, baseline_projected_demand)
    baseline_shortfall = max(0.0, baseline_projected_demand - starting_inventory)
    baseline_ending_inv = max(0.0, starting_inventory - baseline_projected_demand)
    baseline_revenue = baseline_fulfillable * baseline_effective_price

    # Simulated assumptions (explicit conservative elasticity: +0.4% demand per 1% net price reduction)
    sim_discount = base_discount if discount_pct is None else float(discount_pct)
    sim_list_price = avg_list_price * (1.0 + price_change_pct / 100.0)
    sim_effective_price = max(0.01, sim_list_price * (1.0 - sim_discount / 100.0))

    price_rel_change = (sim_effective_price - baseline_effective_price) / max(baseline_effective_price, 0.01)
    price_elasticity_factor = max(0.5, min(1.5, 1.0 - 0.4 * price_rel_change))
    demand_factor = (demand_multiplier_pct / 100.0) * price_elasticity_factor

    sim_projected_demand = baseline_projected_demand * demand_factor
    sim_available_stock = starting_inventory + max(0.0, reorder_allocation_units)
    sim_fulfillable = min(sim_available_stock, sim_projected_demand)
    sim_shortfall = max(0.0, sim_projected_demand - sim_available_stock)
    sim_ending_inv = max(0.0, sim_available_stock - sim_projected_demand)
    sim_revenue = sim_fulfillable * sim_effective_price

    return {
        "simulation_disclaimer": (
            "Simulation Estimate Only (Not a Guarantee): Uses trailing 30-day demand baseline, "
            "a conservative -0.4 price-elasticity assumption, and user-selected overrides. "
            "Unit costs and supplier lead times are not provided in the dataset."
        ),
        "scope": {
            "store_id": store_id,
            "product_id": product_id,
            "category": category,
            "matched_pairs": int(len(latest_per_pair)),
            "horizon_days": horizon_days,
        },
        "baseline": {
            "starting_inventory": round(starting_inventory, 0),
            "avg_list_price": round(avg_list_price, 2),
            "discount_pct": round(base_discount, 1),
            "effective_price": round(baseline_effective_price, 2),
            "projected_demand": round(baseline_projected_demand, 0),
            "fulfillable_sales": round(baseline_fulfillable, 0),
            "estimated_shortfall": round(baseline_shortfall, 0),
            "projected_ending_inventory": round(baseline_ending_inv, 0),
            "estimated_gross_revenue": round(baseline_revenue, 2),
        },
        "simulated": {
            "starting_inventory_with_allocation": round(sim_available_stock, 0),
            "reorder_allocation_units": round(reorder_allocation_units, 0),
            "list_price": round(sim_list_price, 2),
            "discount_pct": round(sim_discount, 1),
            "effective_price": round(sim_effective_price, 2),
            "demand_multiplier_pct": round(demand_multiplier_pct, 1),
            "elasticity_factor": round(price_elasticity_factor, 3),
            "projected_demand": round(sim_projected_demand, 0),
            "fulfillable_sales": round(sim_fulfillable, 0),
            "estimated_shortfall": round(sim_shortfall, 0),
            "projected_ending_inventory": round(sim_ending_inv, 0),
            "estimated_gross_revenue": round(sim_revenue, 2),
        },
        "delta": {
            "projected_demand_diff": round(sim_projected_demand - baseline_projected_demand, 0),
            "shortfall_diff": round(sim_shortfall - baseline_shortfall, 0),
            "ending_inventory_diff": round(sim_ending_inv - baseline_ending_inv, 0),
            "estimated_revenue_diff": round(sim_revenue - baseline_revenue, 2),
        },
    }


def compute_alerts(
    full_df: pd.DataFrame,
    filters: FilterParams,
    bundle: ForecastingBundle | None,
    settings_dict: dict[str, Any],
    alert_states: dict[str, str],
) -> list[dict[str, Any]]:
    """Evaluate threshold-based low-stock, excess-inventory, and demand-change alerts."""
    low_cover = float(settings_dict.get("low_cover_days", 2.0))
    excess_cover = float(settings_dict.get("excess_cover_days", 10.0))
    demand_pct = float(settings_dict.get("demand_change_pct", 35.0))

    snapshot = compute_inventory_snapshot(
        full_df=full_df,
        filters=filters,
        bundle=bundle,
        low_cover_days=low_cover,
        excess_cover_days=excess_cover,
    )

    alerts: list[dict[str, Any]] = []
    for row in snapshot:
        sid = row["store_id"]
        pid = row["product_id"]

        if row["days_of_cover"] < low_cover or row["low_stock_risk_prob"] >= 0.65:
            key = f"LOW_STOCK:{sid}:{pid}"
            alerts.append(
                {
                    "alert_key": key,
                    "alert_type": "LOW_STOCK",
                    "severity": "high",
                    "store_id": sid,
                    "product_id": pid,
                    "snapshot_date": row["snapshot_date"],
                    "current_inventory": row["current_inventory"],
                    "days_of_cover": row["days_of_cover"],
                    "reason": (
                        f"Inventory {row['current_inventory']:.0f}u covers ~{row['days_of_cover']:.1f}d "
                        f"(below {low_cover:.1f}d threshold; depletion risk {row['low_stock_risk_prob']*100:.0f}%)."
                    ),
                    "status": alert_states.get(key, "active"),
                }
            )

        if row["days_of_cover"] > excess_cover:
            key = f"EXCESS_INVENTORY:{sid}:{pid}"
            alerts.append(
                {
                    "alert_key": key,
                    "alert_type": "EXCESS_INVENTORY",
                    "severity": "medium",
                    "store_id": sid,
                    "product_id": pid,
                    "snapshot_date": row["snapshot_date"],
                    "current_inventory": row["current_inventory"],
                    "days_of_cover": row["days_of_cover"],
                    "reason": (
                        f"Inventory {row['current_inventory']:.0f}u covers ~{row['days_of_cover']:.1f}d "
                        f"(above {excess_cover:.1f}d excess threshold)."
                    ),
                    "status": alert_states.get(key, "active"),
                }
            )

        if abs(row["demand_change_pct"]) >= demand_pct:
            key = f"DEMAND_CHANGE:{sid}:{pid}"
            direction = "surge" if row["demand_change_pct"] > 0 else "drop"
            alerts.append(
                {
                    "alert_key": key,
                    "alert_type": "DEMAND_CHANGE",
                    "severity": "medium" if direction == "surge" else "low",
                    "store_id": sid,
                    "product_id": pid,
                    "snapshot_date": row["snapshot_date"],
                    "current_inventory": row["current_inventory"],
                    "days_of_cover": row["days_of_cover"],
                    "reason": (
                        f"7-day avg demand ({row['avg_7d_sold']:.1f} u/d) shows a {row['demand_change_pct']:+.1f}% "
                        f"{direction} vs 30-day avg ({row['avg_30d_sold']:.1f} u/d)."
                    ),
                    "status": alert_states.get(key, "active"),
                }
            )

    sev_rank = {"high": 0, "medium": 1, "low": 2}
    alerts.sort(key=lambda a: (0 if a["status"] == "active" else 1, sev_rank.get(a["severity"], 9), a["store_id"], a["product_id"]))
    return alerts
