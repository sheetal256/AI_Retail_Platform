"""Daily/weekly/monthly business report generation and Purchase Order draft exports."""

from __future__ import annotations

import csv
import html
import io
from typing import Any

import pandas as pd

from app.analytics import compute_inventory_snapshot
from app.data_loader import FilterParams, apply_filters
from app.forecasting import ForecastingBundle


def generate_business_report(
    full_df: pd.DataFrame,
    filters: FilterParams,
    period: str = "weekly",
    bundle: ForecastingBundle | None = None,
) -> dict[str, Any]:
    """Aggregate filtered data into daily, weekly, or monthly summary periods."""
    period_norm = period.lower().strip()
    if period_norm not in {"daily", "weekly", "monthly"}:
        raise ValueError("Report period must be 'daily', 'weekly', or 'monthly'.")

    filtered = apply_filters(full_df, filters)
    if filtered.empty:
        return {
            "period": period_norm,
            "empty": True,
            "summary": {},
            "rows": [],
            "note": "No rows matched the current filters.",
        }

    work = filtered.copy()
    if period_norm == "daily":
        work["Period"] = work["Date"].dt.strftime("%Y-%m-%d")
    elif period_norm == "weekly":
        iso = work["Date"].dt.isocalendar()
        work["Period"] = iso["year"].astype(str) + "-W" + iso["week"].astype(str).str.zfill(2)
    else:
        work["Period"] = work["Date"].dt.strftime("%Y-%m")

    grouped = (
        work.groupby("Period", as_index=False)
        .agg(
            records=("Units Sold", "count"),
            units_sold=("Units Sold", "sum"),
            units_ordered=("Units Ordered", "sum"),
            avg_inventory=("Inventory Level", "mean"),
            avg_price=("Price", "mean"),
            avg_discount_pct=("Discount", "mean"),
            est_gross_revenue=("Estimated Revenue", "sum"),
            stock_capped_events=("Units Sold", lambda s: int((s >= work.loc[s.index, "Inventory Level"]).sum())),
        )
        .sort_values("Period")
    )

    rows = [
        {
            "period": str(r["Period"]),
            "records": int(r["records"]),
            "units_sold": round(float(r["units_sold"]), 0),
            "units_ordered": round(float(r["units_ordered"]), 0),
            "avg_inventory": round(float(r["avg_inventory"]), 1),
            "avg_price": round(float(r["avg_price"]), 2),
            "avg_discount_pct": round(float(r["avg_discount_pct"]), 1),
            "est_gross_revenue": round(float(r["est_gross_revenue"]), 2),
            "stock_capped_events": int(r["stock_capped_events"]),
        }
        for _, r in grouped.iterrows()
    ]

    snapshot = compute_inventory_snapshot(full_df, filters, bundle=bundle)
    summary = {
        "period_granularity": period_norm,
        "date_start": filtered["Date"].min().strftime("%Y-%m-%d"),
        "date_end": filtered["Date"].max().strftime("%Y-%m-%d"),
        "total_units_sold": round(float(filtered["Units Sold"].sum()), 0),
        "total_units_ordered": round(float(filtered["Units Ordered"].sum()), 0),
        "est_gross_revenue": round(float(filtered["Estimated Revenue"].sum()), 2),
        "critical_low_stock_items": sum(1 for s in snapshot if s["risk_status"] == "CRITICAL_LOW_STOCK"),
        "excess_items": sum(1 for s in snapshot if s["risk_status"] == "EXCESS_SLOW_MOVING"),
        "limitation_note": (
            "Revenue is an estimate from listed Price * (1 - Discount/100) * Units Sold. "
            "Unit cost, gross margin, and supplier data are not provided in the CSV."
        ),
    }

    best_period = max(rows, key=lambda r: r["units_sold"])
    low_period = min(rows, key=lambda r: r["units_sold"])
    top_cat = filtered.groupby("Category")["Units Sold"].sum().idxmax()
    top_cat_units = float(filtered.groupby("Category")["Units Sold"].sum().max())
    total_stock_capped = sum(r["stock_capped_events"] for r in rows)

    narrative = [
        (
            f"Observed Sales Performance: Across {summary['date_start']} to {summary['date_end']}, "
            f"total observed sales reached {summary['total_units_sold']:,.0f} units "
            f"(estimated gross revenue ${summary['est_gross_revenue']:,.2f} from listed price & discount)."
        ),
        (
            f"Peak & Softest {period_norm.title()} Periods: Highest volume occurred in {best_period['period']} "
            f"({best_period['units_sold']:,.0f} units sold), while lowest volume occurred in {low_period['period']} "
            f"({low_period['units_sold']:,.0f} units sold)."
        ),
        (
            f"Category Leader & Demand Constraints: '{top_cat}' led category volume with {top_cat_units:,.0f} units sold. "
            f"{total_stock_capped} store-product observations hit 100% sell-through (Units Sold = Inventory Level), "
            "where true demand may have exceeded available shelf stock."
        ),
        (
            f"Operational Risk Snapshot: {summary['critical_low_stock_items']} store-product pair(s) are currently "
            f"flagged as Critical Low Stock and {summary['excess_items']} as Excess / Slow-Moving. "
            "Review suggested draft reorder quantities in Recommendations before saving a Purchase Order draft."
        ),
    ]

    return {
        "period": period_norm,
        "empty": False,
        "summary": summary,
        "narrative": narrative,
        "rows": rows,
    }


def report_to_csv(report: dict[str, Any]) -> str:
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["Period", "Records", "Units Sold", "Units Ordered", "Avg Inventory", "Avg Price", "Avg Discount (%)", "Est Gross Revenue", "Stock-Capped Events"])
    for r in report.get("rows", []):
        writer.writerow([
            r["period"],
            r["records"],
            r["units_sold"],
            r["units_ordered"],
            r["avg_inventory"],
            r["avg_price"],
            r["avg_discount_pct"],
            r["est_gross_revenue"],
            r["stock_capped_events"],
        ])
    return output.getvalue()


def report_to_html(report: dict[str, Any]) -> str:
    s = report.get("summary", {})
    narrative_html = "".join(
        f"<li>{html.escape(str(line))}</li>" for line in report.get("narrative", [])
    )
    rows_html = "".join(
        f"<tr><td>{html.escape(str(r['period']))}</td>"
        f"<td>{r['records']}</td>"
        f"<td>{r['units_sold']:,.0f}</td>"
        f"<td>{r['units_ordered']:,.0f}</td>"
        f"<td>{r['avg_inventory']:,.1f}</td>"
        f"<td>${r['avg_price']:,.2f}</td>"
        f"<td>{r['avg_discount_pct']:.1f}%</td>"
        f"<td>${r['est_gross_revenue']:,.2f}</td>"
        f"<td>{r['stock_capped_events']}</td></tr>"
        for r in report.get("rows", [])
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Retail Intelligence {html.escape(report['period'].title())} Report</title>
<style>
body {{ font-family: system-ui, -apple-system, sans-serif; margin: 2rem; color: #1e293b; }}
h1 {{ margin-bottom: 0.25rem; }}
.meta {{ color: #475569; margin-bottom: 1.5rem; }}
.cards {{ display: flex; gap: 1rem; flex-wrap: wrap; margin-bottom: 1.5rem; }}
.card {{ border: 1px solid #cbd5e1; border-radius: 8px; padding: 0.75rem 1rem; min-width: 170px; }}
.card small {{ color: #64748b; display: block; }}
.card strong {{ font-size: 1.2rem; }}
table {{ border-collapse: collapse; width: 100%; font-size: 0.92rem; }}
th, td {{ border: 1px solid #cbd5e1; padding: 0.5rem 0.65rem; text-align: right; }}
th:first-child, td:first-child {{ text-align: left; }}
th {{ background: #f1f5f9; }}
.note {{ margin-top: 1rem; padding: 0.75rem; background: #fffbeb; border: 1px solid #fde68a; border-radius: 6px; font-size: 0.9rem; }}
</style>
</head>
<body>
<h1>AI-Powered Retail Store Intelligence — {html.escape(report['period'].title())} Business Report</h1>
<div class="meta">Date Range: {html.escape(str(s.get('date_start', '-')))} to {html.escape(str(s.get('date_end', '-')))}</div>
<div class="cards">
  <div class="card"><small>Total Units Sold</small><strong>{s.get('total_units_sold', 0):,.0f}</strong></div>
  <div class="card"><small>Total Units Ordered</small><strong>{s.get('total_units_ordered', 0):,.0f}</strong></div>
  <div class="card"><small>Est. Gross Revenue*</small><strong>${s.get('est_gross_revenue', 0):,.2f}</strong></div>
  <div class="card"><small>Critical Low-Stock Items</small><strong>{s.get('critical_low_stock_items', 0)}</strong></div>
  <div class="card"><small>Excess / Slow-Moving</small><strong>{s.get('excess_items', 0)}</strong></div>
</div>
<div class="note" style="background:#f8fafc;border-color:#cbd5e1;margin-bottom:1.25rem;">
  <strong>Natural-Language Executive Briefing:</strong>
  <ul style="margin:0.4rem 0 0 1.2rem;padding:0;">{narrative_html}</ul>
</div>
<table>
  <thead>
    <tr><th>Period</th><th>Records</th><th>Units Sold</th><th>Units Ordered</th><th>Avg Inventory</th><th>Avg List Price</th><th>Avg Discount</th><th>Est. Gross Revenue*</th><th>Stock-Capped Days</th></tr>
  </thead>
  <tbody>{rows_html}</tbody>
</table>
<div class="note"><strong>Methodology Note:</strong> {html.escape(str(s.get('limitation_note', '')))}</div>
</body>
</html>"""


def po_draft_to_csv(po: dict[str, Any]) -> str:
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["PO Number", po["po_number"]])
    writer.writerow(["Status", po["status"]])
    writer.writerow(["Created At (UTC)", po["created_at"]])
    writer.writerow(["Supplier", "[Not provided in dataset]"])
    writer.writerow(["Unit Cost", "[Not provided in dataset]"])
    writer.writerow(["Lead Time Assumption (days)", po["lead_time_days"]])
    writer.writerow(["Safety Stock Assumption (days)", po["safety_days"]])
    writer.writerow(["Target Cover Assumption (days)", po["target_cover_days"]])
    writer.writerow(["Manager Notes", po.get("manager_notes", "")])
    writer.writerow([])
    writer.writerow([
        "Store ID", "Product ID", "Latest Category", "Latest Region",
        "Current Inventory", "30d Avg Daily Sales", "Draft Order Qty",
        "Listed Price (Ref Only)", "Supplier", "Unit Cost", "Rationale"
    ])
    for item in po.get("items", []):
        writer.writerow([
            item.get("store_id", ""),
            item.get("product_id", ""),
            item.get("latest_category", ""),
            item.get("latest_region", ""),
            item.get("current_inventory", ""),
            item.get("avg_30d_sold", ""),
            item.get("order_qty", 0),
            item.get("latest_price", ""),
            "Not provided in dataset",
            "Not provided in dataset",
            item.get("reason", ""),
        ])
    return output.getvalue()


def po_draft_to_html(po: dict[str, Any]) -> str:
    rows_html = "".join(
        f"<tr>"
        f"<td>{html.escape(str(it.get('store_id', '')))}</td>"
        f"<td>{html.escape(str(it.get('product_id', '')))}</td>"
        f"<td>{html.escape(str(it.get('latest_category', '')))}</td>"
        f"<td>{it.get('current_inventory', 0)}</td>"
        f"<td>{it.get('avg_30d_sold', 0)}</td>"
        f"<td><strong>{it.get('order_qty', 0)}</strong></td>"
        f"<td>${float(it.get('latest_price', 0)):.2f}</td>"
        f"<td><em>Not provided in dataset</em></td>"
        f"<td><em>Not provided in dataset</em></td>"
        f"<td>{html.escape(str(it.get('reason', '')))}</td>"
        f"</tr>"
        for it in po.get("items", [])
    )
    total_units = sum(int(it.get("order_qty", 0)) for it in po.get("items", []))
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{html.escape(po['po_number'])}</title>
<style>
body {{ font-family: system-ui, -apple-system, sans-serif; margin: 2rem; color: #1e293b; }}
.banner {{ padding: 0.75rem 1rem; background: #fef3c7; border: 1px solid #f59e0b; border-radius: 6px; margin-bottom: 1rem; }}
table {{ border-collapse: collapse; width: 100%; font-size: 0.9rem; margin-top: 1rem; }}
th, td {{ border: 1px solid #cbd5e1; padding: 0.5rem; text-align: left; }}
th {{ background: #f1f5f9; }}
</style>
</head>
<body>
<h1>Purchase Order Draft — {html.escape(po['po_number'])}</h1>
<div class="banner">
  <strong>Status:</strong> {html.escape(po['status'])} — Requires human manager review and approval. Never auto-submitted to external suppliers.
</div>
<p>
  <strong>Created (UTC):</strong> {html.escape(po['created_at'])}<br>
  <strong>Supplier:</strong> <em>Not provided in dataset</em> &nbsp;|&nbsp;
  <strong>Unit Cost / PO Total Cost:</strong> <em>Not provided in dataset</em><br>
  <strong>Assumptions:</strong> Lead time = {po['lead_time_days']}d, Safety = {po['safety_days']}d, Target cover = {po['target_cover_days']}d<br>
  <strong>Total Draft Units:</strong> {total_units:,}<br>
  <strong>Manager Notes:</strong> {html.escape(po.get('manager_notes') or 'None')}
</p>
<table>
  <thead>
    <tr><th>Store</th><th>Product</th><th>Category</th><th>On Hand</th><th>30d Avg/Day</th><th>Draft Order Qty</th><th>Listed Price (Ref)</th><th>Supplier</th><th>Unit Cost</th><th>Rationale</th></tr>
  </thead>
  <tbody>{rows_html}</tbody>
</table>
</body>
</html>"""
