"""User-supplied secondary supplier catalog validation and comparison scoring.

Note: The primary CSV does NOT include supplier names, unit costs, lead times, or MOQs.
This module strictly processes user-entered quotes or user-uploaded secondary CSVs and
never generates or seeds fabricated vendor data.
"""

from __future__ import annotations

import csv
import io
from typing import Any

import pandas as pd

REQUIRED_SUPPLIER_COLUMNS: tuple[str, ...] = (
    "Product ID",
    "Supplier Name",
    "Unit Cost",
    "Lead Time Days",
    "MOQ",
    "On-Time Rate (%)",
)


class SupplierValidationError(ValueError):
    """Raised when an uploaded secondary supplier CSV fails schema or numeric checks."""


def supplier_template_csv() -> str:
    """Return a headers-only CSV template (zero fabricated rows)."""
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(list(REQUIRED_SUPPLIER_COLUMNS) + ["Notes"])
    return output.getvalue()


def parse_supplier_csv(raw_bytes: bytes, valid_product_ids: set[str] | None = None) -> list[dict[str, Any]]:
    """Validate and parse a user-uploaded secondary supplier CSV."""
    try:
        df = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise SupplierValidationError(f"Could not read supplier CSV: {exc}") from exc

    if df.empty:
        raise SupplierValidationError("Uploaded supplier CSV has 0 rows.")

    df.columns = [str(c).strip() for c in df.columns]
    missing = [c for c in REQUIRED_SUPPLIER_COLUMNS if c not in df.columns]
    if missing:
        raise SupplierValidationError("Missing required supplier column(s): " + ", ".join(missing))

    records: list[dict[str, Any]] = []
    for idx, row in df.iterrows():
        line_no = int(idx) + 2
        pid = str(row["Product ID"]).strip().upper()
        sname = str(row["Supplier Name"]).strip()
        if not pid or pid == "NAN":
            raise SupplierValidationError(f"Row {line_no}: Product ID is blank.")
        if valid_product_ids and pid not in valid_product_ids:
            raise SupplierValidationError(
                f"Row {line_no}: Product ID '{pid}' does not exist in the loaded primary dataset."
            )
        if not sname or sname.lower() == "nan":
            raise SupplierValidationError(f"Row {line_no}: Supplier Name is blank.")

        try:
            unit_cost = float(row["Unit Cost"])
            lead_time = float(row["Lead Time Days"])
            moq = int(float(row["MOQ"]))
            on_time = float(row["On-Time Rate (%)"])
        except Exception as exc:
            raise SupplierValidationError(f"Row {line_no}: Invalid numeric value ({exc}).") from exc

        if unit_cost <= 0 or lead_time < 0 or moq < 1 or not (0 <= on_time <= 100):
            raise SupplierValidationError(
                f"Row {line_no}: Values must satisfy Unit Cost > 0, Lead Time >= 0, MOQ >= 1, On-Time Rate in [0, 100]."
            )

        notes = ""
        if "Notes" in df.columns and pd.notna(row["Notes"]):
            notes = str(row["Notes"]).strip()

        records.append(
            {
                "product_id": pid,
                "supplier_name": sname,
                "unit_cost": round(unit_cost, 2),
                "lead_time_days": round(lead_time, 1),
                "moq": moq,
                "on_time_rate_pct": round(on_time, 1),
                "notes": notes,
            }
        )
    return records


def compare_supplier_quotes(
    quotes: list[dict[str, Any]],
    primary_df: pd.DataFrame,
    product_id: str | None = None,
    order_qty: int = 150,
    cost_weight: float = 0.50,
    lead_weight: float = 0.25,
    reliability_weight: float = 0.25,
) -> dict[str, Any]:
    """Score user-provided supplier quotes against primary dataset pricing & demand."""
    scoped = quotes
    if product_id and product_id.upper() != "ALL":
        scoped = [q for q in quotes if q["product_id"] == product_id.upper()]

    if not scoped:
        return {
            "empty": True,
            "items": [],
            "note": (
                "No user-provided supplier quotes exist yet. The primary CSV does not contain supplier "
                "or unit-cost data; add quotes manually or upload a secondary Supplier CSV to compare vendors."
            ),
        }

    # Latest observed average effective selling price & 30d demand per Product ID
    latest_prices: dict[str, float] = {}
    avg_daily_demand: dict[str, float] = {}
    max_date = primary_df["Date"].max()
    recent = primary_df[primary_df["Date"] > (max_date - pd.Timedelta(days=30))]
    for pid, grp in primary_df.groupby("Product ID"):
        latest_date = grp["Date"].max()
        latest_prices[str(pid)] = float(grp.loc[grp["Date"] == latest_date, "Effective Price"].mean())
    for pid, grp in recent.groupby("Product ID"):
        avg_daily_demand[str(pid)] = float(grp["Units Sold"].mean())

    # Normalize weights cleanly
    total_w = max(cost_weight + lead_weight + reliability_weight, 1e-6)
    cw, lw, rw = cost_weight / total_w, lead_weight / total_w, reliability_weight / total_w

    # Group by product_id to compute relative scores per product
    by_pid: dict[str, list[dict[str, Any]]] = {}
    for q in scoped:
        by_pid.setdefault(q["product_id"], []).append(q)

    scored_rows: list[dict[str, Any]] = []
    for pid, grp_quotes in sorted(by_pid.items()):
        costs = [q["unit_cost"] for q in grp_quotes]
        leads = [q["lead_time_days"] for q in grp_quotes]
        min_cost, max_cost = min(costs), max(costs)
        min_lead, max_lead = min(leads), max(leads)

        ref_sell_price = latest_prices.get(pid, 0.0)
        est_daily = avg_daily_demand.get(pid, 0.0)

        for q in grp_quotes:
            cost_score = (
                1.0 if max_cost == min_cost else (max_cost - q["unit_cost"]) / (max_cost - min_cost)
            )
            lead_score = (
                1.0 if max_lead == min_lead else (max_lead - q["lead_time_days"]) / (max_lead - min_lead)
            )
            rel_score = q["on_time_rate_pct"] / 100.0
            moq_penalty = 0.0 if order_qty >= q["moq"] else 0.15

            composite = max(0.0, (cw * cost_score + lw * lead_score + rw * rel_score - moq_penalty)) * 100.0
            effective_qty = max(order_qty, q["moq"])
            est_po_cost = round(effective_qty * q["unit_cost"], 2)
            est_margin_pct = (
                round(((ref_sell_price - q["unit_cost"]) / ref_sell_price) * 100.0, 1)
                if ref_sell_price > 0
                else None
            )

            scored_rows.append(
                {
                    **q,
                    "ref_avg_effective_price": round(ref_sell_price, 2),
                    "est_store_avg_daily_demand": round(est_daily, 1),
                    "est_margin_pct": est_margin_pct,
                    "moq_met": order_qty >= q["moq"],
                    "effective_order_qty": effective_qty,
                    "est_total_po_cost": est_po_cost,
                    "score": round(composite, 1),
                }
            )

    scored_rows.sort(key=lambda r: (r["product_id"], -r["score"], r["unit_cost"]))
    return {
        "empty": False,
        "order_qty_evaluated": order_qty,
        "weights": {"cost": round(cw, 2), "lead_time": round(lw, 2), "reliability": round(rw, 2)},
        "items": scored_rows,
        "note": (
            "Scores combine user-supplied unit cost, lead time, MOQ fit, and on-time delivery rate "
            "with observed Product ID selling price from the primary CSV."
        ),
    }
