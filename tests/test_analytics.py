"""Tests for analytics, conserved transfers, what-if simulator, and reports."""

import collections

from app.analytics import (
    compute_overview,
    compute_recommendations,
    run_what_if_simulation,
)
from app.config import resolve_csv_path
from app.data_loader import FilterParams, load_and_validate_csv
from app.reports import generate_business_report, report_to_csv


def test_overview_and_recommendations():
    bundle = load_and_validate_csv(resolve_csv_path())
    ov = compute_overview(bundle.df, FilterParams())
    assert ov["empty"] is False
    assert ov["kpis"]["filtered_rows"] == 73100
    assert ov["kpis"]["snapshot_pairs"] == 100

    recs = compute_recommendations(bundle.df, FilterParams())
    # Verify inter-store transfers never exceed source store's current inventory
    outgoing_by_pair = collections.defaultdict(int)
    inv_map = {}
    for item in recs["reorders"]:
        inv_map[(item["store_id"], item["product_id"])] = item["current_inventory"]
    for t in recs["transfers"]:
        assert t["transfer_qty"] > 0
        assert t["from_store"] != t["to_store"]
        outgoing_by_pair[(t["from_store"], t["product_id"])] += t["transfer_qty"]
        assert outgoing_by_pair[(t["from_store"], t["product_id"])] <= t["from_store_inventory"]


def test_what_if_and_reports():
    bundle = load_and_validate_csv(resolve_csv_path())
    wi = run_what_if_simulation(
        bundle.df, store_id="S001", product_id="P0001", horizon_days=14, discount_pct=15, reorder_allocation_units=500
    )
    assert "Not a Guarantee" in wi["simulation_disclaimer"]
    assert wi["simulated"]["reorder_allocation_units"] == 500

    rep = generate_business_report(bundle.df, FilterParams(store_id="S001"), period="monthly")
    assert rep["empty"] is False
    assert len(rep["rows"]) >= 24
    csv_out = report_to_csv(rep)
    assert "Period,Records,Units Sold" in csv_out
