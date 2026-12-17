"""Tests for CSV schema validation, audit metrics, and filter slicing."""

from pathlib import Path
import pytest

from app.config import resolve_csv_path
from app.data_loader import DatasetValidationError, FilterParams, apply_filters, load_and_validate_csv


def test_load_supplied_csv():
    csv_path = resolve_csv_path()
    bundle = load_and_validate_csv(csv_path)
    assert bundle.audit["row_count"] == 73100
    assert bundle.audit["column_count"] == 15
    assert bundle.audit["date_min"] == "2022-01-01"
    assert bundle.audit["date_max"] == "2024-01-01"
    assert bundle.audit["store_count"] == 5
    assert bundle.audit["product_count"] == 20
    assert bundle.audit["total_missing_cells"] == 0


def test_missing_columns_rejected(tmp_path: Path):
    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("Date,Store ID,Units Sold\n2023-01-01,S001,10\n", encoding="utf-8")
    with pytest.raises(DatasetValidationError, match="Missing required column"):
        load_and_validate_csv(bad_csv)


def test_invalid_date_rejected(tmp_path: Path):
    bad_csv = tmp_path / "bad_date.csv"
    header = "Date,Store ID,Product ID,Category,Region,Inventory Level,Units Sold,Units Ordered,Demand Forecast,Price,Discount,Weather Condition,Holiday/Promotion,Competitor Pricing,Seasonality\n"
    row = "not-a-date,S001,P0001,Groceries,North,100,10,5,11,20,0,Sunny,0,19,Winter\n"
    bad_csv.write_text(header + row, encoding="utf-8")
    with pytest.raises(DatasetValidationError, match="invalid or unparseable Date"):
        load_and_validate_csv(bad_csv)


def test_non_numeric_measure_rejected(tmp_path: Path):
    bad_csv = tmp_path / "bad_num.csv"
    header = "Date,Store ID,Product ID,Category,Region,Inventory Level,Units Sold,Units Ordered,Demand Forecast,Price,Discount,Weather Condition,Holiday/Promotion,Competitor Pricing,Seasonality\n"
    row = "2023-01-01,S001,P0001,Groceries,North,100,ABC,5,11,20,0,Sunny,0,19,Winter\n"
    bad_csv.write_text(header + row, encoding="utf-8")
    with pytest.raises(DatasetValidationError, match="non-numeric"):
        load_and_validate_csv(bad_csv)


def test_apply_filters():
    bundle = load_and_validate_csv(resolve_csv_path())
    sliced = apply_filters(
        bundle.df,
        FilterParams(date_start="2023-12-01", date_end="2023-12-31", store_id="S001", product_id="P0001"),
    )
    assert len(sliced) == 31
    assert set(sliced["Store ID"].unique()) == {"S001"}
    assert set(sliced["Product ID"].unique()) == {"P0001"}
