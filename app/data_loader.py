"""CSV schema validation, runtime auditing, and filtered dataset slicing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REQUIRED_COLUMNS: tuple[str, ...] = (
    "Date",
    "Store ID",
    "Product ID",
    "Category",
    "Region",
    "Inventory Level",
    "Units Sold",
    "Units Ordered",
    "Demand Forecast",
    "Price",
    "Discount",
    "Weather Condition",
    "Holiday/Promotion",
    "Competitor Pricing",
    "Seasonality",
)

NUMERIC_COLUMNS: tuple[str, ...] = (
    "Inventory Level",
    "Units Sold",
    "Units Ordered",
    "Demand Forecast",
    "Price",
    "Discount",
    "Holiday/Promotion",
    "Competitor Pricing",
)

NON_NEGATIVE_COLUMNS: tuple[str, ...] = (
    "Inventory Level",
    "Units Sold",
    "Units Ordered",
    "Price",
    "Discount",
    "Competitor Pricing",
)

CATEGORICAL_COLUMNS: tuple[str, ...] = (
    "Store ID",
    "Product ID",
    "Category",
    "Region",
    "Weather Condition",
    "Seasonality",
)


class DatasetValidationError(ValueError):
    """Raised when an input CSV violates the required schema or data integrity checks."""


@dataclass
class FilterParams:
    date_start: str | None = None
    date_end: str | None = None
    store_id: str | None = None
    product_id: str | None = None
    category: str | None = None
    region: str | None = None


@dataclass
class DatasetBundle:
    df: pd.DataFrame
    source_path: Path
    audit: dict[str, Any]
    filter_options: dict[str, Any]


def load_and_validate_csv(csv_path: str | Path) -> DatasetBundle:
    """Load and rigorously validate the retail inventory CSV file."""
    path = Path(csv_path)
    if not path.exists():
        raise DatasetValidationError(f"CSV file does not exist: {path}")
    if not path.is_file():
        raise DatasetValidationError(f"Path is not a file: {path}")

    try:
        df = pd.read_csv(path)
    except Exception as exc:
        raise DatasetValidationError(f"Unable to read CSV file '{path.name}': {exc}") from exc

    if df.empty:
        raise DatasetValidationError("The supplied CSV file contains 0 rows.")

    # Strip incidental whitespace around column names only if exact name isn't matched
    df.columns = [str(c).strip() for c in df.columns]
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise DatasetValidationError(
            "Missing required column(s): " + ", ".join(missing_cols)
        )

    # Validate Date parsing
    parsed_dates = pd.to_datetime(df["Date"], errors="coerce", format="mixed")
    invalid_date_count = int(parsed_dates.isna().sum())
    if invalid_date_count > 0:
        raise DatasetValidationError(
            f"Found {invalid_date_count} row(s) with invalid or unparseable Date values."
        )
    df["Date"] = parsed_dates

    # Validate string identifiers
    for col in CATEGORICAL_COLUMNS:
        if df[col].isna().any() or (df[col].astype(str).str.strip() == "").any():
            missing_n = int(df[col].isna().sum())
            raise DatasetValidationError(
                f"Column '{col}' contains missing or blank values ({missing_n} NaN rows)."
            )
        df[col] = df[col].astype(str).str.strip()

    # Validate numeric columns
    for col in NUMERIC_COLUMNS:
        coerced = pd.to_numeric(df[col], errors="coerce")
        bad_count = int(coerced.isna().sum())
        if bad_count > 0:
            raise DatasetValidationError(
                f"Column '{col}' has {bad_count} non-numeric or missing value(s)."
            )
        df[col] = coerced.astype(float)

    for col in NON_NEGATIVE_COLUMNS:
        neg_count = int((df[col] < 0).sum())
        if neg_count > 0:
            raise DatasetValidationError(
                f"Column '{col}' contains {neg_count} negative value(s), which is invalid."
            )

    # Sort deterministically for chronological operations
    df = df.sort_values(["Date", "Store ID", "Product ID"]).reset_index(drop=True)

    # Derived operational columns (explicitly computed, never mutating source truths)
    df["Effective Price"] = df["Price"] * (1.0 - df["Discount"] / 100.0)
    df["Estimated Revenue"] = df["Units Sold"] * df["Effective Price"]
    df["Sell Through Rate"] = df["Units Sold"] / df["Inventory Level"].clip(lower=1.0)
    df["Ending Inventory"] = (df["Inventory Level"] - df["Units Sold"]).clip(lower=0.0)
    df["Price Gap vs Competitor"] = df["Price"] - df["Competitor Pricing"]

    audit = build_data_audit(df, path)
    filter_options = extract_filter_options(df)

    return DatasetBundle(df=df, source_path=path, audit=audit, filter_options=filter_options)


def build_data_audit(df: pd.DataFrame, path: Path) -> dict[str, Any]:
    """Compute runtime data-quality and structural facts directly from the loaded CSV."""
    exact_duplicates = int(df[list(REQUIRED_COLUMNS)].duplicated().sum())
    key_duplicates = int(df.duplicated(["Date", "Store ID", "Product ID"]).sum())
    null_counts = {col: int(df[col].isna().sum()) for col in REQUIRED_COLUMNS}
    stock_capped_rows = int((df["Units Sold"] >= df["Inventory Level"]).sum())
    low_ending_rows = int((df["Ending Inventory"] < 30).sum())

    # Check if Category/Region vary per (Store ID, Product ID) across dates
    cats_per_pair = int(df.groupby(["Store ID", "Product ID"])["Category"].nunique().max())
    regions_per_pair = int(df.groupby(["Store ID", "Product ID"])["Region"].nunique().max())

    return {
        "source_path": str(path),
        "source_filename": path.name,
        "row_count": int(len(df)),
        "column_count": len(REQUIRED_COLUMNS),
        "date_min": df["Date"].min().strftime("%Y-%m-%d"),
        "date_max": df["Date"].max().strftime("%Y-%m-%d"),
        "unique_dates": int(df["Date"].nunique()),
        "store_count": int(df["Store ID"].nunique()),
        "product_count": int(df["Product ID"].nunique()),
        "categories": sorted(df["Category"].unique().tolist()),
        "regions": sorted(df["Region"].unique().tolist()),
        "weather_conditions": sorted(df["Weather Condition"].unique().tolist()),
        "seasonalities": sorted(df["Seasonality"].unique().tolist()),
        "exact_duplicate_rows": exact_duplicates,
        "duplicate_date_store_product_keys": key_duplicates,
        "total_missing_cells": int(sum(null_counts.values())),
        "stock_capped_rows": stock_capped_rows,
        "stock_capped_pct": round(100.0 * stock_capped_rows / len(df), 3),
        "low_ending_stock_rows": low_ending_rows,
        "low_ending_stock_pct": round(100.0 * low_ending_rows / len(df), 2),
        "category_varies_per_product_over_time": cats_per_pair > 1,
        "region_varies_per_store_over_time": regions_per_pair > 1,
        "missing_secondary_fields": [
            "Product names & Store names",
            "Supplier name & contact details",
            "Unit cost & profit margin",
            "Supplier lead time & MOQ",
            "Shelf life / expiration & geographic coordinates",
        ],
    }


def extract_filter_options(df: pd.DataFrame) -> dict[str, Any]:
    return {
        "date_min": df["Date"].min().strftime("%Y-%m-%d"),
        "date_max": df["Date"].max().strftime("%Y-%m-%d"),
        "stores": sorted(df["Store ID"].unique().tolist()),
        "products": sorted(df["Product ID"].unique().tolist()),
        "categories": sorted(df["Category"].unique().tolist()),
        "regions": sorted(df["Region"].unique().tolist()),
    }


def apply_filters(df: pd.DataFrame, filters: FilterParams) -> pd.DataFrame:
    """Filter dataset deterministically by date range, store, product, category, and region."""
    mask = pd.Series(True, index=df.index)
    if filters.date_start:
        start_dt = pd.to_datetime(filters.date_start, errors="coerce")
        if pd.notna(start_dt):
            mask &= df["Date"] >= start_dt
    if filters.date_end:
        end_dt = pd.to_datetime(filters.date_end, errors="coerce")
        if pd.notna(end_dt):
            mask &= df["Date"] <= end_dt
    if filters.store_id and filters.store_id.upper() != "ALL":
        mask &= df["Store ID"] == filters.store_id
    if filters.product_id and filters.product_id.upper() != "ALL":
        mask &= df["Product ID"] == filters.product_id
    if filters.category and filters.category.upper() != "ALL":
        mask &= df["Category"] == filters.category
    if filters.region and filters.region.upper() != "ALL":
        mask &= df["Region"] == filters.region
    return df.loc[mask].copy()
