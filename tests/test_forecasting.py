"""Tests for chronological forecasting, leakage prevention, and horizon predictions."""

from pathlib import Path

from app.config import resolve_csv_path
from app.data_loader import load_and_validate_csv
from app.forecasting import ForecastingEngine


def test_chronological_split_and_no_leakage(tmp_path: Path):
    bundle = load_and_validate_csv(resolve_csv_path())
    engine = ForecastingEngine(cache_path=tmp_path / "model_cache.joblib", enable_lstm=False)
    fb = engine.fit_or_load(bundle.df)

    # Ensure Demand Forecast is excluded from all model features
    assert "Demand Forecast" not in fb.feature_cols_strict
    assert "Demand Forecast" not in fb.feature_cols_stock_aware
    assert "Inventory Level" not in fb.feature_cols_strict
    assert "Inventory Level" in fb.feature_cols_stock_aware

    # Ensure strict chronological ordering
    sp = fb.split_info
    assert sp["train_end"] < sp["val_start"]
    assert sp["val_end"] < sp["test_start"]

    # Ensure all regression metrics are positive and finite
    assert len(fb.metrics_table) == 5
    for m in fb.metrics_table:
        assert m["val_mae"] > 0
        assert m["test_mae"] > 0
        assert m["test_rmse"] >= m["test_mae"]

    # Stockout classifier metrics
    assert 0.0 <= fb.stockout_metrics["test_precision"] <= 1.0
    assert 0.0 <= fb.stockout_metrics["test_recall"] <= 1.0
    assert 0.0 <= fb.stockout_metrics["test_f1"] <= 1.0
    assert fb.lstm_status["active"] is False

    # Horizon forecast
    fc = engine.predict_horizon(bundle.df, store_id="S001", product_id="P0001", horizon_days=14)
    assert len(fc["forecast"]) == 14
    assert all(r["predicted_units"] >= 0 for r in fc["forecast"])
    assert all(r["upper_bound"] >= r["predicted_units"] >= r["lower_bound"] for r in fc["forecast"])
