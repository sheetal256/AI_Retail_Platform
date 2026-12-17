"""Leakage-free chronological forecasting, model evaluation, and stockout risk scoring."""

from __future__ import annotations

import hashlib
import importlib.util
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    f1_score,
    mean_absolute_error,
    precision_score,
    recall_score,
    root_mean_squared_error,
)
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_SEED = 42

ONE_HOT_COLS = [
    "Store ID",
    "Product ID",
    "Category",
    "Region",
    "Weather Condition",
    "Seasonality",
]


def _month_to_season(month: int) -> str:
    if month in (12, 1, 2):
        return "Winter"
    if month in (3, 4, 5):
        return "Spring"
    if month in (6, 7, 8):
        return "Summer"
    return "Autumn"


def _compute_dataset_fingerprint(df: pd.DataFrame) -> str:
    payload = (
        f"{len(df)}|{df['Date'].min()}|{df['Date'].max()}|"
        f"{df['Units Sold'].sum():.2f}|{df['Inventory Level'].sum():.2f}"
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def build_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create strictly past-only lag and rolling features per (Store ID, Product ID)."""
    work = df.sort_values(["Store ID", "Product ID", "Date"]).reset_index(drop=True).copy()
    grp = work.groupby(["Store ID", "Product ID"], sort=False)

    work["lag1_sold"] = grp["Units Sold"].shift(1)
    work["lag7_sold"] = grp["Units Sold"].shift(7)
    work["roll7_sold"] = grp["Units Sold"].transform(
        lambda s: s.shift(1).rolling(7, min_periods=3).mean()
    )
    work["roll30_sold"] = grp["Units Sold"].transform(
        lambda s: s.shift(1).rolling(30, min_periods=7).mean()
    )
    work["roll30_std_sold"] = grp["Units Sold"].transform(
        lambda s: s.shift(1).rolling(30, min_periods=7).std()
    ).fillna(0.0)
    work["lag1_inv"] = grp["Inventory Level"].shift(1)
    work["roll7_inv"] = grp["Inventory Level"].transform(
        lambda s: s.shift(1).rolling(7, min_periods=3).mean()
    )

    work["dayofweek"] = work["Date"].dt.dayofweek.astype(float)
    work["month"] = work["Date"].dt.month.astype(float)
    work["is_weekend"] = (work["Date"].dt.dayofweek >= 5).astype(float)
    work["low_ending_stock"] = (work["Ending Inventory"] < 30.0).astype(int)
    return work


@dataclass
class ForecastingBundle:
    fingerprint: str
    feature_cols_strict: list[str]
    feature_cols_stock_aware: list[str]
    split_info: dict[str, Any]
    metrics_table: list[dict[str, Any]]
    stockout_metrics: dict[str, Any]
    lstm_status: dict[str, Any]
    models: dict[str, Any]
    classifier: Any
    latest_snapshot_predictions: dict[tuple[str, str], dict[str, float]]


class ForecastingEngine:
    """Manages training, caching, evaluation, and horizon predictions."""

    def __init__(
        self,
        cache_path: Path,
        enable_lstm: bool = False,
        fallback_cache_path: Path | None = None,
    ) -> None:
        self.cache_path = Path(cache_path)
        self.fallback_cache_path = Path(fallback_cache_path) if fallback_cache_path else None
        self.enable_lstm = enable_lstm
        self.bundle: ForecastingBundle | None = None

    def fit_or_load(self, df: pd.DataFrame, force_retrain: bool = False) -> ForecastingBundle:
        fp = _compute_dataset_fingerprint(df)
        if not force_retrain:
            for candidate in (self.cache_path, self.fallback_cache_path):
                if candidate is not None and candidate.exists():
                    try:
                        cached: ForecastingBundle = joblib.load(candidate)
                        if getattr(cached, "fingerprint", None) == fp:
                            self.bundle = cached
                            return cached
                    except Exception:
                        pass

        bundle = self._train_all(df, fp)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, self.cache_path)
        self.bundle = bundle
        return bundle

    def _train_all(self, df: pd.DataFrame, fingerprint: str) -> ForecastingBundle:
        featured = build_lag_features(df)
        work = featured.dropna(
            subset=["lag1_sold", "lag7_sold", "roll7_sold", "roll30_sold", "lag1_inv", "roll7_inv"]
        ).copy()

        unique_dates = np.sort(work["Date"].unique())
        if len(unique_dates) < 30:
            raise ValueError(
                "At least 30 distinct historical dates after lag warm-up are required for chronological evaluation."
            )

        train_end_idx = max(10, int(len(unique_dates) * 0.75) - 1)
        val_end_idx = max(train_end_idx + 5, int(len(unique_dates) * 0.875) - 1)
        val_end_idx = min(val_end_idx, len(unique_dates) - 5)

        train_cutoff = pd.Timestamp(unique_dates[train_end_idx])
        val_cutoff = pd.Timestamp(unique_dates[val_end_idx])

        encoded = pd.get_dummies(work, columns=ONE_HOT_COLS, drop_first=False, dtype=float)
        excluded_cols = {
            "Date",
            "Units Sold",
            "Demand Forecast",  # Explicitly excluded to prevent target leakage
            "Units Ordered",
            "Inventory Level",
            "Estimated Revenue",
            "Sell Through Rate",
            "Ending Inventory",
            "low_ending_stock",
        }
        feature_cols_strict = [c for c in encoded.columns if c not in excluded_cols]
        feature_cols_stock_aware = feature_cols_strict + ["Inventory Level"]

        train_mask = work["Date"] <= train_cutoff
        val_mask = (work["Date"] > train_cutoff) & (work["Date"] <= val_cutoff)
        test_mask = work["Date"] > val_cutoff

        X_train_strict = encoded.loc[train_mask, feature_cols_strict]
        X_val_strict = encoded.loc[val_mask, feature_cols_strict]
        X_test_strict = encoded.loc[test_mask, feature_cols_strict]

        X_train_stock = encoded.loc[train_mask, feature_cols_stock_aware]
        X_val_stock = encoded.loc[val_mask, feature_cols_stock_aware]
        X_test_stock = encoded.loc[test_mask, feature_cols_stock_aware]

        y_train = encoded.loc[train_mask, "Units Sold"].to_numpy()
        y_val = encoded.loc[val_mask, "Units Sold"].to_numpy()
        y_test = encoded.loc[test_mask, "Units Sold"].to_numpy()

        split_info = {
            "train_start": pd.Timestamp(work.loc[train_mask, "Date"].min()).strftime("%Y-%m-%d"),
            "train_end": train_cutoff.strftime("%Y-%m-%d"),
            "train_rows": int(train_mask.sum()),
            "val_start": pd.Timestamp(work.loc[val_mask, "Date"].min()).strftime("%Y-%m-%d"),
            "val_end": val_cutoff.strftime("%Y-%m-%d"),
            "val_rows": int(val_mask.sum()),
            "test_start": pd.Timestamp(work.loc[test_mask, "Date"].min()).strftime("%Y-%m-%d"),
            "test_end": pd.Timestamp(work.loc[test_mask, "Date"].max()).strftime("%Y-%m-%d"),
            "test_rows": int(test_mask.sum()),
            "leakage_guard": (
                "CSV 'Demand Forecast' column is excluded from all training and inference features."
            ),
            "target_column": "Units Sold",
        }

        metrics_table: list[dict[str, Any]] = []

        # 1. Baseline: 30-day rolling mean (past-only)
        val_base = encoded.loc[val_mask, "roll30_sold"].to_numpy()
        test_base = encoded.loc[test_mask, "roll30_sold"].to_numpy()
        metrics_table.append(
            self._score_regression(
                key="baseline_ma30",
                name="Baseline (30-Day Moving Avg)",
                scope="Past-only (strict horizon)",
                y_val=y_val,
                pred_val=val_base,
                y_test=y_test,
                pred_test=test_base,
            )
        )

        # 2. Random Forest Regressor (strict past-only)
        rf_model = RandomForestRegressor(
            n_estimators=60, max_depth=10, min_samples_leaf=5, n_jobs=-1, random_state=RANDOM_SEED
        )
        rf_model.fit(X_train_strict, y_train)
        metrics_table.append(
            self._score_regression(
                key="random_forest",
                name="Random Forest Regressor",
                scope="Past-only (strict horizon)",
                y_val=y_val,
                pred_val=np.clip(rf_model.predict(X_val_strict), 0, None),
                y_test=y_test,
                pred_test=np.clip(rf_model.predict(X_test_strict), 0, None),
            )
        )

        # 3. XGBoost Regressor (strict past-only)
        xgb_strict = xgb.XGBRegressor(
            n_estimators=120,
            max_depth=5,
            learning_rate=0.08,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=RANDOM_SEED,
            n_jobs=-1,
        )
        xgb_strict.fit(X_train_strict, y_train)
        metrics_table.append(
            self._score_regression(
                key="xgboost_strict",
                name="XGBoost Regressor (Horizon)",
                scope="Past-only (strict horizon)",
                y_val=y_val,
                pred_val=np.clip(xgb_strict.predict(X_val_strict), 0, None),
                y_test=y_test,
                pred_test=np.clip(xgb_strict.predict(X_test_strict), 0, None),
            )
        )

        # 4. Neural Network (MLPRegressor, past-only)
        mlp_model = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "mlp",
                    MLPRegressor(
                        hidden_layer_sizes=(32, 16),
                        max_iter=50,
                        early_stopping=True,
                        random_state=RANDOM_SEED,
                    ),
                ),
            ]
        )
        mlp_model.fit(X_train_strict, y_train)
        metrics_table.append(
            self._score_regression(
                key="mlp_nn",
                name="Neural Network (MLP)",
                scope="Past-only (strict horizon)",
                y_val=y_val,
                pred_val=np.clip(mlp_model.predict(X_val_strict), 0, None),
                y_test=y_test,
                pred_test=np.clip(mlp_model.predict(X_test_strict), 0, None),
            )
        )

        # 5. XGBoost (Opening-Stock-Aware Same-Day Capacity Model)
        xgb_stock = xgb.XGBRegressor(
            n_estimators=120,
            max_depth=5,
            learning_rate=0.08,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=RANDOM_SEED,
            n_jobs=-1,
        )
        xgb_stock.fit(X_train_stock, y_train)
        metrics_table.append(
            self._score_regression(
                key="xgboost_stock_aware",
                name="XGBoost (Opening-Stock-Aware)",
                scope="Uses start-of-day Inventory Level",
                y_val=y_val,
                pred_val=np.clip(xgb_stock.predict(X_val_stock), 0, None),
                y_test=y_test,
                pred_test=np.clip(xgb_stock.predict(X_test_stock), 0, None),
            )
        )

        # 6. Stockout / Low Ending-Stock Risk Classifier
        y_cls_train = encoded.loc[train_mask, "low_ending_stock"].to_numpy()
        y_cls_val = encoded.loc[val_mask, "low_ending_stock"].to_numpy()
        y_cls_test = encoded.loc[test_mask, "low_ending_stock"].to_numpy()
        pos_rate = float(y_cls_train.mean()) if len(y_cls_train) else 0.15
        scale_pos = (1.0 - pos_rate) / max(pos_rate, 1e-4)

        classifier = xgb.XGBClassifier(
            n_estimators=110,
            max_depth=4,
            learning_rate=0.08,
            scale_pos_weight=scale_pos,
            random_state=RANDOM_SEED,
            n_jobs=-1,
        )
        classifier.fit(X_train_stock, y_cls_train)

        cls_val_pred = classifier.predict(X_val_stock)
        cls_test_pred = classifier.predict(X_test_stock)
        stockout_metrics = {
            "label_definition": "Ending Inventory < 30 units (Inventory Level - Units Sold < 30)",
            "train_positive_rate_pct": round(100.0 * float(y_cls_train.mean()), 2),
            "val_positive_rate_pct": round(100.0 * float(y_cls_val.mean()), 2),
            "test_positive_rate_pct": round(100.0 * float(y_cls_test.mean()), 2),
            "val_precision": round(float(precision_score(y_cls_val, cls_val_pred, zero_division=0)), 3),
            "val_recall": round(float(recall_score(y_cls_val, cls_val_pred, zero_division=0)), 3),
            "val_f1": round(float(f1_score(y_cls_val, cls_val_pred, zero_division=0)), 3),
            "test_precision": round(float(precision_score(y_cls_test, cls_test_pred, zero_division=0)), 3),
            "test_recall": round(float(recall_score(y_cls_test, cls_test_pred, zero_division=0)), 3),
            "test_f1": round(float(f1_score(y_cls_test, cls_test_pred, zero_division=0)), 3),
        }

        # 7. Optional TensorFlow LSTM status check (never fabricated)
        lstm_status = self._check_optional_lstm()

        # Precompute fast next-day snapshot predictions for every (Store ID, Product ID)
        latest_date = featured["Date"].max()
        latest_rows = encoded.loc[work["Date"] == latest_date].copy()
        latest_raw = work.loc[work["Date"] == latest_date].copy()

        strict_preds = np.clip(xgb_strict.predict(latest_rows[feature_cols_strict]), 0, None)
        stock_preds = np.clip(xgb_stock.predict(latest_rows[feature_cols_stock_aware]), 0, None)
        risk_probs = classifier.predict_proba(latest_rows[feature_cols_stock_aware])[:, 1]

        snapshot_preds: dict[tuple[str, str], dict[str, float]] = {}
        for idx, (_, raw_row) in enumerate(latest_raw.iterrows()):
            key = (str(raw_row["Store ID"]), str(raw_row["Product ID"]))
            snapshot_preds[key] = {
                "xgb_strict_next_day": round(float(strict_preds[idx]), 2),
                "xgb_stock_aware_next_day": round(float(stock_preds[idx]), 2),
                "baseline_ma30": round(float(raw_row["roll30_sold"]), 2),
                "low_stock_risk_prob": round(float(risk_probs[idx]), 3),
            }

        models = {
            "random_forest": rf_model,
            "xgboost_strict": xgb_strict,
            "mlp_nn": mlp_model,
            "xgboost_stock_aware": xgb_stock,
        }

        return ForecastingBundle(
            fingerprint=fingerprint,
            feature_cols_strict=feature_cols_strict,
            feature_cols_stock_aware=feature_cols_stock_aware,
            split_info=split_info,
            metrics_table=metrics_table,
            stockout_metrics=stockout_metrics,
            lstm_status=lstm_status,
            models=models,
            classifier=classifier,
            latest_snapshot_predictions=snapshot_preds,
        )

    @staticmethod
    def _score_regression(
        key: str,
        name: str,
        scope: str,
        y_val: np.ndarray,
        pred_val: np.ndarray,
        y_test: np.ndarray,
        pred_test: np.ndarray,
    ) -> dict[str, Any]:
        return {
            "key": key,
            "model_name": name,
            "feature_scope": scope,
            "val_mae": round(float(mean_absolute_error(y_val, pred_val)), 2),
            "val_rmse": round(float(root_mean_squared_error(y_val, pred_val)), 2),
            "test_mae": round(float(mean_absolute_error(y_test, pred_test)), 2),
            "test_rmse": round(float(root_mean_squared_error(y_test, pred_test)), 2),
        }

    def _check_optional_lstm(self) -> dict[str, Any]:
        has_tf = importlib.util.find_spec("tensorflow") is not None
        if not self.enable_lstm:
            return {
                "active": False,
                "tensorflow_installed": has_tf,
                "message": (
                    "Optional LSTM/GRU experiment is disabled (ENABLE_LSTM=false). "
                    "App runs with Baseline MA-30, Random Forest, XGBoost, and scikit-learn MLP."
                ),
            }
        if not has_tf:
            return {
                "active": False,
                "tensorflow_installed": False,
                "message": (
                    "ENABLE_LSTM=true was requested, but TensorFlow is not installed in this Python environment. "
                    "Install TensorFlow optionally if needed; core ML models remain active."
                ),
            }
        return {
            "active": False,
            "tensorflow_installed": True,
            "message": "TensorFlow detected; sequence LSTM can be run as an offline notebook experiment.",
        }

    def predict_horizon(
        self,
        df: pd.DataFrame,
        store_id: str,
        product_id: str,
        horizon_days: int = 14,
        model_key: str = "xgboost_strict",
        discount_override: float | None = None,
        holiday_override: int | None = None,
        weather_override: str | None = None,
    ) -> dict[str, Any]:
        """Generate chronological multi-day horizon forecasts with documented assumptions."""
        if self.bundle is None:
            self.fit_or_load(df)
        assert self.bundle is not None

        pair_df = df[(df["Store ID"] == store_id) & (df["Product ID"] == product_id)].sort_values("Date")
        if pair_df.empty:
            raise ValueError(f"No historical records found for Store {store_id} and Product {product_id}.")

        latest = pair_df.iloc[-1]
        history_tail = pair_df.tail(45)

        sold_history = pair_df["Units Sold"].tolist()
        inv_history = pair_df["Inventory Level"].tolist()

        assumed_price = float(latest["Price"])
        assumed_comp_price = float(latest["Competitor Pricing"])
        assumed_discount = float(latest["Discount"]) if discount_override is None else float(discount_override)
        assumed_holiday = 0.0 if holiday_override is None else float(holiday_override)
        assumed_weather = (
            str(pair_df["Weather Condition"].mode().iloc[0])
            if weather_override is None
            else str(weather_override)
        )
        assumed_category = str(latest["Category"])
        assumed_region = str(latest["Region"])
        effective_price = assumed_price * (1.0 - assumed_discount / 100.0)
        price_gap = assumed_price - assumed_comp_price

        # Uncertainty band derived from selected model's Test RMSE
        metric_row = next(
            (m for m in self.bundle.metrics_table if m["key"] == model_key),
            self.bundle.metrics_table[2],
        )
        test_rmse = float(metric_row["test_rmse"])
        half_band = 1.28 * test_rmse  # ~80% normal residual band

        last_date = pd.Timestamp(latest["Date"])
        sim_inv = float(latest["Inventory Level"])

        future_rows: list[dict[str, Any]] = []
        for step in range(1, horizon_days + 1):
            f_date = last_date + pd.Timedelta(days=step)
            lag1_s = sold_history[-1]
            lag7_s = sold_history[-7] if len(sold_history) >= 7 else float(np.mean(sold_history))
            roll7_s = float(np.mean(sold_history[-7:]))
            roll30_s = float(np.mean(sold_history[-30:]))
            roll30_std = float(np.std(sold_history[-30:], ddof=1)) if len(sold_history[-30:]) > 1 else 0.0
            lag1_i = inv_history[-1]
            roll7_i = float(np.mean(inv_history[-7:]))

            row_dict: dict[str, float] = {c: 0.0 for c in self.bundle.feature_cols_stock_aware}
            row_dict.update(
                {
                    "Price": assumed_price,
                    "Discount": assumed_discount,
                    "Holiday/Promotion": assumed_holiday,
                    "Competitor Pricing": assumed_comp_price,
                    "Effective Price": effective_price,
                    "Price Gap vs Competitor": price_gap,
                    "lag1_sold": lag1_s,
                    "lag7_sold": lag7_s,
                    "roll7_sold": roll7_s,
                    "roll30_sold": roll30_s,
                    "roll30_std_sold": roll30_std,
                    "lag1_inv": lag1_i,
                    "roll7_inv": roll7_i,
                    "dayofweek": float(f_date.dayofweek),
                    "month": float(f_date.month),
                    "is_weekend": float(f_date.dayofweek >= 5),
                    "Inventory Level": sim_inv,
                }
            )
            season = _month_to_season(f_date.month)
            for prefix, val in [
                ("Store ID", store_id),
                ("Product ID", product_id),
                ("Category", assumed_category),
                ("Region", assumed_region),
                ("Weather Condition", assumed_weather),
                ("Seasonality", season),
            ]:
                col = f"{prefix}_{val}"
                if col in row_dict:
                    row_dict[col] = 1.0

            if model_key == "baseline_ma30":
                pred = roll30_s
            elif model_key == "xgboost_stock_aware":
                X_one = pd.DataFrame([row_dict])[self.bundle.feature_cols_stock_aware]
                pred = float(np.clip(self.bundle.models["xgboost_stock_aware"].predict(X_one)[0], 0, None))
            else:
                chosen_key = model_key if model_key in self.bundle.models else "xgboost_strict"
                X_one = pd.DataFrame([row_dict])[self.bundle.feature_cols_strict]
                pred = float(np.clip(self.bundle.models[chosen_key].predict(X_one)[0], 0, None))

            # Baseline comparison always uses rolling 30-day average
            base_pred = roll30_s

            sold_history.append(pred)
            # Track illustrative unreplenished inventory decay only for stock-aware simulation
            sim_inv = max(0.0, sim_inv - pred)
            inv_history.append(sim_inv)

            future_rows.append(
                {
                    "date": f_date.strftime("%Y-%m-%d"),
                    "predicted_units": round(pred, 2),
                    "baseline_units": round(base_pred, 2),
                    "lower_bound": round(max(0.0, pred - half_band), 2),
                    "upper_bound": round(pred + half_band, 2),
                }
            )

        historical_series = [
            {
                "date": r["Date"].strftime("%Y-%m-%d"),
                "units_sold": round(float(r["Units Sold"]), 2),
                "inventory_level": round(float(r["Inventory Level"]), 2),
                "csv_demand_forecast": round(float(r["Demand Forecast"]), 2),
            }
            for _, r in history_tail.iterrows()
        ]

        return {
            "store_id": store_id,
            "product_id": product_id,
            "horizon_days": horizon_days,
            "model_key": model_key,
            "model_name": metric_row["model_name"],
            "model_metrics": metric_row,
            "assumptions": {
                "price": round(assumed_price, 2),
                "discount_pct": round(assumed_discount, 1),
                "holiday_promotion": int(assumed_holiday),
                "weather_condition": assumed_weather,
                "latest_category": assumed_category,
                "latest_region": assumed_region,
                "note": (
                    "Future weather, promotions, and discounts are unknown in advance and use "
                    "documented baseline assumptions unless explicitly adjusted."
                ),
            },
            "historical": historical_series,
            "forecast": future_rows,
            "total_predicted_units": round(sum(r["predicted_units"] for r in future_rows), 1),
            "avg_daily_predicted": round(sum(r["predicted_units"] for r in future_rows) / horizon_days, 2),
        }
