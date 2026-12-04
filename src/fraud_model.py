"""Transaction fraud classification ML pipeline (XGBoost & Random Forest)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from src.config import FRAUD_MODEL_PATH, MODELS_DIR, TRANSACTIONS_CSV

logger = logging.getLogger(__name__)

BEHAVIORAL_NUM_COLS = ["amount_inr", "log_amount", "hour_of_day", "is_night", "is_weekend"]
BEHAVIORAL_CAT_COLS = ["transaction_type", "merchant_category", "city", "day_of_week"]
FLAG_COLS = ["is_international", "velocity_flag", "geo_anomaly_flag", "high_amount_flag"]


def engineer_transaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create deterministic numerical, temporal, and binary flag features."""
    out = df.copy()
    out["amount_inr"] = out["amount_inr"].astype(float)
    out["log_amount"] = np.log1p(out["amount_inr"].clip(lower=0.0))
    out["hour_of_day"] = out["hour_of_day"].astype(int)
    out["is_night"] = out["hour_of_day"].isin([0, 1, 2, 3, 4, 5, 23]).astype(int)
    out["is_weekend"] = out["day_of_week"].astype(str).isin(["Saturday", "Sunday"]).astype(int)

    for col in FLAG_COLS:
        if pd.api.types.is_numeric_dtype(out[col]):
            out[col] = out[col].astype(int)
        else:
            out[col] = (
                out[col].astype(str).str.strip().str.lower().isin({"yes", "1", "true"}).astype(int)
            )
    return out


def _build_preprocessor(include_flags: bool) -> ColumnTransformer:
    """Build ColumnTransformer for numeric and categorical transaction features."""
    num_cols = BEHAVIORAL_NUM_COLS + (FLAG_COLS if include_flags else [])
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                BEHAVIORAL_CAT_COLS,
            ),
        ]
    )


def _evaluate_binary(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> dict[str, Any]:
    """Compute standard binary classification metrics."""
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def train_fraud_models(
    transactions_csv: Path = TRANSACTIONS_CSV,
    models_dir: Path = MODELS_DIR,
) -> dict[str, Any]:
    """Train both full-feature and behavioral-only fraud classifiers and persist best bundle."""
    models_dir.mkdir(parents=True, exist_ok=True)
    raw_df = pd.read_csv(transactions_csv)
    df = engineer_transaction_features(raw_df)
    y = df["fraud_label"].astype(int).to_numpy()

    train_idx, test_idx = train_test_split(
        np.arange(len(df)), test_size=0.2, stratify=y, random_state=42
    )
    train_df = df.iloc[train_idx]
    test_df = df.iloc[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    # 1. Operational XGBoost (includes anomaly/velocity/geo flags)
    op_xgb = Pipeline(
        steps=[
            ("prep", _build_preprocessor(include_flags=True)),
            (
                "clf",
                XGBClassifier(
                    n_estimators=150,
                    max_depth=4,
                    learning_rate=0.08,
                    subsample=0.9,
                    colsample_bytree=0.9,
                    eval_metric="logloss",
                    random_state=42,
                ),
            ),
        ]
    )
    op_xgb.fit(train_df, y_train)
    op_probs = op_xgb.predict_proba(test_df)[:, 1]
    op_preds = (op_probs >= 0.5).astype(int)
    op_metrics = _evaluate_binary(y_test, op_preds, op_probs)

    # 2. Behavioral-only XGBoost & Random Forest (excludes direct rule flags to prevent leakage)
    beh_xgb = Pipeline(
        steps=[
            ("prep", _build_preprocessor(include_flags=False)),
            (
                "clf",
                XGBClassifier(
                    n_estimators=180,
                    max_depth=4,
                    learning_rate=0.06,
                    scale_pos_weight=max(1.0, float((y_train == 0).sum() / max(1, (y_train == 1).sum()))),
                    eval_metric="logloss",
                    random_state=42,
                ),
            ),
        ]
    )
    beh_xgb.fit(train_df, y_train)
    beh_xgb_probs = beh_xgb.predict_proba(test_df)[:, 1]
    beh_xgb_preds = (beh_xgb_probs >= 0.5).astype(int)

    beh_rf = Pipeline(
        steps=[
            ("prep", _build_preprocessor(include_flags=False)),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=10,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )
    beh_rf.fit(train_df, y_train)
    beh_rf_probs = beh_rf.predict_proba(test_df)[:, 1]
    beh_rf_preds = (beh_rf_probs >= 0.5).astype(int)

    # Extract top behavioral feature importances
    prep = beh_xgb.named_steps["prep"]
    feature_names = list(prep.get_feature_names_out())
    importances = beh_xgb.named_steps["clf"].feature_importances_
    top_features = sorted(
        [
            {"feature": str(name), "importance": round(float(imp), 4)}
            for name, imp in zip(feature_names, importances)
        ],
        key=lambda x: x["importance"],
        reverse=True,
    )[:10]

    bundle = {
        "operational_xgb": op_xgb,
        "behavioral_xgb": beh_xgb,
        "behavioral_rf": beh_rf,
        "metrics": {
            "operational_xgb": op_metrics,
            "behavioral_xgb": _evaluate_binary(y_test, beh_xgb_preds, beh_xgb_probs),
            "behavioral_rf": _evaluate_binary(y_test, beh_rf_preds, beh_rf_probs),
            "top_behavioral_features": top_features,
        },
    }
    joblib.dump(bundle, FRAUD_MODEL_PATH)
    return bundle["metrics"]


class FraudRiskScorer:
    """Scores transactions for fraud probability and risk tier."""

    def __init__(self, model_path: Path = FRAUD_MODEL_PATH) -> None:
        if not model_path.exists():
            logger.info("Fraud model artifact missing; training on transactions dataset...")
            train_fraud_models()
        bundle = joblib.load(model_path)
        self.operational_model: Pipeline = bundle["operational_xgb"]
        self.behavioral_model: Pipeline = bundle["behavioral_xgb"]
        self.metrics: dict[str, Any] = bundle["metrics"]

    def score_transaction(
        self,
        transaction: dict[str, Any],
        use_flags: bool = True,
    ) -> dict[str, Any]:
        """Return fraud probability, risk tier, and top risk drivers for a single transaction."""
        df = engineer_transaction_features(pd.DataFrame([transaction]))
        model = self.operational_model if use_flags else self.behavioral_model
        prob = float(model.predict_proba(df)[0, 1])
        beh_prob = float(self.behavioral_model.predict_proba(df)[0, 1])

        if prob >= 0.75:
            tier = "High"
        elif prob >= 0.35:
            tier = "Medium"
        else:
            tier = "Low"

        drivers: list[str] = []
        row = df.iloc[0]
        if row["is_international"] == 1:
            drivers.append("International transaction")
        if row["geo_anomaly_flag"] == 1:
            drivers.append("Geographic location anomaly")
        if row["velocity_flag"] == 1:
            drivers.append("High transaction velocity breach")
        if row["high_amount_flag"] == 1 or float(row["amount_inr"]) >= 25000.0:
            drivers.append(f"Elevated amount (₹{float(row['amount_inr']):,.2f})")
        if row["is_night"] == 1:
            drivers.append(f"Off-hours activity ({int(row['hour_of_day']):02d}:00)")
        if str(row["merchant_category"]) in {"Unknown", "Crypto", "Digital", "International"}:
            drivers.append(f"High-risk merchant category ({row['merchant_category']})")

        return {
            "fraud_probability": round(prob, 4),
            "behavioral_probability": round(beh_prob, 4),
            "predicted_fraud": int(prob >= 0.5),
            "risk_tier": tier,
            "risk_drivers": drivers or ["Normal transaction profile"],
        }
