"""Reusable inference helpers for the NIDS web backend."""

from functools import lru_cache
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
import sklearn  # noqa: F401 - initialize sklearn DLLs on the main thread before async requests

from src.config import (
    BINARY_MODEL_PATH,
    CATEGORICAL_FEATURES,
    DEFAULT_FEATURE_VALUES,
    FEATURE_COLUMNS,
    MULTICLASS_MODEL_PATH,
    NUMERIC_FEATURES,
    RISK_LEVEL_MAP,
)


def models_available() -> bool:
    return BINARY_MODEL_PATH.exists() and MULTICLASS_MODEL_PATH.exists()


@lru_cache(maxsize=1)
def load_models():
    """Load and cache trained binary and multi-class sklearn pipelines."""
    if not models_available():
        raise FileNotFoundError(
            "Trained models not found in 'models/'. "
            "Place NSL-KDD files in 'data/raw/' and run: python -m src.train"
        )
    binary_pipe = joblib.load(BINARY_MODEL_PATH)
    multiclass_pipe = joblib.load(MULTICLASS_MODEL_PATH)
    return binary_pipe, multiclass_pipe


def _prepare_single_df(features: Dict[str, Any]) -> pd.DataFrame:
    row = dict(DEFAULT_FEATURE_VALUES)
    for key, val in features.items():
        if key in row and val is not None and val != "":
            row[key] = val

    df = pd.DataFrame([row])[FEATURE_COLUMNS]
    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].astype(str).str.strip().str.lower()
    for col in NUMERIC_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(float(DEFAULT_FEATURE_VALUES[col]))
    return df


def predict_single(features: Dict[str, Any]) -> Dict[str, Any]:
    """Predict intrusion verdict, attack category, risk level, and probabilities."""
    binary_pipe, multiclass_pipe = load_models()
    df = _prepare_single_df(features)

    bin_pred = int(binary_pipe.predict(df)[0])
    if hasattr(binary_pipe, "predict_proba"):
        bin_probs = binary_pipe.predict_proba(df)[0]
        attack_prob = float(bin_probs[1]) if len(bin_probs) > 1 else float(bin_pred)
    else:
        attack_prob = float(bin_pred)

    multi_pred = str(multiclass_pipe.predict(df)[0])
    category_probs: Dict[str, float] = {}
    if hasattr(multiclass_pipe, "predict_proba"):
        probs = multiclass_pipe.predict_proba(df)[0]
        classes = [str(c) for c in multiclass_pipe.classes_]
        for cls_name, p in zip(classes, probs):
            category_probs[cls_name] = round(float(p), 4)
    else:
        category_probs[multi_pred] = 1.0

    is_attack = bin_pred == 1 or multi_pred != "Normal"
    verdict = "INTRUSION DETECTED" if is_attack else "SAFE"
    risk_level = RISK_LEVEL_MAP.get(multi_pred, "High" if is_attack else "Low")
    confidence = round(attack_prob if bin_pred == 1 else (1.0 - attack_prob), 4)

    return {
        "is_attack": is_attack,
        "verdict": verdict,
        "attack_category": multi_pred,
        "risk_level": risk_level,
        "binary_confidence": confidence,
        "attack_probability": round(attack_prob, 4),
        "category_probabilities": dict(
            sorted(category_probs.items(), key=lambda item: item[1], reverse=True)
        ),
    }


def predict_batch(df: pd.DataFrame, max_preview: int = 200) -> Dict[str, Any]:
    """Run batch inference on a DataFrame of NSL-KDD rows."""
    binary_pipe, multiclass_pipe = load_models()
    X = df[FEATURE_COLUMNS].copy()

    bin_preds = np.asarray(binary_pipe.predict(X), dtype=int)
    if hasattr(binary_pipe, "predict_proba"):
        attack_probs = np.asarray(binary_pipe.predict_proba(X)[:, 1], dtype=float)
    else:
        attack_probs = bin_preds.astype(float)

    multi_preds = np.asarray(multiclass_pipe.predict(X), dtype=str)

    result_df = df.copy()
    result_df["predicted_is_attack"] = (bin_preds == 1) | (multi_preds != "Normal")
    result_df["predicted_verdict"] = np.where(
        result_df["predicted_is_attack"], "ATTACK", "NORMAL"
    )
    result_df["predicted_category"] = multi_preds
    result_df["attack_probability"] = np.round(attack_probs, 4)
    result_df["risk_level"] = [
        RISK_LEVEL_MAP.get(cat, "High" if is_atk else "Low")
        for cat, is_atk in zip(multi_preds, result_df["predicted_is_attack"])
    ]

    total = int(len(result_df))
    attacks = int(result_df["predicted_is_attack"].sum())
    normals = total - attacks

    category_counts = {
        str(k): int(v) for k, v in result_df["predicted_category"].value_counts().items()
    }

    has_ground_truth = "attack_category" in result_df.columns
    accuracy = None
    if has_ground_truth and total > 0:
        accuracy = round(
            float((result_df["predicted_category"] == result_df["attack_category"]).mean()),
            4,
        )

    preview_cols = [
        "protocol_type",
        "service",
        "flag",
        "src_bytes",
        "dst_bytes",
        "count",
        "predicted_verdict",
        "predicted_category",
        "attack_probability",
        "risk_level",
    ]
    if "attack_category" in result_df.columns:
        preview_cols.append("attack_category")

    preview_rows: List[Dict[str, Any]] = []
    for idx, row in result_df.head(max_preview).iterrows():
        entry = {"row_index": int(idx) + 1}
        for col in preview_cols:
            val = row[col]
            if isinstance(val, (np.floating, float)):
                entry[col] = round(float(val), 4)
            elif isinstance(val, (np.integer, int)):
                entry[col] = int(val)
            else:
                entry[col] = str(val)
        preview_rows.append(entry)

    return {
        "summary": {
            "total_rows": total,
            "normal_count": normals,
            "attack_count": attacks,
            "attack_rate_pct": round((attacks / total * 100.0) if total else 0.0, 2),
            "category_counts": category_counts,
            "ground_truth_accuracy": accuracy,
        },
        "preview_rows": preview_rows,
        "csv_content": result_df.to_csv(index=False),
    }
