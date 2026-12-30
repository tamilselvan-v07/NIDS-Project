"""Train and evaluate NIDS ML models on the Kaggle NSL-KDD dataset."""

from datetime import datetime, timezone
import json
import time
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.config import (
    ATTACK_CATEGORIES,
    BINARY_MODEL_PATH,
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    METRICS_PATH,
    MODELS_DIR,
    MULTICLASS_MODEL_PATH,
    NUMERIC_FEATURES,
    SAMPLE_CSV_PATH,
    SAMPLES_DIR,
)
from src.data_loader import load_train_test


def build_preprocessor(dense_output: bool = False) -> ColumnTransformer:
    """Build ColumnTransformer for NSL-KDD categorical & numeric features."""
    return ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=not dense_output),
                CATEGORICAL_FEATURES,
            ),
            ("num", StandardScaler(), NUMERIC_FEATURES),
        ],
        remainder="drop",
    )


def get_candidate_models(random_state: int = 42) -> Dict[str, tuple[Any, bool]]:
    """Return mapping of model_name -> (estimator, requires_dense)."""
    return {
        "Logistic Regression": (
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=random_state),
            False,
        ),
        "Decision Tree": (
            DecisionTreeClassifier(max_depth=18, class_weight="balanced", random_state=random_state),
            False,
        ),
        "Random Forest": (
            RandomForestClassifier(
                n_estimators=150,
                max_depth=22,
                n_jobs=-1,
                class_weight="balanced",
                random_state=random_state,
            ),
            False,
        ),
        "HistGradientBoosting": (
            HistGradientBoostingClassifier(
                max_iter=180,
                max_depth=10,
                learning_rate=0.08,
                random_state=random_state,
            ),
            True,
        ),
    }


def extract_top_features(pipeline: Pipeline, top_k: int = 15) -> List[Dict[str, Any]]:
    """Extract top feature importances from a fitted pipeline if supported."""
    clf = pipeline.named_steps["clf"]
    pre = pipeline.named_steps["preprocessor"]

    try:
        feature_names = list(pre.get_feature_names_out())
    except Exception:
        return []

    if hasattr(clf, "feature_importances_"):
        importances = np.asarray(clf.feature_importances_, dtype=float)
    elif hasattr(clf, "coef_"):
        coef = np.asarray(clf.coef_, dtype=float)
        importances = np.mean(np.abs(coef), axis=0) if coef.ndim > 1 else np.abs(coef)
    else:
        return []

    if len(importances) != len(feature_names):
        return []

    # Clean transformer prefixes like "num__src_bytes" -> "src_bytes"
    cleaned_names = [name.split("__", 1)[-1] for name in feature_names]
    order = np.argsort(importances)[::-1][:top_k]

    total = float(importances[order].sum()) or 1.0
    return [
        {
            "feature": cleaned_names[idx],
            "importance": round(float(importances[idx]), 6),
            "relative_pct": round(float(importances[idx]) / total * 100.0, 2),
        }
        for idx in order
    ]


def save_sample_csv(test_df: pd.DataFrame, max_per_class: int = 6) -> None:
    """Save a small balanced sample CSV for instant web UI batch testing."""
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    parts = []
    for cat in ATTACK_CATEGORIES:
        subset = test_df[test_df["attack_category"] == cat]
        if len(subset) > 0:
            parts.append(subset.sample(n=min(max_per_class, len(subset)), random_state=42))
    sample = pd.concat(parts, ignore_index=True) if parts else test_df.head(25)
    sample[FEATURE_COLUMNS + ["label"]].to_csv(SAMPLE_CSV_PATH, index=False)
    print(f"Saved sample batch CSV ({len(sample)} rows) to: {SAMPLE_CSV_PATH}")


def train_and_evaluate() -> Dict[str, Any]:
    """Run full training, comparison, and artifact persistence."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    train_df, test_df = load_train_test()

    X_train = train_df[FEATURE_COLUMNS]
    X_test = test_df[FEATURE_COLUMNS]
    y_train_bin = train_df["binary_target"].to_numpy()
    y_test_bin = test_df["binary_target"].to_numpy()
    y_train_multi = train_df["attack_category"].to_numpy()
    y_test_multi = test_df["attack_category"].to_numpy()

    save_sample_csv(test_df)

    # ── Binary classification ──────────────────────────────────────────
    print("\n=== Training Binary Classifiers (Normal vs Attack) ===")
    binary_results: List[Dict[str, Any]] = []
    best_bin_name = ""
    best_bin_f1 = -1.0
    best_bin_pipe: Pipeline | None = None
    best_bin_cm: List[List[int]] = []

    for name, (estimator, dense) in get_candidate_models().items():
        pipe = Pipeline(
            [
                ("preprocessor", build_preprocessor(dense_output=dense)),
                ("clf", estimator),
            ]
        )
        t0 = time.perf_counter()
        pipe.fit(X_train, y_train_bin)
        elapsed = time.perf_counter() - t0

        preds = pipe.predict(X_test)
        roc_auc = None
        if hasattr(pipe, "predict_proba"):
            probs = pipe.predict_proba(X_test)[:, 1]
            roc_auc = round(float(roc_auc_score(y_test_bin, probs)), 4)

        acc = round(float(accuracy_score(y_test_bin, preds)), 4)
        prec = round(float(precision_score(y_test_bin, preds, zero_division=0)), 4)
        rec = round(float(recall_score(y_test_bin, preds, zero_division=0)), 4)
        f1 = round(float(f1_score(y_test_bin, preds, average="weighted", zero_division=0)), 4)

        binary_results.append(
            {
                "model": name,
                "accuracy": acc,
                "precision": prec,
                "recall": rec,
                "f1_weighted": f1,
                "roc_auc": roc_auc,
                "train_seconds": round(elapsed, 2),
            }
        )
        print(f"  {name:22s} | Acc={acc:.4f} F1={f1:.4f} AUC={roc_auc} ({elapsed:.1f}s)")

        if f1 > best_bin_f1:
            best_bin_f1 = f1
            best_bin_name = name
            best_bin_pipe = pipe
            best_bin_cm = confusion_matrix(y_test_bin, preds, labels=[0, 1]).tolist()

    assert best_bin_pipe is not None
    joblib.dump(best_bin_pipe, BINARY_MODEL_PATH)
    print(f"Saved best binary model ({best_bin_name}) -> {BINARY_MODEL_PATH}")

    # ── Multi-class classification ─────────────────────────────────────
    print("\n=== Training Multi-class Classifiers (5 Categories) ===")
    multi_results: List[Dict[str, Any]] = []
    best_multi_name = ""
    best_multi_f1 = -1.0
    best_multi_pipe: Pipeline | None = None
    best_multi_cm: List[List[int]] = []

    all_present = set(y_train_multi) | set(y_test_multi)
    present_labels = [cat for cat in ATTACK_CATEGORIES if cat in all_present]
    for extra in sorted(all_present - set(present_labels)):
        present_labels.append(str(extra))

    for name, (estimator, dense) in get_candidate_models().items():
        pipe = Pipeline(
            [
                ("preprocessor", build_preprocessor(dense_output=dense)),
                ("clf", estimator),
            ]
        )
        t0 = time.perf_counter()
        pipe.fit(X_train, y_train_multi)
        elapsed = time.perf_counter() - t0

        preds = pipe.predict(X_test)
        acc = round(float(accuracy_score(y_test_multi, preds)), 4)
        prec = round(float(precision_score(y_test_multi, preds, average="weighted", zero_division=0)), 4)
        rec = round(float(recall_score(y_test_multi, preds, average="weighted", zero_division=0)), 4)
        f1 = round(float(f1_score(y_test_multi, preds, average="weighted", zero_division=0)), 4)

        multi_results.append(
            {
                "model": name,
                "accuracy": acc,
                "precision": prec,
                "recall": rec,
                "f1_weighted": f1,
                "train_seconds": round(elapsed, 2),
            }
        )
        print(f"  {name:22s} | Acc={acc:.4f} F1={f1:.4f} ({elapsed:.1f}s)")

        if f1 > best_multi_f1:
            best_multi_f1 = f1
            best_multi_name = name
            best_multi_pipe = pipe
            best_multi_cm = confusion_matrix(
                y_test_multi, preds, labels=present_labels
            ).tolist()

    assert best_multi_pipe is not None
    joblib.dump(best_multi_pipe, MULTICLASS_MODEL_PATH)
    print(f"Saved best multi-class model ({best_multi_name}) -> {MULTICLASS_MODEL_PATH}")

    # Prefer Random Forest / tree feature importances if best model lacks them
    top_features = extract_top_features(best_bin_pipe, top_k=15)
    if not top_features:
        top_features = extract_top_features(best_multi_pipe, top_k=15)

    metrics = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "name": "NSL-KDD (Kaggle: hassan06/nslkdd)",
            "train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
            "num_features": len(FEATURE_COLUMNS),
            "train_distribution": {
                k: int(v) for k, v in train_df["attack_category"].value_counts().items()
            },
            "test_distribution": {
                k: int(v) for k, v in test_df["attack_category"].value_counts().items()
            },
        },
        "binary": {
            "best_model": best_bin_name,
            "labels": ["Normal", "Attack"],
            "confusion_matrix": best_bin_cm,
            "leaderboard": sorted(binary_results, key=lambda r: r["f1_weighted"], reverse=True),
        },
        "multiclass": {
            "best_model": best_multi_name,
            "labels": present_labels,
            "confusion_matrix": best_multi_cm,
            "leaderboard": sorted(multi_results, key=lambda r: r["f1_weighted"], reverse=True),
        },
        "top_features": top_features,
    }

    with METRICS_PATH.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved evaluation metrics -> {METRICS_PATH}")
    return metrics


if __name__ == "__main__":
    train_and_evaluate()
