"""Robust loader for Kaggle NSL-KDD .txt and .csv files."""

from pathlib import Path
from typing import Iterable, Tuple

import numpy as np
import pandas as pd

from src.config import (
    ALL_COLUMNS_NO_DIFFICULTY,
    ALL_COLUMNS_WITH_DIFFICULTY,
    ATTACK_TYPE_MAP,
    CATEGORICAL_FEATURES,
    DEFAULT_FEATURE_VALUES,
    DIFFICULTY_COLUMN,
    FEATURE_COLUMNS,
    LABEL_COLUMN,
    NUMERIC_FEATURES,
    RAW_DATA_DIR,
    TEST_FILE_CANDIDATES,
    TRAIN_FILE_CANDIDATES,
)


def _find_existing_file(candidates: Iterable[Path]) -> Path | None:
    for path in candidates:
        if path.exists() and path.is_file():
            return path
    return None


def _looks_like_header(first_line: str) -> bool:
    tokens = [tok.strip().lower().strip('"') for tok in first_line.split(",")]
    return "duration" in tokens or "protocol_type" in tokens


def _find_arff_data_start(lines: list[str]) -> int | None:
    """Return the line index immediately after @data if file is in ARFF format."""
    for idx, line in enumerate(lines[:200]):
        stripped = line.strip().lower()
        if stripped == "@data":
            return idx + 1
    return None


def _map_label_to_category(series: pd.Series) -> pd.Series:
    """Map fine-grained attack names or binary ARFF labels to category names."""
    cleaned = series.astype(str).str.strip().str.lower().str.rstrip(".").str.strip("'\"")
    mapped = cleaned.map(ATTACK_TYPE_MAP)
    # ARFF variants use binary 'normal' / 'anomaly' labels
    return mapped.where(
        mapped.notna(),
        np.where(cleaned == "anomaly", "Anomaly", "Probe"),
    )


def read_nsl_kdd_file(file_path: Path | str, require_label: bool = True) -> pd.DataFrame:
    """Read an NSL-KDD file (headered CSV, headerless TXT, or ARFF format)."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    with path.open("r", encoding="utf-8", errors="ignore") as f:
        preview_lines = [f.readline() for _ in range(200)]

    if not any(line.strip() for line in preview_lines):
        raise ValueError(f"File is empty: {path}")

    arff_skip = _find_arff_data_start(preview_lines)
    if arff_skip is not None:
        raw_df = pd.read_csv(path, header=None, skiprows=arff_skip)
        num_cols = raw_df.shape[1]
        if num_cols == 43:
            raw_df.columns = ALL_COLUMNS_WITH_DIFFICULTY
        elif num_cols == 42:
            raw_df.columns = ALL_COLUMNS_NO_DIFFICULTY
        elif num_cols == 41:
            raw_df.columns = FEATURE_COLUMNS
        else:
            raise ValueError(
                f"Expected 41, 42, or 43 columns in ARFF file '{path.name}', "
                f"found {num_cols}."
            )
        df = raw_df
    else:
        first_line = next(line for line in preview_lines if line.strip())
        has_header = _looks_like_header(first_line)
        if has_header:
            df = pd.read_csv(path)
            df.columns = [str(c).strip().lower() for c in df.columns]
            if "class" in df.columns and LABEL_COLUMN not in df.columns:
                df = df.rename(columns={"class": LABEL_COLUMN})
        else:
            raw_df = pd.read_csv(path, header=None)
            num_cols = raw_df.shape[1]
            if num_cols == 43:
                raw_df.columns = ALL_COLUMNS_WITH_DIFFICULTY
            elif num_cols == 42:
                raw_df.columns = ALL_COLUMNS_NO_DIFFICULTY
            elif num_cols == 41:
                raw_df.columns = FEATURE_COLUMNS
            else:
                raise ValueError(
                    f"Expected 41, 42, or 43 columns in headerless file '{path.name}', "
                    f"found {num_cols}."
                )
            df = raw_df

    # Ensure all expected feature columns exist
    missing = [col for col in FEATURE_COLUMNS if col not in df.columns]
    if missing:
        if require_label:
            raise ValueError(f"Missing required feature columns: {missing[:5]}")
        # Fill missing optional columns with safe defaults for inference uploads
        for col in missing:
            df[col] = DEFAULT_FEATURE_VALUES[col]

    # Clean categorical columns
    for col in CATEGORICAL_FEATURES:
        df[col] = (
            df[col]
            .fillna(DEFAULT_FEATURE_VALUES[col])
            .astype(str)
            .str.strip()
            .str.lower()
        )

    # Clean numeric columns
    for col in NUMERIC_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df[col] = df[col].replace([np.inf, -np.inf], np.nan)
        df[col] = df[col].fillna(float(DEFAULT_FEATURE_VALUES[col]))

    if LABEL_COLUMN in df.columns:
        df[LABEL_COLUMN] = (
            df[LABEL_COLUMN]
            .astype(str)
            .str.strip()
            .str.lower()
            .str.rstrip(".")
            .str.strip("'\"")
        )
        df["attack_category"] = _map_label_to_category(df[LABEL_COLUMN])
        df["binary_target"] = (df["attack_category"] != "Normal").astype(int)
    elif require_label:
        raise ValueError(
            f"Label column '{LABEL_COLUMN}' not found in '{path.name}'."
        )

    if DIFFICULTY_COLUMN in df.columns:
        df = df.drop(columns=[DIFFICULTY_COLUMN])

    return df


def read_nsl_kdd_bytes(content: bytes, filename: str = "upload.csv") -> pd.DataFrame:
    """Parse uploaded CSV/TXT bytes for batch prediction."""
    from io import StringIO

    text = content.decode("utf-8", errors="ignore").strip()
    if not text:
        raise ValueError("Uploaded file is empty.")

    lines = text.splitlines()
    arff_skip = _find_arff_data_start(lines)
    if arff_skip is not None:
        raw_df = pd.read_csv(StringIO(text), header=None, skiprows=arff_skip)
        num_cols = raw_df.shape[1]
        if num_cols == 43:
            raw_df.columns = ALL_COLUMNS_WITH_DIFFICULTY
        elif num_cols == 42:
            raw_df.columns = ALL_COLUMNS_NO_DIFFICULTY
        elif num_cols == 41:
            raw_df.columns = FEATURE_COLUMNS
        else:
            raise ValueError(
                f"Expected 41, 42, or 43 columns in ARFF file '{filename}', found {num_cols}."
            )
        df = raw_df
    else:
        first_line = lines[0]
        has_header = _looks_like_header(first_line)

        if has_header:
            df = pd.read_csv(StringIO(text))
            df.columns = [str(c).strip().lower() for c in df.columns]
            if "class" in df.columns and LABEL_COLUMN not in df.columns:
                df = df.rename(columns={"class": LABEL_COLUMN})
        else:
            raw_df = pd.read_csv(StringIO(text), header=None)
            num_cols = raw_df.shape[1]
            if num_cols == 43:
                raw_df.columns = ALL_COLUMNS_WITH_DIFFICULTY
            elif num_cols == 42:
                raw_df.columns = ALL_COLUMNS_NO_DIFFICULTY
            elif num_cols == 41:
                raw_df.columns = FEATURE_COLUMNS
            else:
                raise ValueError(
                    f"Expected 41, 42, or 43 columns in '{filename}', found {num_cols}. "
                    "Include headers if uploading a subset of columns."
                )
            df = raw_df

    for col in FEATURE_COLUMNS:
        if col not in df.columns:
            df[col] = DEFAULT_FEATURE_VALUES[col]

    for col in CATEGORICAL_FEATURES:
        df[col] = (
            df[col]
            .fillna(DEFAULT_FEATURE_VALUES[col])
            .astype(str)
            .str.strip()
            .str.lower()
        )

    for col in NUMERIC_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df[col] = df[col].replace([np.inf, -np.inf], np.nan)
        df[col] = df[col].fillna(float(DEFAULT_FEATURE_VALUES[col]))

    if LABEL_COLUMN in df.columns:
        df[LABEL_COLUMN] = (
            df[LABEL_COLUMN]
            .astype(str)
            .str.strip()
            .str.lower()
            .str.rstrip(".")
            .str.strip("'\"")
        )
        df["attack_category"] = _map_label_to_category(df[LABEL_COLUMN])

    if DIFFICULTY_COLUMN in df.columns:
        df = df.drop(columns=[DIFFICULTY_COLUMN])

    return df


def load_train_test() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load NSL-KDD train and test datasets from data/raw/."""
    train_path = _find_existing_file(TRAIN_FILE_CANDIDATES)
    test_path = _find_existing_file(TEST_FILE_CANDIDATES)

    if train_path is None:
        raise FileNotFoundError(
            f"Could not find KDDTrain+.txt or KDDTrain+.csv in {RAW_DATA_DIR}.\n"
            "Download Kaggle dataset 'hassan06/nslkdd' and place the files in data/raw/."
        )

    print(f"Loading training data from: {train_path}")
    train_df = read_nsl_kdd_file(train_path, require_label=True)

    if test_path is not None:
        print(f"Loading test data from: {test_path}")
        test_df = read_nsl_kdd_file(test_path, require_label=True)
    else:
        from sklearn.model_selection import train_test_split

        print("KDDTest+ not found; using stratified 80/20 split of KDDTrain+.")
        train_df, test_df = train_test_split(
            train_df,
            test_size=0.2,
            random_state=42,
            stratify=train_df["attack_category"],
        )

    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)
