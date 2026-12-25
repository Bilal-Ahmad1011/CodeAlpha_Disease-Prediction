"""Load and inspect the raw medical datasets."""

from pathlib import Path
from typing import Any

import pandas as pd


DATASET_FILES = {
    "heart_disease": "heart_disease.csv",
    "diabetes": "diabetes.csv",
    "breast_cancer": "breast_cancer.csv",
}

TARGET_COLUMNS = {
    "heart_disease": "num",
    "diabetes": "class",
    "breast_cancer": "target",
}


def _raw_data_directory(data_dir: str | Path | None = None) -> Path:
    """Return the raw-data folder, using the project's standard location by default."""
    if data_dir is not None:
        return Path(data_dir)
    return Path(__file__).resolve().parents[1] / "data" / "raw"


def load_dataset(
    dataset_name: str,
    data_dir: str | Path | None = None,
) -> pd.DataFrame:
    """Load one raw CSV by its project key without changing its values."""
    if dataset_name not in DATASET_FILES:
        choices = ", ".join(DATASET_FILES)
        raise ValueError(f"Unknown dataset {dataset_name!r}. Choose from: {choices}.")

    file_path = _raw_data_directory(data_dir) / DATASET_FILES[dataset_name]
    if not file_path.is_file():
        raise FileNotFoundError(f"Dataset file was not found: {file_path}")
    return pd.read_csv(file_path)


def inspect_dataset(
    dataset_name: str,
    data_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Return a compact schema, missing-value, target, and duplicate summary."""
    data = load_dataset(dataset_name, data_dir)
    target_column = TARGET_COLUMNS[dataset_name]
    if target_column not in data.columns:
        raise ValueError(
            f"{DATASET_FILES[dataset_name]} is missing target column "
            f"{target_column!r}."
        )

    return {
        "dataset_name": dataset_name,
        "rows": len(data),
        "columns": len(data.columns),
        "column_names": list(data.columns),
        "data_types": data.dtypes.astype(str).to_dict(),
        "missing_values": data.isna().sum().to_dict(),
        "target_column": target_column,
        "target_distribution": data[target_column]
        .value_counts(dropna=False)
        .to_dict(),
        "duplicate_rows": int(data.duplicated().sum()),
    }
