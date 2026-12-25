"""Build reusable preprocessing pipelines for the medical datasets."""

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.data_loader import TARGET_COLUMNS


HEART_NUMERICAL_FEATURES = (
    "age",
    "trestbps",
    "chol",
    "thalach",
    "oldpeak",
)
HEART_CATEGORICAL_FEATURES = (
    "sex",
    "cp",
    "fbs",
    "restecg",
    "exang",
    "slope",
    "ca",
    "thal",
)

# The downloaded OpenML file uses abbreviated names:
# plas=Glucose, pres=BloodPressure, skin=SkinThickness,
# insu=Insulin, and mass=BMI.
DIABETES_ZERO_IS_MISSING_FEATURES = ("plas", "pres", "skin", "insu", "mass")
DIABETES_OTHER_NUMERICAL_FEATURES = ("preg", "pedi", "age")
BREAST_CANCER_FEATURE_COUNT = 30


def _expected_feature_columns(dataset_name: str) -> set[str] | None:
    """Return a fixed feature schema where the dataset has one."""
    if dataset_name == "heart_disease":
        return set(HEART_NUMERICAL_FEATURES + HEART_CATEGORICAL_FEATURES)
    if dataset_name == "diabetes":
        return set(
            DIABETES_ZERO_IS_MISSING_FEATURES
            + DIABETES_OTHER_NUMERICAL_FEATURES
        )
    if dataset_name == "breast_cancer":
        return None
    choices = ", ".join(TARGET_COLUMNS)
    raise ValueError(f"Unknown dataset {dataset_name!r}. Choose from: {choices}.")


def _validate_feature_frame(dataset_name: str, features: pd.DataFrame) -> None:
    """Reject target leakage and incompatible feature schemas early."""
    if not isinstance(features, pd.DataFrame):
        raise TypeError("Features must be a pandas DataFrame with named columns.")
    if features.columns.has_duplicates:
        raise ValueError("Feature column names must be unique.")

    expected_columns = _expected_feature_columns(dataset_name)
    if expected_columns is not None and set(features.columns) != expected_columns:
        missing = sorted(expected_columns - set(features.columns))
        unexpected = sorted(set(features.columns) - expected_columns)
        raise ValueError(
            f"Unexpected {dataset_name} feature schema; missing={missing}, "
            f"unexpected={unexpected}."
        )
    if dataset_name == "breast_cancer" and len(features.columns) != BREAST_CANCER_FEATURE_COUNT:
        raise ValueError(
            f"Breast cancer input must have {BREAST_CANCER_FEATURE_COUNT} "
            f"features; got {len(features.columns)}."
        )

    non_numeric = [
        column
        for column in features.columns
        if not is_numeric_dtype(features[column].dtype)
    ]
    if non_numeric:
        raise TypeError(f"Expected numerical input features; got {non_numeric}.")


def split_features_target(
    data: pd.DataFrame,
    dataset_name: str,
) -> tuple[pd.DataFrame, pd.Series]:
    """Separate and validate features and target while preserving target labels."""
    if not isinstance(data, pd.DataFrame):
        raise TypeError("Dataset must be a pandas DataFrame.")
    if data.columns.has_duplicates:
        raise ValueError("Dataset column names must be unique.")
    if dataset_name not in TARGET_COLUMNS:
        choices = ", ".join(TARGET_COLUMNS)
        raise ValueError(f"Unknown dataset {dataset_name!r}. Choose from: {choices}.")

    target_column = TARGET_COLUMNS[dataset_name]
    if target_column not in data.columns:
        raise ValueError(f"Dataset is missing target column {target_column!r}.")

    features = data.drop(columns=[target_column]).copy()
    target = data[target_column].copy()
    _validate_feature_frame(dataset_name, features)

    if dataset_name == "breast_cancer":
        unexpected_labels = set(target.dropna().unique()) - {0, 1}
        if unexpected_labels:
            raise ValueError(
                "Breast cancer target labels must be 0 (malignant) or 1 (benign); "
                f"got {unexpected_labels}."
            )
    return features, target


def _clinical_zero_values_to_missing(features: pd.DataFrame) -> pd.DataFrame:
    """Mark clinical zero sentinels as missing in selected diabetes inputs."""
    return features.mask(features.eq(0))


def _scaled_numeric_pipeline() -> Pipeline:
    """Create median-imputation and standard-scaling steps for numeric inputs."""
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )


def build_preprocessor(dataset_name: str) -> ColumnTransformer:
    """Build an unfitted transformer for the selected dataset."""
    _expected_feature_columns(dataset_name)  # Validate the dataset key.

    if dataset_name == "heart_disease":
        categorical_pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore")),
            ]
        )
        return ColumnTransformer(
            [
                (
                    "numerical",
                    _scaled_numeric_pipeline(),
                    list(HEART_NUMERICAL_FEATURES),
                ),
                (
                    "categorical",
                    categorical_pipeline,
                    list(HEART_CATEGORICAL_FEATURES),
                ),
            ],
            remainder="drop",
        )

    if dataset_name == "diabetes":
        clinical_pipeline = Pipeline(
            [
                (
                    "zero_to_missing",
                    FunctionTransformer(
                        _clinical_zero_values_to_missing,
                        feature_names_out="one-to-one",
                    ),
                ),
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        return ColumnTransformer(
            [
                (
                    "clinical_numeric",
                    clinical_pipeline,
                    list(DIABETES_ZERO_IS_MISSING_FEATURES),
                ),
                (
                    "other_numeric",
                    _scaled_numeric_pipeline(),
                    list(DIABETES_OTHER_NUMERICAL_FEATURES),
                ),
            ],
            remainder="drop",
        )

    numeric_pipeline = _scaled_numeric_pipeline()
    return ColumnTransformer(
        [
            (
                "numerical",
                numeric_pipeline,
                make_column_selector(dtype_include=np.number),
            )
        ],
        remainder="drop",
    )


def build_preprocessing_pipeline(dataset_name: str) -> Pipeline:
    """Return an unfitted pipeline; fit it only with the training feature split."""
    return Pipeline([("preprocessor", build_preprocessor(dataset_name))])


def fit_preprocessor(dataset_name: str, X_train: pd.DataFrame) -> Pipeline:
    """Fit preprocessing statistics on training features only."""
    _validate_feature_frame(dataset_name, X_train)
    pipeline = build_preprocessing_pipeline(dataset_name)
    return pipeline.fit(X_train)
