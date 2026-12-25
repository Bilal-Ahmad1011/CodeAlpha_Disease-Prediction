"""Load saved classifiers and validate prediction inputs."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.data_loader import DATASET_FILES


MODEL_FILENAME_TEMPLATE = "{}_logistic_regression.joblib"


def load_prediction_model(
    dataset_name: str,
    model_dir: str | Path | None = None,
) -> Pipeline:
    """Load the selected saved pipeline without fitting or modifying it."""
    if dataset_name not in DATASET_FILES:
        choices = ", ".join(DATASET_FILES)
        raise ValueError(f"Unknown dataset {dataset_name!r}. Choose from: {choices}.")

    directory = (
        Path(model_dir)
        if model_dir is not None
        else Path(__file__).resolve().parents[1] / "models"
    )
    model_path = directory / MODEL_FILENAME_TEMPLATE.format(dataset_name)
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Saved Logistic Regression model was not found: {model_path}. "
            "Train the models before launching the application."
        )

    model = joblib.load(model_path)
    if not isinstance(model, Pipeline) or not hasattr(model, "feature_names_in_"):
        raise ValueError(f"Model file is not a feature-aware sklearn pipeline: {model_path}")
    return model


def prepare_prediction_input(
    model: Pipeline,
    values: Mapping[str, Any],
) -> pd.DataFrame:
    """Validate values and arrange one input row in the model's training order."""
    if not isinstance(values, Mapping):
        raise TypeError("Prediction input must be a mapping of feature names to values.")

    expected_features = list(model.feature_names_in_)
    supplied_features = set(values)
    expected_set = set(expected_features)
    missing = expected_set - supplied_features
    unexpected = supplied_features - expected_set
    if missing or unexpected:
        raise ValueError(
            f"Input feature mismatch; missing={sorted(missing)}, "
            f"unexpected={sorted(unexpected)}."
        )

    try:
        row = pd.DataFrame(
            [{feature: values[feature] for feature in expected_features}],
            columns=expected_features,
        ).apply(pd.to_numeric, errors="raise")
    except (TypeError, ValueError) as error:
        raise ValueError("Every input feature must have a numeric value.") from error

    if not np.isfinite(row.to_numpy(dtype=float)).all():
        raise ValueError("Input values must all be finite numbers.")

    # Heart inputs are categorical in the fitted transformer; reject unsupported codes.
    try:
        encoder = (
            model.named_steps["preprocessor"]
            .named_transformers_["categorical"]
            .named_steps["encoder"]
        )
    except (AttributeError, KeyError):
        encoder = None
    if encoder is not None:
        categorical_features = model.named_steps["preprocessor"].transformers_[1][2]
        for feature, categories in zip(categorical_features, encoder.categories_):
            if row.iloc[0][feature] not in categories:
                supported = [float(category) for category in categories]
                raise ValueError(
                    f"{feature} must be one of the model's trained categories: "
                    f"{supported}."
                )
    return row


def predict_disease(
    model: Pipeline,
    values: Mapping[str, Any],
) -> dict[str, Any]:
    """Return one prediction and the saved classifier's class probabilities."""
    model_input = prepare_prediction_input(model, values)
    prediction = model.predict(model_input)[0]
    class_probabilities: dict[str, float] = {}
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(model_input)[0]
        class_probabilities = {
            str(label): float(probability)
            for label, probability in zip(model.classes_, probabilities)
        }

    return {
        "label": prediction.item() if hasattr(prediction, "item") else prediction,
        "probabilities": class_probabilities,
    }
