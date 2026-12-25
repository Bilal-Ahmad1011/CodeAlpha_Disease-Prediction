"""Classification metrics for disease prediction models."""

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def evaluate_predictions(
    y_true: Any,
    y_pred: Any,
    positive_label: Any,
) -> dict[str, Any]:
    """Return binary classification metrics with a stable confusion-matrix order."""
    true_labels = np.asarray(y_true)
    predicted_labels = np.asarray(y_pred)
    if true_labels.ndim != 1 or predicted_labels.ndim != 1:
        raise ValueError("Targets and predictions must be one-dimensional.")
    if len(true_labels) != len(predicted_labels):
        raise ValueError("Targets and predictions must have the same number of rows.")

    labels = list(dict.fromkeys(true_labels.tolist()))
    if len(labels) != 2:
        raise ValueError(f"Expected two target classes; found {labels}.")
    if positive_label not in labels:
        raise ValueError(f"Positive label {positive_label!r} is not present in y_true.")
    unexpected_predictions = set(predicted_labels.tolist()) - set(labels)
    if unexpected_predictions:
        raise ValueError(
            f"Predictions contain labels not present in y_true: {unexpected_predictions}."
        )

    negative_label = next(label for label in labels if label != positive_label)
    matrix_labels = [negative_label, positive_label]
    return {
        "accuracy": float(accuracy_score(true_labels, predicted_labels)),
        "precision": float(
            precision_score(
                true_labels,
                predicted_labels,
                pos_label=positive_label,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                true_labels,
                predicted_labels,
                pos_label=positive_label,
                zero_division=0,
            )
        ),
        "f1": float(
            f1_score(
                true_labels,
                predicted_labels,
                pos_label=positive_label,
                zero_division=0,
            )
        ),
        "confusion_matrix": confusion_matrix(
            true_labels,
            predicted_labels,
            labels=matrix_labels,
        ).tolist(),
        "confusion_matrix_labels": matrix_labels,
    }


def evaluate_classifier(
    estimator: Any,
    X_test: Any,
    y_test: Any,
    positive_label: Any,
) -> dict[str, Any]:
    """Predict the held-out set and return its classification metrics."""
    return evaluate_predictions(y_test, estimator.predict(X_test), positive_label)
