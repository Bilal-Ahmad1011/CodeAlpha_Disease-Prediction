"""Train, compare, and persist disease classification pipelines."""

import argparse
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from src.data_loader import DATASET_FILES, load_dataset
from src.evaluate import evaluate_classifier
from src.preprocessing import build_preprocessor, split_features_target


RANDOM_STATE = 42
TEST_SIZE = 0.2
POSITIVE_LABELS = {
    "heart_disease": 1,
    "diabetes": "tested_positive",
    "breast_cancer": 0,
}


def _classification_models() -> dict[str, Any]:
    """Create fresh deterministic estimators for each independent training run."""
    return {
        "logistic_regression": LogisticRegression(
            max_iter=2000,
            random_state=RANDOM_STATE,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            random_state=RANDOM_STATE,
        ),
        "svm": SVC(),
    }


def _make_pipeline(dataset_name: str, classifier: Any) -> Pipeline:
    """Pair a not-yet-fitted preprocessor with one classifier."""
    return Pipeline(
        [
            ("preprocessor", build_preprocessor(dataset_name)),
            ("classifier", classifier),
        ]
    )


def _scoring(positive_label: Any) -> dict[str, Any]:
    """Return CV scoring metrics using the disease-positive target class."""
    from sklearn.metrics import make_scorer, precision_score, recall_score, f1_score

    return {
        "accuracy": "accuracy",
        "precision": make_scorer(
            precision_score,
            pos_label=positive_label,
            zero_division=0,
        ),
        "recall": make_scorer(
            recall_score,
            pos_label=positive_label,
            zero_division=0,
        ),
        "f1": make_scorer(f1_score, pos_label=positive_label, zero_division=0),
    }


def train_models(
    dataset_name: str,
    data: pd.DataFrame,
    model_dir: str | Path | None = None,
    cv_splits: int = 5,
) -> dict[str, Any]:
    """Train and evaluate every candidate for one dataset, saving fitted pipelines."""
    if dataset_name not in DATASET_FILES:
        choices = ", ".join(DATASET_FILES)
        raise ValueError(f"Unknown dataset {dataset_name!r}. Choose from: {choices}.")
    if cv_splits < 2:
        raise ValueError("Cross-validation requires at least two splits.")

    features, target = split_features_target(data, dataset_name)
    if target.isna().any():
        raise ValueError("Target values cannot be missing during model training.")
    class_counts = target.value_counts()
    if len(class_counts) != 2:
        raise ValueError(
            f"Expected a binary target for {dataset_name}; "
            f"found {class_counts.to_dict()}."
        )
    if class_counts.min() < cv_splits:
        raise ValueError(
            f"Each class needs at least {cv_splits} rows for stratified "
            "cross-validation."
        )

    positive_label = POSITIVE_LABELS[dataset_name]
    if positive_label not in set(target.unique()):
        raise ValueError(
            f"Expected positive label {positive_label!r} for {dataset_name}."
        )

    # Split before any preprocessing fit; the test partition stays untouched until evaluation.
    X_train, X_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=target,
    )
    cv = StratifiedKFold(
        n_splits=cv_splits,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    artifacts_dir = (
        Path(model_dir)
        if model_dir is not None
        else Path(__file__).resolve().parents[1] / "models"
    )
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    trained_models: dict[str, Pipeline] = {}
    cv_results: dict[str, dict[str, float]] = {}
    test_results: dict[str, dict[str, Any]] = {}
    artifact_paths: dict[str, Path] = {}

    for model_name, classifier in _classification_models().items():
        candidate = _make_pipeline(dataset_name, classifier)
        scores = cross_validate(
            candidate,
            X_train,
            y_train,
            cv=cv,
            scoring=_scoring(positive_label),
            return_train_score=False,
            error_score="raise",
        )
        cv_results[model_name] = {
            metric: float(np.mean(scores[f"test_{metric}"]))
            for metric in ("accuracy", "precision", "recall", "f1")
        }

        # Refit the complete preprocessing+estimator pipeline on training data only.
        fitted_model = _make_pipeline(dataset_name, classifier)
        fitted_model.fit(X_train, y_train)
        trained_models[model_name] = fitted_model
        artifact_path = artifacts_dir / f"{dataset_name}_{model_name}.joblib"
        joblib.dump(fitted_model, artifact_path)
        artifact_paths[model_name] = artifact_path

    # Select only from training-fold CV F1 scores; held-out metrics never affect selection.
    best_model_name = max(
        cv_results,
        key=lambda name: cv_results[name]["f1"],
    )
    for model_name, model in trained_models.items():
        test_results[model_name] = evaluate_classifier(
            model,
            X_test,
            y_test,
            positive_label,
        )

    return {
        "dataset_name": dataset_name,
        "positive_label": positive_label,
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "cv_splits": cv_splits,
        "models": trained_models,
        "cv_metrics": cv_results,
        "test_metrics": test_results,
        "best_model_name": best_model_name,
        "best_model": trained_models[best_model_name],
        "artifact_paths": artifact_paths,
    }


def train_dataset(
    dataset_name: str,
    data_dir: str | Path | None = None,
    model_dir: str | Path | None = None,
    cv_splits: int = 5,
) -> dict[str, Any]:
    """Load and train all candidate models for just one disease dataset."""
    return train_models(
        dataset_name,
        load_dataset(dataset_name, data_dir),
        model_dir=model_dir,
        cv_splits=cv_splits,
    )


def print_results(results: dict[str, Any]) -> None:
    """Print cross-validation selection scores and held-out test metrics."""
    print(
        f"\n{results['dataset_name']} ({results['train_rows']} train / "
        f"{results['test_rows']} test rows)"
    )
    print(f"Selected by training CV F1: {results['best_model_name']}")
    print("Model                 CV F1   Accuracy  Precision  Recall   F1")
    for model_name, test in results["test_metrics"].items():
        cv_f1 = results["cv_metrics"][model_name]["f1"]
        print(
            f"{model_name:21} {cv_f1:.3f}   {test['accuracy']:.3f}     "
            f"{test['precision']:.3f}      {test['recall']:.3f}    {test['f1']:.3f}"
        )
        print(
            f"  Confusion matrix (labels {test['confusion_matrix_labels']}): "
            f"{test['confusion_matrix']}"
        )
        print(f"  Saved: {results['artifact_paths'][model_name]}")


def main() -> None:
    """Train selected datasets, or all three when no dataset is specified."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "datasets",
        nargs="*",
        choices=tuple(DATASET_FILES),
        help="Dataset keys to train (default: all three).",
    )
    arguments = parser.parse_args()
    dataset_names = arguments.datasets or list(DATASET_FILES)

    for dataset_name in dataset_names:
        print_results(train_dataset(dataset_name))


if __name__ == "__main__":
    main()
