"""Unit tests for model training, persistence, and evaluation."""

import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.evaluate import evaluate_predictions
from src.preprocessing import (
    DIABETES_OTHER_NUMERICAL_FEATURES,
    DIABETES_ZERO_IS_MISSING_FEATURES,
    HEART_CATEGORICAL_FEATURES,
    HEART_NUMERICAL_FEATURES,
)
from src.train import train_models


def _sample_frame(dataset_name: str, rows: int = 60) -> pd.DataFrame:
    """Make deterministic, schema-valid training rows for isolated unit tests."""
    rng = np.random.default_rng(42)
    labels = np.tile([0, 1], rows // 2)

    if dataset_name == "heart_disease":
        data: dict[str, object] = {
            column: rng.normal(100, 15, rows)
            for column in HEART_NUMERICAL_FEATURES
        }
        category_sizes = {
            "sex": 2,
            "cp": 4,
            "fbs": 2,
            "restecg": 3,
            "exang": 2,
            "slope": 3,
            "ca": 4,
            "thal": 4,
        }
        data.update(
            {
                column: rng.integers(0, category_sizes[column], rows)
                for column in HEART_CATEGORICAL_FEATURES
            }
        )
        data["num"] = labels
        return pd.DataFrame(data)

    if dataset_name == "diabetes":
        data = {
            column: rng.integers(1, 200, rows)
            for column in DIABETES_ZERO_IS_MISSING_FEATURES
        }
        data.update(
            {
                "preg": rng.integers(0, 10, rows),
                "pedi": rng.random(rows),
                "age": rng.integers(18, 75, rows),
                "class": np.where(labels == 1, "tested_positive", "tested_negative"),
            }
        )
        return pd.DataFrame(data)

    if dataset_name == "breast_cancer":
        feature_data = rng.normal(size=(rows, 30))
        data = pd.DataFrame(
            feature_data,
            columns=[f"feature_{index}" for index in range(30)],
        )
        data["target"] = labels
        return data

    raise ValueError(f"Unknown test dataset {dataset_name}.")


class ModelEvaluationTests(unittest.TestCase):
    def test_metrics_and_confusion_matrix_use_positive_label(self) -> None:
        metrics = evaluate_predictions(
            y_true=[0, 0, 1, 1],
            y_pred=[0, 1, 1, 0],
            positive_label=1,
        )

        self.assertEqual(metrics["accuracy"], 0.5)
        self.assertEqual(metrics["precision"], 0.5)
        self.assertEqual(metrics["recall"], 0.5)
        self.assertEqual(metrics["f1"], 0.5)
        self.assertEqual(metrics["confusion_matrix"], [[1, 1], [1, 1]])
        self.assertEqual(metrics["confusion_matrix_labels"], [0, 1])

    def test_mismatched_target_lengths_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_predictions([0, 1], [1], positive_label=1)


class ModelTrainingTests(unittest.TestCase):
    def test_train_all_candidates_and_save_fitted_pipelines_per_dataset(self) -> None:
        for dataset_name in (
            "heart_disease",
            "diabetes",
            "breast_cancer",
        ):
            with self.subTest(dataset=dataset_name):
                with tempfile.TemporaryDirectory() as temporary_directory:
                    results = train_models(
                        dataset_name,
                        _sample_frame(dataset_name),
                        model_dir=temporary_directory,
                        cv_splits=3,
                    )

                    self.assertEqual(
                        set(results["models"]),
                        {"logistic_regression", "random_forest", "svm"},
                    )
                    self.assertEqual(results["train_rows"], 48)
                    self.assertEqual(results["test_rows"], 12)
                    self.assertEqual(
                        results["best_model_name"],
                        max(
                            results["cv_metrics"],
                            key=lambda name: results["cv_metrics"][name]["f1"],
                        ),
                    )
                    self.assertEqual(
                        set(results["test_metrics"]),
                        set(results["models"]),
                    )

                    for model_name, artifact_path in results["artifact_paths"].items():
                        self.assertTrue(Path(artifact_path).is_file())
                        loaded_model = joblib.load(artifact_path)
                        self.assertEqual(
                            len(loaded_model.predict(_sample_frame(dataset_name).drop(
                                columns={"heart_disease": "num", "diabetes": "class",
                                         "breast_cancer": "target"}[dataset_name]
                            ).iloc[:2])),
                            2,
                        )
                        self.assertIn(
                            "confusion_matrix",
                            results["test_metrics"][model_name],
                        )


if __name__ == "__main__":
    unittest.main()
