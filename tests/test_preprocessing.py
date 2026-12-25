"""Basic tests for dataset loading and preprocessing behavior."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer

from src.data_loader import inspect_dataset, load_dataset
from src.preprocessing import (
    DIABETES_ZERO_IS_MISSING_FEATURES,
    fit_preprocessor,
    split_features_target,
)


def heart_features() -> pd.DataFrame:
    """Create a small feature frame with the Cleveland dataset schema."""
    return pd.DataFrame(
        {
            "age": [10, 20, 30, 40],
            "sex": [0, 1, 0, 1],
            "cp": [1, 2, 1, 2],
            "trestbps": [100, 120, np.nan, 140],
            "chol": [200, 220, 240, 260],
            "fbs": [0, 0, 1, 0],
            "restecg": [0, 1, 0, 1],
            "thalach": [100, 110, 120, 130],
            "exang": [0, 1, 0, 1],
            "oldpeak": [0.0, 1.0, 0.5, 1.5],
            "slope": [1, 2, 1, 2],
            "ca": [0.0, np.nan, 0.0, 1.0],
            "thal": [3.0, 6.0, 3.0, 6.0],
        }
    )


def diabetes_features() -> pd.DataFrame:
    """Create test inputs using the original OpenML column names."""
    return pd.DataFrame(
        {
            "preg": [0, 1, 2, 3],
            "plas": [0, 100, 120, 140],
            "pres": [0, 60, 70, 80],
            "skin": [0, 20, 25, 30],
            "insu": [0, 100, 200, 300],
            "mass": [0.0, 25.0, 30.0, 35.0],
            "pedi": [0.0, 0.2, 0.4, 0.6],
            "age": [20, 30, 40, 50],
        }
    )


class DataLoaderTests(unittest.TestCase):
    def test_load_and_inspect_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            data = pd.DataFrame(
                {
                    "age": [50, 50, 60, 70],
                    "num": [0, 0, 1, 1],
                    "feature": [1.0, 1.0, 2.0, np.nan],
                }
            )
            data.to_csv(Path(temporary_directory) / "heart_disease.csv", index=False)

            loaded = load_dataset("heart_disease", temporary_directory)
            summary = inspect_dataset("heart_disease", temporary_directory)

        pd.testing.assert_frame_equal(loaded, data)
        self.assertEqual(summary["target_column"], "num")
        self.assertEqual(summary["target_distribution"], {0: 2, 1: 2})
        self.assertEqual(summary["missing_values"]["feature"], 1)
        self.assertEqual(summary["duplicate_rows"], 1)

    def test_unknown_dataset_name_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            load_dataset("unknown")


class PreprocessingTests(unittest.TestCase):
    def test_heart_imputes_encodes_scales_and_fits_only_training_rows(self) -> None:
        training_features = heart_features()
        pipeline = fit_preprocessor("heart_disease", training_features)
        preprocessor = pipeline.named_steps["preprocessor"]
        numerical_pipeline = preprocessor.named_transformers_["numerical"]
        categorical_pipeline = preprocessor.named_transformers_["categorical"]

        np.testing.assert_allclose(
            numerical_pipeline.named_steps["imputer"].statistics_,
            [25.0, 120.0, 230.0, 115.0, 0.75],
        )
        self.assertEqual(
            categorical_pipeline.named_steps["imputer"].statistics_[6],
            0.0,
        )
        self.assertEqual(numerical_pipeline.named_steps["scaler"].mean_[0], 25.0)

        unseen_category = training_features.iloc[[0]].copy()
        unseen_category.loc[:, "sex"] = 9
        transformed = pipeline.transform(unseen_category)
        self.assertEqual(transformed.shape[0], 1)
        self.assertEqual(
            transformed.shape[1],
            len(preprocessor.get_feature_names_out()),
        )

    def test_diabetes_only_clinical_zero_values_are_imputed(self) -> None:
        training_features = diabetes_features()
        pipeline = fit_preprocessor("diabetes", training_features)
        preprocessor = pipeline.named_steps["preprocessor"]
        clinical_pipeline = preprocessor.named_transformers_["clinical_numeric"]
        other_pipeline = preprocessor.named_transformers_["other_numeric"]

        np.testing.assert_allclose(
            clinical_pipeline.named_steps["imputer"].statistics_,
            [120.0, 70.0, 25.0, 200.0, 30.0],
        )
        np.testing.assert_allclose(
            other_pipeline.named_steps["imputer"].statistics_,
            [1.5, 0.3, 35.0],
        )
        transformed = pipeline.transform(training_features)
        self.assertTrue(np.isfinite(transformed).all())

        # Pregnancies and pedigree-function zeros remain lower than positive values.
        self.assertLess(transformed[0, 5], transformed[1, 5])
        self.assertLess(transformed[0, 6], transformed[1, 6])
        self.assertEqual(
            set(DIABETES_ZERO_IS_MISSING_FEATURES),
            {"plas", "pres", "skin", "insu", "mass"},
        )

    def test_target_is_separated_without_changing_labels(self) -> None:
        data = diabetes_features()
        data["class"] = ["tested_negative", "tested_positive", "tested_negative", "tested_positive"]

        features, target = split_features_target(data, "diabetes")

        self.assertNotIn("class", features.columns)
        self.assertEqual(target.tolist(), data["class"].tolist())
        self.assertEqual(len(features.columns), 8)

    def test_breast_cancer_keeps_all_features_and_original_target_labels(self) -> None:
        source = load_breast_cancer(as_frame=True)
        data = source.frame
        features, target = split_features_target(data, "breast_cancer")
        pipeline = fit_preprocessor("breast_cancer", features.iloc[:400])
        transformed = pipeline.transform(features.iloc[400:])

        self.assertEqual(source.target_names.tolist(), ["malignant", "benign"])
        self.assertEqual(features.shape[1], 30)
        self.assertEqual(target.tolist(), data["target"].tolist())
        self.assertEqual(set(target.unique()), {0, 1})
        self.assertEqual(transformed.shape, (169, 30))
        np.testing.assert_allclose(
            pipeline.transform(features.iloc[:400]).mean(axis=0),
            np.zeros(30),
            atol=1e-10,
        )


if __name__ == "__main__":
    unittest.main()
