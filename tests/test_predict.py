"""Tests for saved-model loading and validated prediction inputs."""

import tempfile
import unittest

import numpy as np

from src.data_loader import TARGET_COLUMNS, load_dataset
from src.predict import (
    load_prediction_model,
    predict_disease,
    prepare_prediction_input,
)


class SavedPredictionTests(unittest.TestCase):
    def test_both_heart_sex_codes_are_accepted_as_numeric_inputs(self) -> None:
        model = load_prediction_model("heart_disease")
        raw = load_dataset("heart_disease")
        values = raw.drop(columns="num").iloc[0].to_dict()

        for sex_code in (0, 1):
            with self.subTest(sex_code=sex_code):
                values["sex"] = sex_code
                prepared = prepare_prediction_input(model, values)
                prediction = predict_disease(model, values)

                self.assertEqual(prepared.at[0, "sex"], sex_code)
                self.assertIn(prediction["label"], model.classes_)

    def test_saved_logistic_models_predict_all_three_dataset_schemas(self) -> None:
        for dataset_name, target_column in TARGET_COLUMNS.items():
            with self.subTest(dataset=dataset_name):
                model = load_prediction_model(dataset_name)
                raw = load_dataset(dataset_name)
                values = raw.drop(columns=[target_column]).iloc[0].to_dict()

                # Reverse mapping order deliberately; the model's training order must win.
                prediction = predict_disease(model, dict(reversed(list(values.items()))))
                prepared = prepare_prediction_input(model, values)

                self.assertEqual(list(prepared.columns), list(model.feature_names_in_))
                self.assertIn(prediction["label"], model.classes_)
                self.assertAlmostEqual(sum(prediction["probabilities"].values()), 1.0)

    def test_missing_and_unexpected_feature_names_are_rejected(self) -> None:
        model = load_prediction_model("diabetes")
        with self.assertRaisesRegex(ValueError, "feature mismatch"):
            prepare_prediction_input(model, {"preg": 1})
        with self.assertRaisesRegex(ValueError, "feature mismatch"):
            prepare_prediction_input(
                model,
                {**{name: 1 for name in model.feature_names_in_}, "unexpected": 2},
            )

    def test_non_finite_values_and_unseen_heart_categories_are_rejected(self) -> None:
        diabetes_model = load_prediction_model("diabetes")
        diabetes_values = {name: 1 for name in diabetes_model.feature_names_in_}
        diabetes_values["plas"] = np.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            prepare_prediction_input(diabetes_model, diabetes_values)

        heart_model = load_prediction_model("heart_disease")
        heart_values = {
            name: 1 for name in heart_model.feature_names_in_
        }
        heart_values["thal"] = 999
        with self.assertRaisesRegex(ValueError, "trained categories"):
            prepare_prediction_input(heart_model, heart_values)

    def test_missing_model_file_has_a_clear_error(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            with self.assertRaisesRegex(FileNotFoundError, "Train the models"):
                load_prediction_model("heart_disease", temporary_directory)


if __name__ == "__main__":
    unittest.main()
