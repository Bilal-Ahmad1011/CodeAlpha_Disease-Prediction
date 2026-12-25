"""Download and save the three real datasets used by this project."""

from pathlib import Path
from typing import Callable

import pandas as pd
from sklearn.datasets import fetch_openml, load_breast_cancer as sklearn_load_breast_cancer
from ucimlrepo import fetch_ucirepo


PROJECT_ROOT = Path(__file__).resolve().parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"


def download_heart_disease() -> pd.DataFrame:
    """Fetch UCI dataset 45 and binarize its original heart-disease target."""
    dataset = fetch_ucirepo(id=45)

    # Confirm the repository returned the requested dataset, not a substitute.
    if getattr(dataset.metadata, "uci_id", None) != 45:
        raise ValueError("UCI response did not identify itself as dataset ID 45.")

    features = dataset.data.features
    targets = dataset.data.targets
    target_column = "num"
    if features is None or targets is None or target_column not in targets.columns:
        raise ValueError("UCI dataset 45 is missing its expected features or 'num' target.")
    if len(features) != len(targets):
        raise ValueError("UCI feature and target row counts do not match.")
    if features.shape[1] != 13 or len(features) != 303:
        raise ValueError(
            "UCI dataset 45 did not have its expected 303 rows and 13 input features."
        )

    original_target = pd.to_numeric(targets[target_column], errors="raise")
    unexpected_labels = set(original_target.dropna().unique()) - {0, 1, 2, 3, 4}
    if unexpected_labels:
        raise ValueError(
            f"UCI heart target contains unexpected original labels: {unexpected_labels}"
        )

    # Keep missing target values missing; map the original 0 versus 1-4 labels.
    binary_target = original_target.gt(0).astype("Int64")
    binary_target = binary_target.where(original_target.notna())
    binary_target.name = target_column

    # Reset indexes together so feature and target rows remain paired by position.
    result = pd.concat(
        [
            features.reset_index(drop=True),
            binary_target.reset_index(drop=True),
        ],
        axis=1,
    )
    return result


def download_diabetes() -> tuple[pd.DataFrame, str]:
    """Fetch the verified Pima diabetes dataset (OpenML data ID 37, version 1)."""
    # Fetch by name and version; scikit-learn does not allow data_id and version together.
    dataset = fetch_openml(name="diabetes", version=1, as_frame=True)
    details = dataset.details

    # Check OpenML's returned metadata and schema before accepting the download.
    if (
        str(details.get("id")) != "37"
        or str(details.get("name", "")).lower() != "diabetes"
        or str(details.get("version")) != "1"
    ):
        raise ValueError(
            "OpenML response did not match diabetes dataset ID 37, version 1."
        )
    if dataset.frame is None or len(dataset.target_names) != 1:
        raise ValueError("OpenML diabetes dataset is missing its frame or single target.")

    target_column = str(dataset.target_names[0])
    result = dataset.frame.copy()
    expected_features = {
        "preg",
        "plas",
        "pres",
        "skin",
        "insu",
        "mass",
        "pedi",
        "age",
    }
    feature_columns = set(result.columns) - {target_column}
    if target_column not in result.columns or feature_columns != expected_features:
        raise ValueError(
            "OpenML diabetes schema did not contain the expected eight Pima "
            f"features and one target; got columns {list(result.columns)}."
        )
    if len(result) != 768:
        raise ValueError(
            f"OpenML diabetes dataset had {len(result)} rows; expected 768."
        )

    return result, target_column


def load_breast_cancer() -> tuple[pd.DataFrame, str]:
    """Load Scikit-learn's Wisconsin Diagnostic Breast Cancer dataset."""
    dataset = sklearn_load_breast_cancer(as_frame=True)
    if dataset.frame is None or dataset.target_names.tolist() != [
        "malignant",
        "benign",
    ]:
        raise ValueError("Scikit-learn breast cancer dataset labels were unexpected.")

    result = dataset.frame.copy()
    target_column = str(dataset.target.name)
    if target_column not in result.columns or len(dataset.feature_names) != 30:
        raise ValueError(
            "Scikit-learn breast cancer dataset did not contain 30 features and a target."
        )
    if len(result) != 569:
        raise ValueError(
            f"Scikit-learn breast cancer dataset had {len(result)} rows; expected 569."
        )

    return result, target_column


def display_dataset_summary(
    name: str,
    source: str,
    data: pd.DataFrame,
    target_column: str,
    target_labels: str | None = None,
) -> None:
    """Print a complete, beginner-friendly summary of a downloaded dataset."""
    print(f"\n{'=' * 78}\n{name}\nSource: {source}")
    print(f"Rows: {len(data)}")
    print(f"Columns: {len(data.columns)}")
    print(f"Column names: {list(data.columns)}")
    if target_labels:
        print(f"Target labels: {target_labels}")

    with pd.option_context("display.max_columns", None, "display.width", None):
        print("\nFirst five records:")
        print(data.head().to_string(index=False))

    print("\nMissing values by column:")
    print(data.isna().sum().to_string())
    print(f"\nTarget class distribution ({target_column}):")
    print(data[target_column].value_counts(dropna=False).sort_index().to_string())


def save_and_report(
    name: str,
    source: str,
    filename: str,
    target_column: str,
    download: Callable[[], pd.DataFrame],
    target_labels: str | None = None,
) -> None:
    """Download a dataset, save it as CSV, and display its summary."""
    data = download()
    output_path = RAW_DATA_DIR / filename
    data.to_csv(output_path, index=False)
    print(f"Saved CSV: {output_path}")
    display_dataset_summary(name, source, data, target_column, target_labels)


def save_diabetes_and_report() -> None:
    """Download, save, and summarize the OpenML diabetes dataset."""
    data, target_column = download_diabetes()
    output_path = RAW_DATA_DIR / "diabetes.csv"
    data.to_csv(output_path, index=False)
    print(f"Saved CSV: {output_path}")
    display_dataset_summary(
        "Pima Indians Diabetes Dataset",
        "OpenML dataset ID 37, version 1",
        data,
        target_column,
    )


def save_breast_cancer_and_report() -> None:
    """Load, save, and summarize Scikit-learn's breast cancer dataset."""
    data, target_column = load_breast_cancer()
    output_path = RAW_DATA_DIR / "breast_cancer.csv"
    data.to_csv(output_path, index=False)
    print(f"Saved CSV: {output_path}")
    display_dataset_summary(
        "Wisconsin Diagnostic Breast Cancer Dataset",
        "Scikit-learn load_breast_cancer",
        data,
        target_column,
        "0 = Malignant, 1 = Benign",
    )


def main() -> None:
    """Download all three datasets and report failures without substituting data."""
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    tasks: list[tuple[str, Callable[[], None]]] = [
        (
            "Cleveland Heart Disease Dataset",
            lambda: save_and_report(
                "Cleveland Heart Disease Dataset",
                "UCI Machine Learning Repository, dataset ID 45",
                "heart_disease.csv",
                "num",
                download_heart_disease,
                "0 = No heart disease, 1 = Heart disease present "
                "(original target greater than 0)",
            ),
        ),
        ("Pima Indians Diabetes Dataset", save_diabetes_and_report),
        ("Wisconsin Diagnostic Breast Cancer Dataset", save_breast_cancer_and_report),
    ]

    failures: list[str] = []
    for name, task in tasks:
        try:
            task()
        except Exception as error:
            message = f"{name}: {type(error).__name__}: {error}"
            failures.append(message)
            print(f"\nERROR - {message}")
            print(
                "Check your internet connection and installed requirements, then "
                "run the command again. No alternative dataset was substituted."
            )

    if failures:
        raise SystemExit(
            f"\n{len(failures)} dataset download(s) failed. See the actual errors above."
        )
    print("\nAll three datasets downloaded and saved successfully.")


if __name__ == "__main__":
    main()
