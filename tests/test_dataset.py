from pathlib import Path

import importlib.util
from importlib.machinery import SourceFileLoader

import numpy as np
import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "insurance.csv"

# Python's default source loader does not recognize the uppercase .PY suffix.
LOADER = SourceFileLoader("insurance_main", str(ROOT / "MAIN.PY"))
SPEC = importlib.util.spec_from_loader(LOADER.name, LOADER)
INSURANCE_MAIN = importlib.util.module_from_spec(SPEC)
LOADER.exec_module(INSURANCE_MAIN)
validate_dataset = INSURANCE_MAIN.validate_dataset

EXPECTED_COLUMNS = {
    "age",
    "sex",
    "bmi",
    "children",
    "smoker",
    "region",
    "charges",
}


@pytest.fixture
def valid_frame():
    return pd.DataFrame({
        "age": [19, 25, 31, 42, 54, 61, 22, 37, 48, 63],
        "sex": ["female", "male"] * 5,
        "bmi": [22.1, 27.5, 31.2, 24.8, 29.4, 33.0, 21.8, 26.3, 30.1, 28.7],
        "children": [0, 1, 2, 0, 3, 1, 0, 2, 1, 0],
        "smoker": ["no", "yes"] * 5,
        "region": ["southwest", "southeast", "northwest", "northeast", "southwest"] * 2,
        "charges": [1200, 2400, 3600, 4800, 6000, 7200, 1800, 3000, 4200, 5400],
    })


def test_insurance_dataset_exists_and_has_expected_schema():
    assert DATASET.is_file()
    frame = pd.read_csv(DATASET)

    assert not frame.empty
    assert set(frame.columns) == EXPECTED_COLUMNS


def test_repository_dataset_passes_model_input_validation():
    frame = pd.read_csv(DATASET)
    validated = validate_dataset(frame)

    assert len(validated) == len(frame)
    assert set(validated.columns) == EXPECTED_COLUMNS


def test_numeric_features_and_target_are_finite_and_in_range():
    frame = pd.read_csv(DATASET)
    numeric_columns = ["age", "bmi", "children", "charges"]

    assert frame[numeric_columns].notna().all().all()
    assert np.isfinite(frame[numeric_columns].to_numpy()).all()
    assert (frame["age"] > 0).all()
    assert (frame["bmi"] > 0).all()
    assert (frame["children"] >= 0).all()
    assert (frame["charges"] >= 0).all()


def test_categorical_values_match_preprocessing_categories():
    frame = pd.read_csv(DATASET)

    assert set(frame["sex"].dropna().unique()).issubset({"female", "male"})
    assert set(frame["smoker"].dropna().unique()).issubset({"no", "yes"})
    assert set(frame["region"].dropna().unique()).issubset(
        {"northeast", "northwest", "southeast", "southwest"}
    )


def test_validation_rejects_missing_and_unexpected_columns(valid_frame):
    with pytest.raises(ValueError, match="Invalid dataset columns"):
        validate_dataset(valid_frame.drop(columns=["charges"]))

    with pytest.raises(ValueError, match="Invalid dataset columns"):
        validate_dataset(valid_frame.assign(unused=1))


@pytest.mark.parametrize(
    ("column", "bad_value", "message"),
    [
        ("age", 0, "Age values"),
        ("bmi", -1, "BMI values"),
        ("children", -1, "Children values"),
        ("children", 1.5, "whole numbers"),
        ("charges", -0.01, "non-negative"),
        ("age", np.inf, "finite values"),
        ("bmi", np.nan, "valid, non-missing"),
    ],
)
def test_validation_rejects_invalid_numeric_values(valid_frame, column, bad_value, message):
    # Cast first so pandas accepts float/NaN/Infinity values in integer fixtures.
    valid_frame[column] = valid_frame[column].astype(float)
    valid_frame.loc[0, column] = bad_value
    with pytest.raises(ValueError, match=message):
        validate_dataset(valid_frame)


@pytest.mark.parametrize(
    ("column", "bad_value"),
    [
        ("sex", "unknown"),
        ("smoker", "sometimes"),
        ("region", "central"),
    ],
)
def test_validation_rejects_unknown_categories(valid_frame, column, bad_value):
    valid_frame.loc[0, column] = bad_value
    with pytest.raises(ValueError, match="Invalid values"):
        validate_dataset(valid_frame)


def test_validation_rejects_missing_categorical_values(valid_frame):
    valid_frame.loc[0, "region"] = None
    with pytest.raises(ValueError, match="contains missing values"):
        validate_dataset(valid_frame)


def test_validation_rejects_too_few_rows(valid_frame):
    with pytest.raises(ValueError, match="At least 10 valid rows"):
        validate_dataset(valid_frame.iloc[:9])
