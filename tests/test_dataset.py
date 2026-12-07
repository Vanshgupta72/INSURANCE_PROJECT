from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "insurance.csv"

EXPECTED_COLUMNS = {
    "age",
    "sex",
    "bmi",
    "children",
    "smoker",
    "region",
    "charges",
}


def test_insurance_dataset_exists_and_has_expected_schema():
    assert DATASET.is_file()
    frame = pd.read_csv(DATASET)

    assert not frame.empty
    assert set(frame.columns) == EXPECTED_COLUMNS


def test_numeric_features_and_target_are_valid():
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
