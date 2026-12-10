"""Train and evaluate the medical insurance charges regression model."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from xgboost import XGBRegressor


PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_PATH = PROJECT_ROOT / "insurance.csv"

EXPECTED_COLUMNS = {
    "age", "sex", "bmi", "children", "smoker", "region", "charges"
}
NUMERIC_COLUMNS = ["age", "bmi", "children", "charges"]
CATEGORICAL_VALUES = {
    "sex": {"female", "male"},
    "smoker": {"no", "yes"},
    "region": {"northeast", "northwest", "southeast", "southwest"},
}


def validate_dataset(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate the dataset contract and return a safe copy for modeling."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Dataset must be a pandas DataFrame.")
    if frame.empty:
        raise ValueError("Insurance dataset is empty.")

    missing = EXPECTED_COLUMNS - set(frame.columns)
    extra = set(frame.columns) - EXPECTED_COLUMNS
    if missing or extra:
        raise ValueError(
            f"Invalid dataset columns. Missing: {sorted(missing)}; "
            f"unexpected: {sorted(extra)}."
        )

    data = frame.copy()
    for column in NUMERIC_COLUMNS:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    if data[NUMERIC_COLUMNS].isna().any().any():
        raise ValueError("Numeric columns must contain valid, non-missing numbers.")
    if not np.isfinite(data[NUMERIC_COLUMNS].to_numpy(dtype=float)).all():
        raise ValueError("Numeric columns must contain only finite values.")

    if (data["age"] <= 0).any():
        raise ValueError("Age values must be greater than zero.")
    if (data["bmi"] <= 0).any():
        raise ValueError("BMI values must be greater than zero.")
    if (data["children"] < 0).any() or not np.equal(
        data["children"], np.floor(data["children"])
    ).all():
        raise ValueError("Children values must be non-negative whole numbers.")
    if (data["charges"] < 0).any():
        raise ValueError("Insurance charges must be non-negative.")

    for column, allowed in CATEGORICAL_VALUES.items():
        if data[column].isna().any():
            raise ValueError(f"Categorical column '{column}' contains missing values.")
        observed = set(data[column].unique())
        invalid = observed - allowed
        if invalid:
            raise ValueError(
                f"Invalid values in '{column}': {sorted(map(str, invalid))}."
            )

    if len(data) < 10:
        raise ValueError("At least 10 valid rows are required for the 5-fold workflow.")
    return data


def build_pipeline() -> Pipeline:
    """Build preprocessing and regression as one leakage-safe pipeline."""
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    ordinal_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OrdinalEncoder(
            categories=[["female", "male"], ["no", "yes"]]
        )),
    ])
    one_hot_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(drop="first", handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, ["age", "bmi", "children"]),
        ("ordinal", ordinal_pipeline, ["sex", "smoker"]),
        ("one_hot", one_hot_pipeline, ["region"]),
    ])
    return Pipeline([
        ("preprocessing", preprocessor),
        ("model", XGBRegressor(random_state=42)),
    ])


def train_and_evaluate(frame: pd.DataFrame) -> dict:
    """Validate data, fit the model, and return predictions and metrics."""
    data = validate_dataset(frame)
    features = data.drop(columns=["charges"])
    target = data["charges"]

    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=0.2, random_state=42
    )
    if len(x_train) < 5:
        raise ValueError("At least five training rows are required for cross-validation.")

    pipeline = build_pipeline()
    pipeline.fit(x_train, y_train)
    predictions = pipeline.predict(x_test)
    cv_scores = cross_val_score(
        pipeline, x_train, y_train, cv=5, scoring="r2"
    )
    if not np.isfinite(predictions).all() or not np.isfinite(cv_scores).all():
        raise ValueError("Model evaluation produced non-finite values.")

    return {
        "pipeline": pipeline,
        "y_test": y_test,
        "predictions": predictions,
        "r2": r2_score(y_test, predictions),
        "mae": mean_absolute_error(y_test, predictions),
        "cv_scores": cv_scores,
    }


def main() -> None:
    """Run the dataset-backed training and evaluation workflow."""
    frame = pd.read_csv(DATASET_PATH)
    results = train_and_evaluate(frame)

    print(f"Holdout R2: {results['r2']:.4f}")
    print(f"Holdout MAE: {results['mae']:.2f}")
    print("Cross-validation R2 scores:", np.round(results["cv_scores"], 4))
    print(f"Mean cross-validation R2: {results['cv_scores'].mean():.4f}")

    actual = results["y_test"]
    predicted = results["predictions"]
    plt.figure(figsize=(7, 5))
    plt.scatter(actual, predicted, alpha=0.65)
    minimum = min(float(actual.min()), float(predicted.min()))
    maximum = max(float(actual.max()), float(predicted.max()))
    plt.plot([minimum, maximum], [minimum, maximum], linestyle="--")
    plt.xlabel("Actual insurance charges")
    plt.ylabel("Predicted insurance charges")
    plt.title("Actual vs Predicted Insurance Charges")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
