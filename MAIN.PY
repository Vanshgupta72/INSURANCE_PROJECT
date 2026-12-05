from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_PATH = PROJECT_ROOT / "insurance.csv"

# Load the dataset from the repository directory rather than a machine-specific path.
df = pd.read_csv(DATASET_PATH, on_bad_lines="skip")

# Separate features and target.
X = df.drop(columns=["charges"])
y = df["charges"]

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.model_selection import cross_val_score
from sklearn.metrics import mean_absolute_error, r2_score
from xgboost import XGBRegressor

numeric_columns = ["age", "bmi", "children"]
one_hot_columns = ["region"]
ordinal_columns = ["sex", "smoker"]

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

ordinal_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OrdinalEncoder(categories=[["female", "male"], ["no", "yes"]])),
])

one_hot_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(drop="first", handle_unknown="ignore")),
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_columns),
    ("ordinal", ordinal_pipeline, ordinal_columns),
    ("one_hot", one_hot_pipeline, one_hot_columns),
])

pipeline = Pipeline([
    ("preprocessing", preprocessor),
    ("model", XGBRegressor(random_state=42)),
])

pipeline.fit(X_train, y_train)
predictions = pipeline.predict(X_test)

test_r2 = r2_score(y_test, predictions)
test_mae = mean_absolute_error(y_test, predictions)
cv_scores = cross_val_score(pipeline, X_train, y_train, cv=5, scoring="r2")

print(f"Holdout R2: {test_r2:.4f}")
print(f"Holdout MAE: {test_mae:.2f}")
print("Cross-validation R2 scores:", np.round(cv_scores, 4))
print(f"Mean cross-validation R2: {cv_scores.mean():.4f}")

# Optional quick visual check of actual vs predicted charges.
plt.figure(figsize=(7, 5))
plt.scatter(y_test, predictions, alpha=0.65)
minimum = min(float(y_test.min()), float(predictions.min()))
maximum = max(float(y_test.max()), float(predictions.max()))
plt.plot([minimum, maximum], [minimum, maximum], linestyle="--")
plt.xlabel("Actual insurance charges")
plt.ylabel("Predicted insurance charges")
plt.title("Actual vs Predicted Insurance Charges")
plt.tight_layout()
plt.show()
