# Medical Insurance Cost Prediction — XGBoost

[![CI](https://github.com/Vanshgupta72/INSURANCE_PROJECT/actions/workflows/python-ci.yml/badge.svg)](https://github.com/Vanshgupta72/INSURANCE_PROJECT/actions/workflows/python-ci.yml)

An educational regression project that estimates medical insurance charges from demographic and policy-related features in the supplied CSV dataset.

## What the current script does

- Loads the complete `insurance.csv` dataset from the repository directory. Malformed CSV rows raise an error rather than being silently skipped.
- Separates the `charges` target from the input features.
- Creates a reproducible 80/20 train/test split.
- Applies numerical imputation and scaling.
- Applies ordinal encoding to `sex` and `smoker`, and one-hot encoding to `region`.
- Fits an XGBoost regressor inside a scikit-learn Pipeline.
- Prints holdout R², holdout MAE, and five-fold cross-validation R².
- Displays an actual-versus-predicted scatter plot.

Preprocessing is fitted inside the pipeline so each cross-validation fold fits its own transformations on that fold's training data.

## Modeling workflow

```mermaid
flowchart TD
    A[Insurance CSV] --> B[Validate columns and values]
    B --> C[Separate charges target]
    C --> D[Reproducible train / test split]
    D --> E[Column-specific preprocessing]
    E --> F[XGBoost regression pipeline]
    F --> G[Holdout R2 and MAE]
    F --> H[Five-fold cross-validation R2]
    F --> I[Actual vs predicted visualization]
```

The target is the supplied dataset's insurance charges. Results are dataset-specific and should not be interpreted as individual medical or insurance advice.

## Dataset

The repository includes `insurance.csv`. The expected fields are:

| Column | Role |
|---|---|
| `age` | Input feature |
| `sex` | Input feature |
| `bmi` | Input feature |
| `children` | Input feature |
| `smoker` | Input feature |
| `region` | Input feature |
| `charges` | Regression target |

Before redistributing the dataset, verify and retain its original source and license.

## Setup

Python 3.10+ is recommended.

**Windows PowerShell**

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run

From the repository root:

```bash
python MAIN.PY
```

The script prints evaluation metrics and opens an actual-versus-predicted plot. The dataset path is resolved relative to `MAIN.PY`, so the command does not depend on a particular Windows folder structure.

## Tests

Install the project dependencies and pytest, then run:

```bash
python -m pip install pytest
python -m pytest -q
```

The dataset tests check the expected schema, numeric data validity, and categorical values used by preprocessing. GitHub Actions also runs the full dataset-backed training script.

## Evaluation notes

Metrics are calculated at runtime on the included dataset and depend on the current package versions and data. This README does not claim a fixed benchmark score. Record the output from your own run before quoting a result.

## Technology stack

Python, Pandas, NumPy, Matplotlib, scikit-learn, and XGBoost.

## Limitations and responsible use

- This is an educational regression prototype, not an insurer pricing tool or financial/medical advice.
- Dataset correlations do not establish causation.
- The dataset may not represent current populations, pricing policies, or local insurance markets.
- Do not use the model to determine an individual's eligibility, premiums, or access to care.
- Do not publish private customer records or data without a verified redistribution license.

## Maintainer

[Vansh Gupta](https://github.com/Vanshgupta72)
