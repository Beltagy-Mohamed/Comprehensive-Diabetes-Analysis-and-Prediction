"""Train-only preprocessing and evaluation of observed binary diabetes Outcome."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

FEATURES = (
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
)
ZERO_MISSING = ("Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI")


def validated_data(frame: pd.DataFrame) -> pd.DataFrame:
    """Copy required numeric columns; reject invalid labels or nonfinite values."""
    required = [*FEATURES, "Outcome"]
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    try:
        numeric = frame[required].apply(pd.to_numeric, errors="raise")
    except (ValueError, TypeError) as error:
        raise ValueError("Features and Outcome must be numeric") from error
    if np.isinf(numeric.to_numpy(dtype=float)).any():
        raise ValueError("Observed values must be finite")
    if numeric["Outcome"].isna().any() or not numeric["Outcome"].isin([0, 1]).all():
        raise ValueError(
            "Outcome must contain observed binary 0/1 labels; never imputed"
        )
    return numeric.copy()


def zero_as_missing(features: pd.DataFrame) -> pd.DataFrame:
    """Map documented zero sentinels to NaN without altering recorded extremes."""
    result = features.copy()
    columns = [column for column in ZERO_MISSING if column in result]
    result[columns] = result[columns].replace(0, np.nan)
    return result


def feature_preprocessor() -> Pipeline:
    """Build a fresh zero-sentinel/median imputer; fit only on training features."""
    return Pipeline(
        [
            (
                "missing_codes",
                FunctionTransformer(zero_as_missing, feature_names_out="one-to-one"),
            ),
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ]
    )


def split_data(
    frame: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Make a stratified 80/20 split; require enough observed labels for 3-fold CV."""
    numeric = validated_data(frame)
    counts = numeric["Outcome"].value_counts()
    if len(numeric) < 20 or set(counts.index) != {0, 1} or counts.min() < 5:
        raise ValueError(
            "Need at least 20 rows and five observed Outcome rows per class"
        )
    return train_test_split(
        numeric[list(FEATURES)],
        numeric["Outcome"],
        test_size=0.2,
        random_state=42,
        stratify=numeric["Outcome"],
    )


def evaluate(frame: pd.DataFrame) -> dict[str, object]:
    """Select on training CV only, then evaluate one model on untouched labels."""
    X_train, X_test, y_train, y_test = split_data(frame)
    pipeline = Pipeline(
        [
            ("preprocess", feature_preprocessor()),
            ("scale", StandardScaler()),
            ("model", KNeighborsClassifier(p=1)),
        ]
    )
    search = GridSearchCV(
        pipeline,
        [
            {"model": [KNeighborsClassifier(p=1)], "model__n_neighbors": [3, 5, 7]},
            {"model": [LogisticRegression(max_iter=5000, random_state=42)]},
        ],
        scoring="accuracy",
        cv=StratifiedKFold(3, shuffle=True, random_state=42),
        n_jobs=1,
        error_score="raise",
    )
    search.fit(X_train, y_train)
    predictions = search.predict(X_test)
    recalls = recall_score(
        y_test, predictions, labels=[0, 1], average=None, zero_division=0
    )
    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "recall_class_0": float(recalls[0]),
        "recall_class_1": float(recalls[1]),
        "confusion_matrix": confusion_matrix(
            y_test, predictions, labels=[0, 1]
        ).tolist(),
        "test_rows": len(y_test),
    }
    return {
        "search": search,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "predictions": predictions,
        "metrics": metrics,
    }


def main() -> None:
    """Read a permitted local CSV and emit named CV/holdout metrics as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", required=True, type=Path, help="Local diabetes CSV; see README schema"
    )
    args = parser.parse_args()
    try:
        result = evaluate(pd.read_csv(args.data))
    except (OSError, ValueError) as error:
        parser.error(str(error))
    search = result["search"]
    summary = {
        "task": "observed_outcome_classification",
        "selected_model": type(search.best_estimator_.named_steps["model"]).__name__,
        "training_cv_accuracy": float(search.best_score_),
        "holdout": result["metrics"],
        "limitations": "Single internal split; not clinical validation or future diagnosis",
    }
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
