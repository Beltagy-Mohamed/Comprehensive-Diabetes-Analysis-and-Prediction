"""Synthetic regression checks; none of these are clinical performance estimates."""

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_series_equal


def notebook():
    return json.loads(
        Path("comprehensive-diabetes-analysis-and-prediction.ipynb").read_text(
            encoding="utf-8"
        )
    )


def measurements(rows=60):
    return pd.DataFrame(
        {
            "Pregnancies": np.arange(rows) % 5,
            "Glucose": 80.0 + np.arange(rows),
            "BloodPressure": 60.0 + np.arange(rows) % 20,
            "SkinThickness": 15.0 + np.arange(rows) % 10,
            "Insulin": 30.0 + np.arange(rows) * 4,
            "BMI": 20.0 + np.arange(rows) % 10,
            "DiabetesPedigreeFunction": 0.2 + np.arange(rows) / 100,
            "Age": 21 + np.arange(rows) % 30,
            "Outcome": np.arange(rows) % 2,
        }
    )


def test_audited_notebook_preserves_recorded_high_insulin():
    frame = measurements()
    frame.loc[0, "Insulin"] = 900.0
    before = frame.copy(deep=True)

    exec("".join(notebook()["cells"][16]["source"]), {"df": frame, "np": np})

    assert_frame_equal(frame, before)


def test_audited_notebook_does_not_invent_random_measurements():
    frame = measurements()
    frame.loc[0, ["Glucose", "BMI", "Insulin", "BloodPressure", "SkinThickness"]] = 0
    before = frame.copy(deep=True)

    exec("".join(notebook()["cells"][23]["source"]), {"df": frame, "np": np})

    assert_frame_equal(frame, before)


def test_zero_missingness_and_extremes_use_feature_specific_training_medians():
    from evaluation import feature_preprocessor, split_data

    frame = measurements()
    features, _, _, _ = split_data(frame)
    training = features.iloc[:10].copy()
    training.loc[training.index[0], "Insulin"] = 900.0
    held_out = features.iloc[[10]].copy()
    held_out["Glucose"] = 0
    held_out["Insulin"] = 10000.0
    before = held_out.copy(deep=True)
    preprocessor = feature_preprocessor()
    preprocessor.fit(training)

    transformed = preprocessor.transform(held_out)

    assert transformed[0, 1] == training["Glucose"].median()
    assert transformed[0, 4] == 10000.0
    assert_frame_equal(held_out, before)


def test_selection_uses_only_stratified_training_folds_and_raw_holdout_labels():
    from evaluation import evaluate

    frame = measurements()
    before = frame.copy(deep=True)

    result = evaluate(frame)

    assert_series_equal(result["y_test"], frame.loc[result["y_test"].index, "Outcome"])
    assert set(result["search"].feature_names_in_) == set(frame.columns) - {"Outcome"}
    assert result["search"].cv.__class__.__name__ == "StratifiedKFold"
    assert set(result["X_train"].index).isdisjoint(result["y_test"].index)
    assert result["search"].n_splits_ == 3
    assert set(result["metrics"]) == {
        "accuracy",
        "recall_class_0",
        "recall_class_1",
        "confusion_matrix",
        "test_rows",
    }
    assert_frame_equal(frame, before)


def test_classifier_search_never_receives_holdout_rows(monkeypatch):
    from evaluation import evaluate
    from sklearn.model_selection import GridSearchCV, train_test_split

    frame = measurements()
    expected_training, _ = train_test_split(
        frame, test_size=0.2, random_state=42, stratify=frame["Outcome"]
    )
    actual_fit = GridSearchCV.fit
    seen = []

    def capture_fit(self, features, labels, **kwargs):
        seen.append((list(features.index), list(labels.index)))
        return actual_fit(self, features, labels, **kwargs)

    monkeypatch.setattr(GridSearchCV, "fit", capture_fit)

    evaluate(frame)

    assert seen == [(list(expected_training.index), list(expected_training.index))]


@pytest.mark.parametrize(
    "column,value,message",
    [
        ("Outcome", np.nan, "Outcome"),
        ("Outcome", 2, "Outcome"),
        ("Glucose", "invalid", "numeric"),
        ("Insulin", np.inf, "finite"),
    ],
)
def test_invalid_values_fail_before_training(column, value, message):
    from evaluation import evaluate

    frame = measurements().astype({column: object})
    frame.loc[0, column] = value

    with pytest.raises(ValueError, match=message):
        evaluate(frame)


def test_notebook_model_path_uses_canonical_evaluation_on_synthetic_input(monkeypatch):
    from evaluation import evaluate

    namespace = {"df": measurements(), "evaluate": evaluate}

    exec("".join(notebook()["cells"][53]["source"]), namespace)

    assert namespace["evaluation"]["metrics"]["test_rows"] == 12


def test_changed_notebook_outputs_are_not_presented_as_rerun():
    contents = notebook()

    assert all(
        not cell.get("outputs") and cell.get("execution_count") is None
        for cell in contents["cells"]
        if cell["cell_type"] == "code"
    )
    assert "82%" not in "".join("".join(cell["source"]) for cell in contents["cells"])


def test_all_reviewed_notebook_cells_run_on_synthetic_csv(tmp_path, monkeypatch):
    monkeypatch.setenv("MPLBACKEND", "Agg")
    import matplotlib.pyplot as plt
    import plotly.graph_objects as go

    csv = tmp_path / "synthetic_diabetes.csv"
    measurements().to_csv(csv, index=False)
    monkeypatch.setenv("DIABETES_CSV", str(csv))
    monkeypatch.setattr(plt, "show", lambda: None)
    monkeypatch.setattr(go.Figure, "show", lambda self: None)
    namespace = {"__name__": "notebook_synthetic_test"}

    for number, cell in enumerate(notebook()["cells"], 1):
        if cell["cell_type"] == "code":
            exec(
                compile("".join(cell["source"]), f"notebook-cell-{number}", "exec"),
                namespace,
            )
            plt.close("all")

    assert namespace["evaluation"]["metrics"]["test_rows"] == 12
    assert len(namespace["label"]) == 60


def test_cli_evaluates_explicit_synthetic_csv_and_names_task(tmp_path):
    csv = tmp_path / "synthetic_diabetes.csv"
    measurements().to_csv(csv, index=False)

    completed = subprocess.run(
        [sys.executable, "evaluation.py", "--data", str(csv)],
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert completed.returncode == 0, completed.stderr
    report = json.loads(completed.stdout)
    assert report["task"] == "observed_outcome_classification"
    assert report["holdout"]["test_rows"] == 12


def test_cli_help_needs_no_dataset_and_missing_input_has_no_traceback(tmp_path):
    help_result = subprocess.run(
        [sys.executable, "evaluation.py", "--help"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    missing_result = subprocess.run(
        [sys.executable, "evaluation.py", "--data", str(tmp_path / "absent.csv")],
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert help_result.returncode == 0
    assert "--data" in help_result.stdout
    assert missing_result.returncode == 2
    assert "Traceback" not in missing_result.stderr
