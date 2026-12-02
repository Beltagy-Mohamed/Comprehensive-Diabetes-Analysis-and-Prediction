# Comprehensive Diabetes Analysis and Prediction

An educational, cross-sectional **observed Outcome classification** exercise with EDA, a separate pedigree-function regression and exploratory clustering. It is not a future-diagnosis model, a clinical validation study or medical advice.

## Data contract and provenance boundary

The original notebook identifies a Pima diabetes CSV at `/kaggle/input/diabetes/diabetes.csv`. No raw data, verified source version, acquisition permission or dataset license is supplied here. Obtain a permitted input independently; record its source/version, permission and SHA-256 with any reported run. Do not infer redistribution rights from the notebook.

Supply a headered CSV using `--data` or `DIABETES_CSV` in the notebook. Required numeric columns, in this feature order:

`Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age, Outcome`

`Outcome` must be fully observed binary 0/1; unknown/invalid labels fail rather than being imputed. Feature blanks are allowed; nonnumeric or infinite values fail. Zero is treated as missing **only** for Glucose, BloodPressure, SkinThickness, Insulin and BMI, an explicit educational assumption that must be checked against your input's documentation. Zero pregnancies remains valid. Recorded extremes are preserved: no insulin threshold replacement, random pseudo-measurements or blanket outlier clipping.

## Run (Python 3.11)

From this repository root, create/activate an isolated virtual environment, then:

```powershell
python -m pip install -r requirements.txt -r requirements-dev.txt
python evaluation.py --help
python evaluation.py --data path/to/diabetes.csv
python -m pytest -q
python -m ruff check evaluation.py tests
```

For interactive work, install `requirements-notebook.txt`, start Jupyter from the repository root, set `DIABETES_CSV` (default `data/diabetes.csv`) and open `comprehensive-diabetes-analysis-and-prediction.ipynb`. The notebook imports the same `evaluation.py` pipeline tested by CI; it does not contain a competing classifier tuning path.

## Evaluation and interpretation

- Fixed stratified 80/20 train/test split (seed 42); at least 20 rows and at least five observed rows per class are required.
- Feature-specific median imputation and scaling are fitted inside each training fold. All-empty training features use the declared imputer zero fallback; this is not a measured clinical value.
- Three-fold stratified CV on training rows compares KNN neighbors 3/5/7 and logistic regression, selecting by accuracy. The held-out labels never enter selection; one selected model is evaluated once.
- CLI JSON names accuracy, recall for **both** classes, confusion matrix and test count. Accuracy is a fraction, not a headline claim. A single small holdout has substantial uncertainty; no external validation, calibration, subgroup analysis or clinical utility is established.
- The separate regression predicts `DiabetesPedigreeFunction`, not diabetes status. Clustering is descriptive; its chosen cluster count is illustrative, not validated patient subtypes.

## Results status

**Corrected notebooks have not been rerun on original data.** Invalidated saved outputs and the unsupported 82%/best-model conclusion were cleared. No replacement real-data score is claimed. Tests fit deterministic synthetic fixtures only; their metrics are not evidence of diabetes performance. CI also checks the notebook's executable modeling path and absence of stale outputs.

## Files and scope

`evaluation.py` is the canonical runnable pipeline; `tests/` protects measurement preservation, train-only transforms, stratified model selection and original holdout labels. No model pickle is loaded or published. No repository license file was supplied; data and code permissions must be established separately before reuse.
