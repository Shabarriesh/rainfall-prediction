# Rainfall Prediction

This is an independent machine-learning classification project that predicts rainfall occurrence from meteorological features. The project focuses on data preprocessing, leakage-aware evaluation, Random Forest modeling, hyperparameter tuning, and reproducible model serialization.

---

## Problem Statement

The goal is to classify whether rainfall will occur. The target is the binary `rainfall` variable, and the project uses historical weather-related features as predictors. This is a foundational classification project and is not intended for real-world operational weather forecasting.

---

## Dataset

- 366 rows
- 12 columns
- Binary target: `rainfall` (1 for Rain, 0 for No Rain)
- 2 missing values total
- Missing `winddirection` handled by mode
- Missing `windspeed` handled by median

---

## Feature Engineering

Highly correlated, redundant, or non-sequential features were explicitly removed:
- `maxtemp`
- `temparature`
- `mintemp`
- `day`

The final predictor set contains exactly 7 features:
- `pressure`
- `dewpoint`
- `humidity`
- `cloud`
- `sunshine`
- `winddirection`
- `windspeed`

---

## Leakage-Aware Train/Test Strategy

1. The dataset is split 80/20 using `random_state=42`.
2. The split occurs BEFORE class balancing.
3. Class balancing/downsampling is applied ONLY to `X_train` and `y_train`.
4. `X_test` and `y_test` remain untouched.
5. The final evaluation therefore uses the original held-out test distribution.

Because the test set is isolated prior to resampling, this prevents the class-balancing operation from altering the held-out test distribution. (Note: The single-row missing value imputations for `winddirection` and `windspeed` occur before the split to simplify the notebook flow, but downsampling leakage is strictly prevented).

---

## Model

**Algorithm:** Random Forest Classifier

The final estimator was selected and validated through `GridSearchCV`.

---

## Hyperparameter Tuning

- `GridSearchCV`
- 5-fold cross-validation
- Selected parameters:
  ```text
  max_depth = None
  max_features = sqrt
  min_samples_leaf = 4
  min_samples_split = 10
  n_estimators = 100
  ```

The selected configuration included `min_samples_leaf=4` and `min_samples_split=10`, which impose additional constraints on tree growth.

---

## Evaluation Results

| Metric    |  Score |
| --------- | -----: |
| Accuracy  | 78.38% |
| Precision | 83.02% |
| Recall    | 86.27% |
| F1-score  | 84.62% |
| ROC-AUC   | 79.62% |

**5-fold cross-validation mean:** `0.8138`

These results reflect the evaluation performed on the held-out test distribution and should be interpreted in the context of the dataset's small size. 

---

## Model Serialization

- The trained Random Forest is serialized using Joblib.
- The artifact is stored at:
  ```text
  models/rainfall_random_forest.joblib
  ```
- The saved artifact is the raw `RandomForestClassifier` rather than an integrated preprocessing `Pipeline`. Data must be preprocessed prior to inference.

---

## Repository Structure

```text
rainfall-prediction/
├── data/
│   └── Rainfall.csv
├── models/
│   └── rainfall_random_forest.joblib
├── rainfall_prediction.ipynb
├── requirements.txt
└── README.md
```

---

## Technology Stack

### Programming
- Python

### Data / Machine Learning
- Pandas
- NumPy
- Scikit-learn
- Random Forest
- GridSearchCV
- Joblib

### Visualization
- Matplotlib
- Seaborn

### Development
- Jupyter Notebook
- Git
- GitHub

---

## Reproduplexity

```bash
git clone https://github.com/Shabarriesh/rainfall-prediction.git
cd rainfall-prediction

python -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

You can then open `rainfall_prediction.ipynb` in your preferred Jupyter environment. The notebook can be executed sequentially from start to finish to reproduce the dataset splitting, tuning, evaluation, and serialization steps.

---

## Limitations

- Dataset is small (366 rows).
- Model is a baseline classification project, not a production weather system.
- The saved estimator is a `RandomForestClassifier` without an integrated preprocessing `Pipeline`.
- No live weather API or real-time prediction service is implemented.
- No production deployment or monitoring infrastructure exists.

---

## Engineering Highlights

- Leakage-aware train/test splitting
- Train-only class balancing
- Random Forest classification
- GridSearchCV with 5-fold CV
- Multi-metric evaluation
- Joblib model serialization
- Independent end-to-end project ownership

---

## Future Improvements

* Move imputation into a Pipeline.
* Use stratified cross-validation.
* Compare additional classifiers.
* Evaluate calibration and threshold selection.
* Expand the dataset.
* Add stronger feature selection/engineering.
* Integrate live weather data.
* Build a small inference API or dashboard.
