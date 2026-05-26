# House Price Prediction (California Housing) — End-to-End ML Project

This project builds a **complete machine learning pipeline** to predict median house prices using the California housing dataset (`housing.csv`).

It is designed to be:
- Practical for beginners
- Slightly advanced for academic/project depth
- Ready for report writing and presentation

---

## 1) Project Objective

Predict `median_house_value` from housing features such as:
- Geographic information (`longitude`, `latitude`)
- Demographics (`population`, `households`)
- Housing statistics (`total_rooms`, `total_bedrooms`, `housing_median_age`)
- Income (`median_income`)
- Categorical locality type (`ocean_proximity`)

This is a **supervised regression** problem.

---

## 2) What makes this project slightly advanced?

Compared to a basic notebook model, this project includes:

1. **Stratified train/test split** based on binned `median_income` to preserve data distribution.
2. **Feature engineering** with custom ratio features:
   - `rooms_per_household`
   - `population_per_household`
   - `bedrooms_per_room`
3. **Pipeline-based preprocessing** using:
   - Missing value imputation
   - Numeric scaling
   - One-hot encoding for categorical data
4. **Target transformation** (`log1p` / `expm1`) via `TransformedTargetRegressor`.
5. **Model benchmarking** with cross-validation:
   - Linear Regression
   - Random Forest Regressor
   - HistGradientBoosting Regressor
6. **Hyperparameter tuning** (RandomizedSearchCV) for the best candidate model.
7. **Comprehensive evaluation** on unseen test data.
8. **Model explainability** using permutation feature importance.
9. **Saved artifacts + report-ready plots**.

---

## 3) Project Structure

```text
HousePricePrediction/
├── housing.csv
├── main.py
├── requirements.txt
├── README.md
├── artifacts/                      # created after training
│   ├── best_model.joblib
│   ├── metrics.json
│   └── model_leaderboard.csv
└── reports/                        # created after training
    ├── feature_importance.csv
    └── figures/
        ├── correlation_heatmap.png
        ├── actual_vs_predicted.png
        ├── residual_distribution.png
        └── top_feature_importance.png
```

---

## 4) Setup Instructions

### Step 1: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 2: Run training pipeline

```bash
python main.py
```

### Optional arguments

```bash
python main.py --data housing.csv --test-size 0.2 --cv-folds 5 --random-state 42
```

---

## 5) ML Workflow Implemented in `main.py`

1. Load dataset
2. Stratified split using income categories
3. Build train/test features and labels
4. Build preprocessing pipeline
5. Compare baseline models with CV
6. Select best model
7. Hyperparameter tuning
8. Evaluate on test set (RMSE, MAE, MAPE, R²)
9. Save trained model and metrics
10. Generate diagnostic and explainability outputs

---

## 6) Evaluation Metrics (for report)

Use these core regression metrics:

- **RMSE** (Root Mean Squared Error): penalizes large errors strongly
- **MAE** (Mean Absolute Error): average absolute prediction error
- **MAPE** (Mean Absolute Percentage Error): percentage-based error
- **R² score**: proportion of variance explained by model

Typical formulas:

- $\text{RMSE} = \sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2}$
- $\text{MAE} = \frac{1}{n}\sum_{i=1}^{n}|y_i - \hat{y}_i|$
- $R^2 = 1 - \frac{\sum (y_i-\hat{y}_i)^2}{\sum (y_i-\bar{y})^2}$

---

## 7) Files generated after running

### `artifacts/best_model.joblib`
Final trained model pipeline (preprocessing + regressor + target transform).

### `artifacts/model_leaderboard.csv`
Cross-validation comparison across candidate models.

### `artifacts/metrics.json`
Stores best model name, tuning summary, and final test metrics.

### `reports/feature_importance.csv`
Permutation feature importance scores.

### `reports/figures/*.png`
Visual outputs for analysis and presentation.

---

## 8) How to prepare a detailed project report (ready framework)

Use this structure directly for your submission:

### 1. Title & Abstract
- Project title
- 5–8 lines summary: objective, dataset, method, final result

### 2. Problem Statement
- Why house price prediction matters
- Business/value perspective

### 3. Dataset Description
- Source and size
- Feature list and target variable
- Data types (numeric/categorical)

### 4. Data Preprocessing
- Missing value strategy
- Categorical encoding
- Scaling
- Stratified splitting rationale

### 5. Feature Engineering
- Ratio features and intuition
- Why these features can help prediction quality

### 6. Model Development
- Baseline and advanced models used
- Cross-validation strategy
- Target transformation rationale

### 7. Hyperparameter Tuning
- Search method and parameter space
- Best parameters and why they matter

### 8. Results and Metrics
- CV leaderboard table
- Final test metrics (RMSE/MAE/MAPE/R²)
- Error analysis summary

### 9. Visual Analysis
- Correlation heatmap interpretation
- Actual vs predicted discussion
- Residual distribution interpretation
- Top feature importances

### 10. Conclusion
- What worked best
- Key findings
- Performance summary

### 11. Limitations & Future Work
- Data limitations (location/time bias)
- Potential improvements:
  - More advanced models (XGBoost, LightGBM)
  - Geospatial feature engineering
  - Model monitoring and retraining

---

## 9) Suggested talking points for viva/presentation

- Why stratified split was preferred over random split
- Why log-transforming target can stabilize variance
- Why pipelines prevent preprocessing leakage
- Difference between CV performance and final test performance
- Why permutation importance is model-agnostic and useful

---

## 10) Quick troubleshooting

- If package missing: reinstall with `pip install -r requirements.txt`
- If run is slow: reduce `--cv-folds` or reduce tuning iterations in code
- If plots do not appear: check `reports/figures/` after execution

---

## 11) Next upgrades (if you want to extend project)

1. Add experiment tracking (MLflow)
2. Add model serving API (FastAPI)
3. Add unit tests for pipeline steps
4. Add CI/CD for reproducible runs
5. Deploy on cloud and build dashboard

---

If you run `python main.py`, this project will train, evaluate, save outputs, and generate report-ready artifacts.
