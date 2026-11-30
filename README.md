# Abbay Basin Household Wealth Prediction

A machine learning pipeline for predicting household wealth quintiles and wealth index scores in the Abbay (Blue Nile) Basin using Demographic and Health Surveys (DHS) household and geospatial data.

## Overview

Understanding spatial patterns of household wealth is essential for targeted development planning, infrastructure investment, and poverty alleviation in the Abbay Basin. This project builds an end-to-end supervised machine learning workflow that:

1. Loads and cleans DHS survey records (`.dta` Stata format).
2. Performs exploratory data analysis (EDA) on wealth quintile distributions and missing values.
3. Uses cluster-aware stratified splitting (`StratifiedGroupKFold` grouped by `DHSCluster`) to prevent spatial data leakage between training and test sets.
4. Preprocesses numerical and categorical survey variables using leakage-free `scikit-learn` pipelines.
5. Trains and evaluates multiple classification models (and prepares targets for regression) to predict household wealth categories.

## Dataset & Variables

The notebook uses the `abbay-basin_2.dta` dataset (`2,882` observations across `4,453` raw survey columns), narrowed down to 14 core variables:

### Predictor Features (11)

| Variable | Type | Description |
| :--- | :--- | :--- |
| `Elevationm` | Numerical | Cluster elevation in meters |
| `Latitude` | Numerical | Cluster geographic latitude |
| `Longitude` | Numerical | Cluster geographic longitude |
| `hv009` | Numerical | Number of household members |
| `hv012` | Numerical | Number of de jure household members |
| `hv201` | Categorical | Source of drinking water |
| `hv205` | Categorical | Type of toilet facility |
| `hv206` | Categorical | Household has electricity |
| `hv207` | Categorical | Household has radio |
| `hv208` | Categorical | Household has television |
| `hv025` | Categorical | Type of place of residence (urban/rural) |

### Targets & Grouping Variables (3)

* **`hv270` (Classification Target):** Household wealth index quintile (`poorest`, `poorer`, `middle`, `richer`, `richest`).
* **`hv271` (Regression Target):** Continuous household wealth index factor score.
* **`DHSCluster` (Grouping Variable):** DHS survey cluster ID used to enforce cluster-level separation between train and test splits.

## Methodology

* **Target Cleaning:** Standardizes `hv270` quintile labels into consistent lowercase categories and coerces `hv271` to numeric values, dropping records missing `hv270` or `DHSCluster`.
* **Cluster-Aware Splitting:** Iterates across random seeds with `StratifiedGroupKFold(n_splits=5)` to guarantee zero `DHSCluster` overlap while preserving all five wealth quintiles in both train and test partitions.
* **Preprocessing Pipeline:** Uses a `ColumnTransformer` applying median imputation (`SimpleImputer`) to numerical features, and most-frequent imputation plus `OneHotEncoder(handle_unknown="ignore")` to categorical features.
* **Models Benchmarked:** Evaluates `Logistic Regression`, `Random Forest`, `Extra Trees`, `XGBoost`, and `LightGBM` on Accuracy, Balanced Accuracy, and Macro F1.

## Setup & Usage

1. Install required packages:
   ```bash
   pip install pyreadstat pandas numpy matplotlib seaborn scikit-learn joblib xgboost lightgbm streamlit
   ```
2. Open the notebook in **Google Colab** or **Jupyter Notebook**.
3. Upload `abbay-basin_2.dta` when prompted (or adjust the file path for local execution) and run all cells sequentially.
