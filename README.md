# Household Wealth Prediction in the Abbay Basin (DHS Analysis)

A machine learning project using Demographic and Health Surveys (DHS) household and geospatial data (`abbay-basin_2.dta`) to predict household wealth quintiles (`hv270`) and wealth index scores (`hv271`) across the Abbay Basin while preventing spatial/cluster data leakage via `StratifiedGroupKFold`.

---

## Project Overview

This notebook walks through an end-to-end data science workflow:

1. **Data Loading & Inspection:** Reads `abbay-basin_2.dta` using `pyreadstat` and inspects dataset dimensions, columns, and data types.
2. **Feature & Target Selection:** Selects geospatial, demographic, and household amenity features along with classification (`hv270`) and regression (`hv271`) targets and cluster IDs (`DHSCluster`).
3. **Data Cleaning & Target Standardization:** Normalizes `hv270` wealth quintiles (`poorest`, `poorer`, `middle`, `richer`, `richest`) and coerces `hv271` to numeric values.
4. **Exploratory Data Analysis (EDA):** Visualizes wealth quintile distributions, class percentages, and missing-value proportions.
5. **Cluster-Aware Train-Test Split:** Uses `StratifiedGroupKFold` across `DHSCluster` so households from the same cluster do not leak between training and testing sets, while ensuring all five wealth classes appear in both splits.
6. **Preprocessing Pipelines:** Imputes missing numerical values with the median and imputes + one-hot encodes categorical variables using `ColumnTransformer`.
7. **Model Training & Evaluation:** Benchmarks multiple classification models (`Logistic Regression`, `Random Forest`, `Extra Trees`, `XGBoost`, `LightGBM`) using Accuracy, Balanced Accuracy, and Macro F1.

---

## Features, Targets & Grouping

* **Geospatial & Household Size Features:** `Elevationm`, `Latitude`, `Longitude`, `hv009`, `hv012`
* **Household Amenities & Residence Features:** `hv201`, `hv205`, `hv206`, `hv207`, `hv208`, `hv025`
* **Classification Target:** `hv270` (Wealth index quintile: `poorest`, `poorer`, `middle`, `richer`, `richest`)
* **Regression Target:** `hv271` (Wealth index factor score combined, continuous)
* **Group Variable:** `DHSCluster` (Cluster identifier used to prevent group leakage across train/test splits)

---

## Repository Structure

```text
├── abbay_basin_wealth_prediction.ipynb   # Main analysis and modeling notebook
├── abbay-basin_2.dta                     # Input DHS dataset (not tracked if large/restricted)
└── README.md                             # Project documentation
```

---

## Setup & Usage

1. **Install dependencies:**

   ```bash
   pip install pyreadstat pandas numpy matplotlib seaborn scikit-learn joblib xgboost lightgbm streamlit
   ```

2. **Run the notebook:**
   * Open the notebook in **Google Colab** or **Jupyter**.
   * Upload `abbay-basin_2.dta` when prompted in the data-loading cell (or update the file path if running locally).
   * Execute the cells sequentially from top to bottom.

---

## Notes

* `LabelEncoder` encodes target classes alphabetically (`0: middle`, `1: poorer`, `2: poorest`, `3: richer`, `4: richest`).
* `StratifiedGroupKFold` searches across random seeds to find a split where both training and test sets retain all five classes without sharing `DHSCluster` groups.
