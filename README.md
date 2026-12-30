# Project Title

**House Price Prediction Using XGBoost Regressor**

# Brief Problem Statement

Residential home values depend on a mix of size, quality, age, renovation history, and location. This project builds an end-to-end **supervised regression** pipeline to estimate King County house sale prices (`price`) from the `kc_house_data.csv` dataset using an **XGBoost Regressor**.

The workflow covers data loading, light feature engineering from sale/build dates and bedroom counts, exploratory analysis (price distribution and numeric correlations), an 80/20 train/test split, XGBoost training with a held-out evaluation set, test-set evaluation using **MAE, RMSE, and R²**, and inspection of top feature importances.

# Summary of Findings

- The dataset contains **21,613 house sales and 21 columns** with **0 missing values** and **0 duplicate rows**.
- The target `price` is strongly right-skewed (skew ~4.02): minimum **$75,000**, median **$450,000**, mean **$540,088**, maximum **$7,700,000**.
- Feature engineering adds `sale_year`, `sale_month`, `house_age`, a `renovated` flag (914 renovated homes), and `sqft_per_bed` (13 zero-bedroom rows handled via median fill), then drops `id` and raw `date` to produce a **21,613 x 24** modeling frame.
- The strongest positive linear correlates of price are `sqft_living` (0.702), `grade` (0.667), `sqft_above` (0.606), `sqft_living15` (0.585), and `bathrooms` (0.525); `zipcode` (-0.053) and `house_age` (-0.054) show weak negative linear association.
- An 80/20 random split (`random_state=42`) yields **17,290 training** and **4,323 test** rows across 23 predictors.
- The tuned-configured XGBoost model (`n_estimators=500`, `learning_rate=0.05`, `max_depth=6`, `subsample=0.8`, `colsample_bytree=0.8`, `tree_method='hist'`) achieves **MAE = $65,861.95**, **RMSE = $137,044.29**, and **R² = 0.8758** on the held-out test set.
- XGBoost feature importance is led by **grade (0.326)**, **waterfront (0.197)**, and **sqft_living (0.133)**, followed by location/quality signals (`lat`, `renovated`, `view`, `long`, `bathrooms`, `house_age`).

# Detailed Model Findings

## Dataset Profile

| Item | Value |
| --- | --- |
| Source file | `kc_house_data.csv` (King County house sales) |
| Raw shape | 21,613 rows x 21 columns |
| Missing values | 0 |
| Duplicate rows | 0 |
| Modeling frame | 21,613 rows x 24 columns (after feature engineering) |
| Train / test split | 17,290 / 4,323 (80/20, `random_state=42`) |
| Predictors used | 23 (all engineered columns except `price`) |

## Target Distribution (`price`)

| Statistic | Value |
| --- | ---: |
| Minimum | $75,000 |
| Median | $450,000 |
| Mean | $540,088 |
| Maximum | $7,700,000 |
| Skewness | 4.02 |

The right-skewed distribution means a small number of high-end sales can dominate squared-error metrics.

## Feature Engineering

| Feature | Definition / note |
| --- | --- |
| `sale_year`, `sale_month` | Parsed from `date` (`YYYYMMDDT000000`) |
| `house_age` | `sale_year - yr_built` |
| `renovated` | `1` when `yr_renovated > 0` (914 homes), else `0` |
| `sqft_per_bed` | `sqft_living / bedrooms`; 13 zero-bedroom rows filled with median |
| Dropped | `id`, raw `date` (non-predictive / replaced) |

## Correlation Highlights (numeric)

| Feature | Pearson correlation with price |
| --- | ---: |
| `sqft_living` | 0.702 |
| `grade` | 0.667 |
| `sqft_above` | 0.606 |
| `sqft_living15` | 0.585 |
| `sqft_per_bed` | 0.580 |
| `bathrooms` | 0.525 |
| `view` | 0.397 |
| `sqft_basement` | 0.324 |
| `bedrooms` | 0.308 |
| `house_age` | -0.054 |
| `zipcode` | -0.053 |

Correlations capture linear relationships only; the tree model can also use non-linear/location interactions.

## Model Configuration and Test Performance

| Item | Value |
| --- | --- |
| Model | `XGBRegressor` (hist) |
| Key parameters | `n_estimators=500`, `learning_rate=0.05`, `max_depth=6`, `subsample=0.8`, `colsample_bytree=0.8`, `random_state=42` |
| Evaluation | Single 80/20 hold-out test set (4,323 rows) |
| MAE | $65,861.95 |
| RMSE | $137,044.29 |
| R² | 0.8758 |

**Interpretation:** The model explains about 87.6% of test-set price variance. The typical absolute error is ~$65.9k, while the higher RMSE (~$137.0k) reflects larger misses on the expensive tail (prices up to $7.7M).

## Top Feature Importances (XGBoost gain)

| Rank | Feature | Importance |
| ---: | --- | ---: |
| 1 | `grade` | 0.3255 |
| 2 | `waterfront` | 0.1973 |
| 3 | `sqft_living` | 0.1332 |
| 4 | `lat` | 0.0616 |
| 5 | `renovated` | 0.0447 |
| 6 | `view` | 0.0352 |
| 7 | `long` | 0.0311 |
| 8 | `bathrooms` | 0.0262 |
| 9 | `house_age` | 0.0212 |
| 10 | `sqft_living15` | 0.0184 |
| 11 | `yr_built` | 0.0161 |
| 12 | `zipcode` | 0.0158 |
| 13 | `sqft_above` | 0.0142 |
| 14 | `sale_year` | 0.0087 |
| 15 | `sqft_lot15` | 0.0078 |

Importances indicate model usefulness, not causal effects; correlated features can share importance.

## Validation Note

The reported metrics come from one random 80/20 hold-out split. The notebook passes an evaluation set during fitting but does not use early stopping, k-fold cross-validation, or hyperparameter tuning. Given the price skew, a log-price target and segment-wise error analysis (by price band / waterfront / location) would strengthen confidence in real-world performance.

# Repository Contents

- `House_Price_Prediction.ipynb` - documented notebook containing the full pipeline (EDA, feature engineering, training, evaluation, and feature importance) with saved outputs.
- `kc_house_data.csv` - King County house sales dataset (21,613 rows).
- `README.md` - project overview and summary of findings.

# Conclusion

The XGBoost pipeline provides a strong baseline for King County house-price prediction, achieving **R² = 0.8758** with **MAE = $65,862** and **RMSE = $137,044** on a held-out test set. Results confirm that construction quality (`grade`), waterfront status, living area, and location are the dominant price signals.

The main next steps are to validate stability with cross-validation/time-aware splits, tune hyperparameters, and examine tail/segment errors (or model log-price) so the model is reliable across both typical and luxury homes.
