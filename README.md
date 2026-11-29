# Wildfire-Risk-Prediction-
Machine Learning - Based wildfire risk prediction from satellite and meteorological indicators
# Wildfire Risk Prediction from Satellite and Meteorological Indicators

Machine learning models that predict, for a given grid cell and day, whether a vegetation fire will be observed. Satellite fire detections (NASA FIRMS, VIIRS NOAA-20) are combined with daily weather, soil and elevation data (Open-Meteo archive API) for 325 cells in Türkiye over 2023-2025.

The full write-up is in the project report. This file explains how the repository is organised and how to reproduce the results.

## Key results

Test set: 2025, 118,625 cell-days, positive rate 1.82% (a random classifier has PR-AUC of about 0.018).

| Model | Features | PR-AUC | Lift over random | Precision | Recall |
|---|---|---|---|---|---|
| Logistic regression | 13 | 0.060 | 3.3x | 0.067 | 0.385 |
| Random Forest | 55 | 0.088 | 4.8x | 0.110 | 0.321 |
| Random Forest, no lat/lon | 53 | 0.090 | 5.0x | 0.089 | 0.313 |
| **XGBoost** | 55 | **0.159** | **8.7x** | 0.111 | 0.436 |
| XGBoost, no lat/lon | 53 | 0.134 | 7.4x | 0.116 | 0.383 |

XGBoost ranks best. About 90% of its alarms are false, so the model is a risk ranker, not an exact fire predictor. Full tables are in `outputs/results/final_results_table.csv`.

## Data

| Property | Value |
|---|---|
| Rows | 356,200 (325 cells x 1,096 days) |
| Cell size | 0.5° x 0.5° (about 55 km x 40-45 km) |
| Target | `fire_occurrence` (1 = fire detected in the cell-day) |
| Positives | 8,448 (2.37%); 2023: 2.34%, 2024: 2.96%, 2025: 1.82% |
| Fire filter | FIRMS `type == 0` (vegetation fire), confidence `n` or `h` |

### Time-based split (no random splits)

| Phase | Train | Evaluation |
|---|---|---|
| Tuning | 2023 | 2024 (validation) |
| Final | 2023-2024 | 2025 (test, used only for prediction with the final models) |

The decision threshold is selected on validation only. Imputation and scaling are learned on training data only.

### Columns that never enter a model

`cell_id`, `block_id`, `province`, `date` (identifiers), `fire_count`, `max_frp` (derived from the target). `max_frp` is used only in the error analysis. See `src/config.py` (`DROP_COLS`).

## Repository layout

```
.
├── README.md
├── data/
│   ├── raw/          raw inputs, never modified
│   ├── processed/    cleaned_master_table_v2, features_table, train/val/test
│   └── archive/      superseded files (not used by any script)
├── src/              all code
└── outputs/
    ├── eda/          exploratory plots
    ├── models/       saved models and model_info.json
    ├── results/      metric tables, test predictions, PR curves
    ├── shap/         SHAP and error-analysis outputs
    └── new_features.txt   list of the 40 engineered features
```

Large data files (`features_table.csv` is about 205 MB) are not stored in Git. Place them in `data/processed/` (a `.zip` of a single CSV also works for the scripts that read `features_table`). [TEAM: add the shared drive link here.]

## Setup

Python 3.10 or newer.

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost shap joblib
```

Run every script from the project root, for example `python src/02_features.py`.

## Pipeline: which script runs when

The numeric prefixes of the scripts are not a global order (several people used the same numbers). Run them in the order below.

### Stage 0-1: data collection and cleaning

| Order | Script | Purpose |
|---|---|---|
| 0a | `fetch_weather_data.py` | Download daily weather from the Open-Meteo archive API |
| 0b | `fetch_soil.py` | Download soil data from the Open-Meteo archive API |
| 1 | `01clean_and_merge.py` | Filter FIRMS fires, merge weather and soil, write `cleaned_master_table.csv` |
| 1b | `01check.py` | Quality checks on the merged data |

[TEAM: add the script that downloads the FIRMS fire data, if it is in the repository.]

### Stage 2: validation, corrections, features (Person A)

| Order | Script | Output |
|---|---|---|
| 2a | `00_inspect.py` | Console checks of the master table |
| 2b | `00b_fixes.py` | `cleaned_master_table_v2.csv`: adds the missing day of cell `r05_c014` (2023-03-11, linear interpolation) and sets the invalid elevation of `r13_c020` to NaN |
| 2c | `02_features.py` | `features_table.csv` and `outputs/new_features.txt`: 40 engineered features (rolling 3/7/14/30 days, lags 1/3/7, days since rain, sin/cos time) computed per cell on the full table |
| 2d | `03_eda.py` | Six EDA plots in `outputs/eda/` |
| 2e | `04_check_config.py`, `05_verify.py` | Consistency checks of `config.py` and `features_table.csv` |

`src/config.py` holds the shared settings: file paths, split dates, excluded columns and feature lists (`FEATURES_NO_LATLON`: 53, `FEATURES_WITH_LATLON`: 55, `FEATURES_LOGREG`: 13).

### Stage 3: split, baseline and Random Forest (Person B)

[TEAM (B): list the scripts in run order, for example split and preprocessing, imbalance comparison, Random Forest grid, spatial block check `07b_spatial_check.py`, test predictions `07d_test_predictions.py` and `07e_save_models.py`, with the outputs of each.]

### Stage 4: XGBoost and final comparison (Person C)

| Order | Script | Output |
|---|---|---|
| 4a | `evaluate.py` | Shared metric and threshold functions (imported by the other scripts) |
| 4b | `04_xgboost.py` | Time-based tuning (2023 train, 2024 validation), threshold selection, `xgb_best_config.json` |
| 4c | `05_final_test.py` | Final model trained on 2023-2024, evaluated once on 2025, `xgb_final.json` |
| 4d | `05b_latlon_ablation.py` | XGBoost without latitude/longitude (no tuning), `xgb_final_nolatlon.json` |
| 4e | `06_compare.py` | `final_results_table.csv` and `pr_curves.png` for all models |

### Stage 5: explainability and error analysis (Person A)

| Order | Script | Output |
|---|---|---|
| 5a | `a_inspect_models.py` | Prints saved model files and prediction file columns (helper) |
| 5b | `09_shap_error.py` | SHAP plots, grouped importance and error analysis by month, province and fire size in `outputs/shap/` |

The script aligns the saved test predictions with `features_table` and stops if the rows do not match. Helper scripts `a_check_filter.py` and `a_check_resolution.py` verify the FIRMS filter and the cell grid.

## Reproducibility notes

- Random seed: 42 everywhere.
- Results use a single seed and no confidence intervals (see the Limitations section of the report).
- The test set was evaluated for five models and one ablation (XGBoost without latitude/longitude). The ablation was added after the test results had been seen; no tuning or model choice was based on test results.

## Team

| Role | Person |
|---|---|
| A: features, EDA, explainability, report merging | [Sudenaz] |
| B: split, preprocessing, baseline, Random Forest | [Şeyma] |
| C: XGBoost, evaluation, final results | [Deniz Efe] |

## Data sources and licences

- Fire detections: NASA FIRMS (VIIRS, NOAA-20).
- Weather, soil and elevation: Open-Meteo Historical Weather API (https://open-meteo.com), licensed CC BY 4.0. [TEAM: add any attribution required by the course.]
