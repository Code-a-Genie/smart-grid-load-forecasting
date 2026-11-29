# Short-Term Electricity Load Forecasting with Peak-Shaving Timing Descriptor

A Python machine learning pipeline for short-term electricity load forecasting (STLF) using 14+ years of hourly grid load data (`PJME_hourly.csv` from the PJM Interconnection East region). Inspired by recent smart-grid load-forecasting literature, this project evaluates how demand-response peak-shaving events affect forecast accuracy and demonstrates how a binary timing descriptor (`0`/`1`) mitigates peak-shaving data bias.

## Key Results (Test Set: 2017–2018)

Models were trained chronologically on data prior to `2017-01-01` and evaluated on unseen data from `2017-01-01` onward without shuffling:

| Model | MAPE (%) | RMSE (MW) |
| :--- | :---: | :---: |
| **Linear Regression (Baseline)** | 5.984% | 2,489.53 |
| **Random Forest Regressor** | 4.494% | 1,905.85 |
| **XGBoost Regressor** | **4.054%** | **1,705.37** |

### Peak-Shaving Timing Descriptor Ablation (XGBoost)
* **Without `peak_shaving_flag`:** 4.088% MAPE
* **With `peak_shaving_flag`:** **4.054% MAPE** (-0.034 percentage points error reduction)

## Visualizations

### Actual vs. XGBoost Predicted Load (14-Day Test Window)
![Forecast vs Actual Load](forecast_vs_actual.png)

### Top Predictive Features (XGBoost Feature Importance)
![Feature Importance](feature_importance.png)

## Methodology & Feature Engineering
* **Leak-Free Temporal Features:** Engineered calendar indicators (`hour`, `dayofweek`, `month`, `is_weekend`), historical lags (`lag_24h`, `lag_48h`, `lag_168h`), and a causal 24-hour rolling mean (`rolling_mean_24h` shifted by 1 hour to prevent target leakage).
* **Demand-Response Simulation:** Simulated a 6% load reduction during evening peak hours (`17:00–21:00`) on the top 10% highest-demand days and encoded event timing as a binary feature (`peak_shaving_flag`).
* **Tech Stack:** Python, `pandas`, `numpy`, `scikit-learn`, `xgboost`, `matplotlib`.
