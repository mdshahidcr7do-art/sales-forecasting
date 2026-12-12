# Walmart Sales Forecasting

> **Status:** Complete. Dashboard deployment in progress.

Forecasting weekly sales across 45 Walmart stores using historical sales,
holiday events and store information. The project compares simple baselines
with machine learning models under a time-based validation setup.

## Problem
Accurate demand forecasting helps retailers plan inventory and staffing.
Errors in holiday weeks are especially costly, so models are evaluated
with WMAE (holiday weeks weighted 5x) alongside MAE and RMSE.

## Approach
- Data loaded and merged with pandas (train + features + stores)
- EDA: trend, seasonality, holiday effects, decomposition, ACF/PACF
- Baselines: naive, seasonal naive, moving average
- Features: sales from the same week last year, store, department, store type and size, holiday flag, week and month
- Models: Linear Regression, Decision Tree, Random Forest
- Validation: time-based split (last 12 weeks held out), no random shuffling

## Results
Validation: the last 12 weeks (2012-08-10 to 2012-10-26), using a time-based split. Models predict from the same week last year plus store, department, holiday and calendar features.

| Model | MAE | RMSE | WMAE |
|---|---|---|---|
| Seasonal naive (baseline) | 1,716.34 | 3,668.67 | 1,741.82 |
| Linear Regression | 1,875.87 | 3,575.58 | 1,894.35 |
| Decision Tree | 1,710.54 | 3,611.98 | 1,739.36 |
| **Random Forest** | **1,638.59** | **3,404.53** | **1,656.75** |

![Actual vs predicted](images/09_actual_vs_predicted.png)

## Key Findings
<!-- add 2 or 3 EDA findings from your charts here -->
- Random Forest lowered MAE by about 4.5% and WMAE by about 4.9% versus the seasonal naive baseline.
- Sales from the same week last year account for almost all of the Random Forest's predictive signal (feature importance 0.99).
- Linear Regression did worse than the baseline on MAE, so a linear fit on these features does not capture the pattern.
- The ten departments with the largest errors account for about 40% of total error; no single department exceeds 7%.

## Tech Stack
Python, pandas, NumPy, matplotlib, seaborn, scikit-learn, statsmodels, Streamlit

## Project Structure
src/ (data cleaning, EDA, baselines, models) · app/ (Streamlit dashboard) · images/ (charts) · requirements.txt

## How to Run
1. `pip install -r requirements.txt`
2. Download the dataset from Kaggle (Walmart Recruiting - Store Sales Forecasting) into `data/`
3. Run the scripts in `src/` in order (`01_data_cleaning.py` to `05_models.py`)
4. Start the dashboard with `streamlit run app/app.py`

## Limitations
- The validation window (Aug to Oct 2012) has only one holiday week and no Thanksgiving or Christmas, so peak-season performance is untested.
- A single validation split; walk-forward validation would give a more reliable estimate.
- Rows without a last-year value were excluded from scoring.
- Department numbers are anonymized, so results cannot be tied to real product categories.