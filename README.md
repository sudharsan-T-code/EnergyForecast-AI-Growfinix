# EnergyForecast AI ⚡

### India Power Consumption and Demand Forecasting

An end-to-end time-series forecasting project developed for the
Growfinix Technology Machine Learning Internship — Task 5.

EnergyForecast AI analyzes five years of Indian electricity grid data,
studies consumption and demand patterns, compares forecasting models,
and predicts daily maximum power demand for January 2027.

The project uses Python, Pandas, Statsmodels SARIMAX and Streamlit.

---

## Project Overview

Electricity demand forecasting is important for power generation
planning, grid stability, resource allocation and energy management.

This project analyzes historical Indian national-grid data and
builds a time-series forecasting pipeline.

### Key Features

- Five-year historical electricity data analysis.
- Daily electricity consumption analysis in MU.
- Daily maximum power demand forecasting in MW.
- Missing-date and missing-value handling.
- Trend, monthly seasonality and weekly pattern analysis.
- SARIMAX time-series forecasting.
- Seasonal-naive baseline comparison.
- Chronological model evaluation.
- January 2027 daily demand forecast.
- 95% forecast confidence intervals.
- Interactive Streamlit analytics dashboard.

---

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data processing |
| NumPy | Numerical computation |
| Matplotlib | Statistical visualizations |
| Plotly | Interactive dashboard charts |
| Statsmodels | SARIMAX forecasting |
| Scikit-learn | Forecast evaluation metrics |
| Streamlit | Interactive web application |
| Git & GitHub | Version control |

---

## Dataset

**Source:** India Power Grid — NLDC Daily PSP Reports.

The project uses the `study1_daily.csv` dataset compiled from
National Load Despatch Centre (NLDC) / Grid-India daily
Power System Position reports.

Dataset source:
https://github.com/Deducinnamoroll/Grid-Sentinel

Original dataset documentation:
https://github.com/Deducinnamoroll/Grid-Sentinel/blob/main/Dataset/README.md

Direct dataset:
https://raw.githubusercontent.com/Deducinnamoroll/Grid-Sentinel/main/Dataset/study1_daily.csv

### Historical Coverage

| Property | Value |
|---|---|
| Original dataset records | 2,850 |
| Original dataset columns | 144 |
| Original date range | 2018-12-31 to 2026-12-27 |
| Selected historical period | 2021-12-28 to 2026-12-27 |
| Expected daily observations | 1,826 |

### Forecasting Target

Primary target:

`max_demand_met_total_mw`

Unit: MW (Megawatts).

This variable represents the daily maximum power demand met.

Secondary analysis:

`energy_met_total_mu`

Unit: MU (Million Units).

Power demand in MW and electricity energy met in MU are analyzed
separately throughout the project.

### Data Quality and Preprocessing

The selected five-year forecasting period contains 1,826 calendar days.

For the power-demand target:

- 1,813 original valid observations.
- 11 missing calendar dates.
- 2 missing demand values.
- 13 observations imputed.
- 1,826 final daily observations.
- No remaining missing values.

Missing observations were estimated using the average of the
corresponding weekday from the preceding and following weeks.

The original observations and imputation indicators are preserved
in the processed dataset.

### Dataset License and Attribution

The source dataset is published under the
Creative Commons Attribution-ShareAlike 4.0 International
(CC BY-SA 4.0) license.

Appropriate attribution:

Halcyon Vector. (2026). India Power Grid — NLDC Daily PSP Reports
[Dataset]. Kaggle.

https://www.kaggle.com/datasets/halcyonvector/india-power-grid-nldc-daily-psp-reports

Scraper and methodology:
https://github.com/Deducinnamoroll/Grid-Sentinel

Derived dataset materials must retain the applicable
share-alike attribution and licensing requirements.

---

## Exploratory Data Analysis

The project analyzes electricity demand and consumption from
December 2021 through December 2026.

### Analysis Performed

1. Daily electricity consumption trend.
2. Monthly average electricity consumption.
3. Monthly consumption seasonality.
4. Weekly consumption patterns.
5. Daily maximum power demand trend.
6. Monthly maximum power demand.
7. Monthly demand seasonality.
8. Weekly demand patterns.

### Key Historical Findings

**Energy consumption:**

- Average daily energy met: 4,559.71 MU.
- Highest average consumption month: June.
- Lowest average consumption month: November.

**Maximum power demand:**

- Average daily maximum demand: 211,324.49 MW.
- Historical maximum: 270,820 MW.
- Historical minimum: 145,478 MW.
- Highest average demand month: June.
- Lowest average demand month: November.

These are descriptive statistics from the selected historical period,
not future forecast values.

---

## Forecasting Methodology

Two forecasting approaches were evaluated.

### 1. Weekly Seasonal Naive Baseline

The baseline repeats the most recent seven daily observations
to forecast the following days.

It provides a simple benchmark for weekly demand patterns.

### 2. SARIMAX

The primary statistical model uses Statsmodels SARIMAX.

Model configuration:

| Parameter | Value |
|---|---|
| Model | SARIMAX |
| Order | (1, 1, 1) |
| Seasonal order | (1, 0, 1, 7) |
| Weekly seasonal period | 7 days |
| Annual Fourier harmonics | 3 |
| Additional feature | Linear time trend |

Annual Fourier features represent longer-term yearly seasonality.

### Model Evaluation

Chronological holdout validation was used.

| Evaluation property | Value |
|---|---|
| Total observations | 1,826 |
| Training observations | 1,791 |
| Testing observations | 35 |
| Training end | 2026-11-22 |
| Testing start | 2026-11-23 |
| Testing end | 2026-12-27 |

No random train-test split was used.

### Evaluation Metrics

| Model | MAE (MW) | RMSE (MW) | MAPE |
|---|---:|---:|---:|
| Weekly Seasonal Naive | 13,170.91 | 14,831.06 | 5.41% |
| SARIMAX | 5,814.22 | 7,155.66 | 2.41% |

SARIMAX achieved lower error across all three evaluation metrics.

It reduced MAE by approximately 55.86% compared with the baseline.

**Selected model: SARIMAX**

Note: The reported metrics represent one 35-day chronological
holdout evaluation. They should not be interpreted as a guarantee
of future forecasting accuracy.

---

## January 2027 Power Demand Forecast

The selected SARIMAX model was refitted using all 1,826 historical
observations through December 27, 2026.

The forecasting pipeline generated a 35-day forecast path,
covering December 28, 2026 through January 31, 2027.

The final January report contains 31 daily predictions.

### Forecast Results

| Metric | Forecast |
|---|---:|
| Forecast period | 01-31 January 2027 |
| Forecast observations | 31 |
| Average daily maximum demand | 246,229.11 MW |
| Highest forecast | 249,473.89 MW |
| Highest forecast date | 15 January 2027 |
| Lowest forecast | 239,786.08 MW |

### Forecast Uncertainty

The model also produces 95% confidence intervals for daily forecasts.

Average of the daily lower confidence bounds:
172,215.51 MW.

Average of the daily upper confidence bounds:
320,242.72 MW.

These figures are averages of the daily interval bounds,
not a confidence interval for the monthly average.

Forecast intervals widen over the forecast horizon, indicating
increasing uncertainty at longer lead times.

These are model-generated forecasts, not observed January 2027
electricity demand.

---

## Streamlit Dashboard

The EnergyForecast AI dashboard provides four interactive sections.

### 1. Overview

- Historical demand indicators.
- January 2027 forecast KPIs.
- Model performance summary.
- Historical demand overview.

### 2. Power Demand Forecast

- Daily January 2027 forecasts.
- 95% confidence intervals.
- Forecast data table.
- Maximum, minimum and average forecast indicators.

### 3. Model Performance

- SARIMAX versus seasonal-naive comparison.
- MAE, RMSE and MAPE.
- Actual versus predicted demand.
- Chronological validation results.

### 4. Historical Analysis

- Five-year demand trends.
- Monthly demand analysis.
- Weekly consumption patterns.
- Data-quality and imputation statistics.

The dashboard reads precomputed CSV and JSON artifacts.
It does not retrain the forecasting model on application startup.

---

## Project Structure

```text
EnergyForecast-AI-Growfinix/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── data/
│   ├── raw/
│   │   └── india_power_demand.csv
│   │
│   └── processed/
│       ├── india_daily_energy_5y.csv
│       ├── india_daily_power_demand_5y.csv
│       ├── monthly_energy_summary.csv
│       └── monthly_power_demand_summary.csv
│
├── src/
│   ├── prepare_data.py
│   ├── eda.py
│   ├── prepare_demand_data.py
│   ├── eda_demand.py
│   ├── train_forecast.py
│   └── forecast_january.py
│
├── models/
│   └── sarimax_power_demand.pkl
│
└── results/
    ├── figures/
    ├── model_metrics.csv
    ├── model_evaluation_predictions.csv
    ├── january_2027_power_demand_forecast.csv
    ├── forecast_path_dec28_2026_to_jan31_2027.csv
    └── forecast_summary.json
```

---

## Installation and Usage

### Prerequisites

- Python 3.14.4 (development environment)
- Git
- pip

### 1. Clone the repository

```bash
git clone https://github.com/sudharsan-T-code/EnergyForecast-AI-Growfinix.git
cd EnergyForecast-AI-Growfinix
```

### 2. Create a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Run the dashboard

```bash
streamlit run app.py
```

Open http://localhost:8501 in your browser.

### 5. Reproduce the forecasting pipeline

Run these scripts in order:

```bash
python src/prepare_data.py
python src/eda.py
python src/prepare_demand_data.py
python src/eda_demand.py
python src/train_forecast.py
python src/forecast_january.py
```

The raw dataset must be available at `data/raw/india_power_demand.csv`.

---

## Streamlit Community Cloud Deployment

The dashboard can be deployed using Streamlit Community Cloud.

1. Push the project to GitHub.
2. Visit https://share.streamlit.io/.
3. Select the EnergyForecast-AI-Growfinix repository.
4. Select the `main` branch.
5. Set the main file to `app.py`.
6. Configure the Python version.
7. Deploy the application.

---

## Limitations

- Forecasting uses historical daily electricity demand.
- Evaluation uses one chronological 35-day holdout.
- Only one SARIMAX configuration was evaluated.
- Weather, holidays and festival-related effects are not included.
- Forecast uncertainty increases with the prediction horizon.
- Historical observations end on December 27, 2026.

This project is intended for educational and analytical purposes,
not operational electricity-grid dispatch.

---

## Project Information

| Field | Details |
|---|---|
| Organization | Growfinix Technology |
| Internship | Machine Learning Internship |
| Internship Month | Month 1 |
| Task | Task 5 — Energy / Power Consumption Forecasting |
| Project | EnergyForecast AI |
| Developer | Sudharsan Thirumurugan |
| GitHub | sudharsan-T-code |

---

## Acknowledgements

- NLDC / GRID-INDIA for daily Power System Position reports.
- Grid-Sentinel for dataset compilation and methodology.
- Statsmodels for SARIMAX forecasting.
- Streamlit and Plotly for interactive visualization.

---
