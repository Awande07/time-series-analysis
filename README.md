# Time Series Analysis: Airline Passengers Forecasting

![Python](https://img.shields.io/badge/Python-3.9-blue)
![Pandas](https://img.shields.io/badge/Pandas-2.3.1-green)
![Statsmodels](https://img.shields.io/badge/Statsmodels-0.14.0-orange)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.6.1-red)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

## ��� Project Overview

A comprehensive time series analysis and forecasting project using classical time series methods on airline passenger data (1949-1960). This project demonstrates complete time series workflow from exploration to forecasting using SARIMA models.

**Dataset**: Airline Passengers (International Airline Passengers, 1949-1960)
**Time Period**: 12 years (144 monthly observations)
**Forecast Horizon**: 24 months (1961-1962)
**Best Model**: SARIMA(0,1,1)(0,1,1,12) - "Airline Model"
**Model Accuracy**: 0.48% MAPE on test set

## ��� Business Problem

Accurate forecasting of airline passenger demand is crucial for:
- Capacity planning and resource allocation
- Revenue management and pricing strategies
- Operational efficiency and staffing
- Strategic planning and investment decisions

## ��� Project Structure
time-series-analysis/
├── data/ # Data files
│ ├── airline_passengers.csv # Original dataset
│ ├── full_processed_data.csv # Fully processed data
│ ├── train_data.csv # Training data (80%)
│ ├── test_data.csv # Testing data (20%)
│ ├── decomposition_results.csv # Trend/seasonal/residual components
│ ├── seasonal_pattern.csv # Monthly seasonal effects
│ ├── model_comparison.csv # Model performance comparison
│ ├── best_model_forecast.csv # Test set forecasts
│ ├── best_model_summary.txt # Model statistics
│ ├── future_forecasts.csv # 24-month future predictions
│ └── forecast_summary.csv # Forecast statistics
├── notebooks/ # Analysis scripts (run in order)
│ ├── 01_exploration.py # Data exploration & understanding
│ ├── 02_preprocessing.py # Data preprocessing & transformations
│ ├── 03_decomposition.py # Time series decomposition
│ ├── 04_model_selection.py # ARIMA/SARIMA model selection
│ ├── 05_forecasting.py # Future predictions generation
│ └── 06_executive_summary.py # Executive summary & dashboard
├── reports/ # Analysis reports
│ ├── images/ # Visualizations (12 images)
│ │ ├── 01_data_exploration.png # Initial data exploration
│ │ ├── 02_seasonality_analysis.png # Seasonal patterns
│ │ ├── 03_transformations.png # Time series transformations
│ │ ├── 04_acf_pacf.png # Autocorrelation analysis
│ │ ├── 05_train_test_split.png # Train/test split
│ │ ├── 06_decomposition.png # Time series decomposition
│ │ ├── 07_multiplicative_decomposition.png # Multiplicative model
│ │ ├── 08_model_performance.png # Model performance
│ │ ├── 09_residuals_analysis.png # Residuals analysis
│ │ ├── 10_forecast_analysis.png # Forecast analysis
│ │ ├── 11_forecast_growth.png # Forecast growth
│ │ └── 12_executive_dashboard.png # Executive dashboard
│ ├── data_exploration_report.txt # Initial data analysis
│ ├── preprocessing_report.txt # Data preparation summary
│ ├── decomposition_report.txt # Time series decomposition
│ ├── model_selection_report.txt # Model evaluation
│ ├── forecasting_report.txt # Future predictions
│ └── executive_summary_report.txt # Complete executive summary
├── requirements.txt # Python dependencies
├── download_data.py # Data download script
├── LICENSE # MIT License
└── README.md # This file

## ��� Methodology

### 1. **Data Exploration & Preprocessing**
- Loaded 144 monthly observations (1949-1960)
- Checked for missing values and outliers
- Applied transformations: Log, Square Root, Differencing
- Performed stationarity testing (ADF test)
- Created chronological train/test split (80%/20%)

### 2. **Time Series Decomposition**
- Applied both additive and multiplicative decomposition
- Identified clear upward trend and strong 12-month seasonality
- Multiplicative model preferred (335,541x better variance ratio)
- Peak: July (+63.83 passengers), Trough: November (-53.59 passengers)

### 3. **Model Selection & Evaluation**
- Tested multiple ARIMA/SARIMA models
- Selected SARIMA(0,1,1)(0,1,1,12) - "Airline Model"
- Achieved 0.48% MAPE on test set
- Model diagnostics: Stationary residuals, normally distributed errors

### 4. **Forecasting & Analysis**
- Generated 24-month forecasts (1961-1962)
- Calculated 95% confidence intervals
- Analyzed forecast uncertainty and growth patterns
- Created actionable business insights

## ��� Key Findings

### Time Series Characteristics:
- **Clear Upward Trend**: Steady growth throughout 12-year period
- **Strong Seasonality**: 12-month cycle with summer peaks, winter troughs
- **Multiplicative Pattern**: Seasonality proportional to trend level
- **Non-Stationary**: Required first and seasonal differencing

### Forecasting Results:
- **Average Forecast**: 547,000 passengers/month (1961-1962)
- **Peak Forecast**: 739,000 passengers (July 1962)
- **Trough Forecast**: 426,000 passengers (February 1961)
- **Total Growth**: 16.6% over 2 years
- **Monthly Growth Rate**: 0.6%
- **Uncertainty**: ±16.8% (95% confidence interval)

### Model Performance:
- **Best Model**: SARIMA(0,1,1)(0,1,1,12)
- **Test MAPE**: 0.48% (Excellent accuracy)
- **AIC Score**: -323.7 (Best among tested models)
- **Residuals**: Stationary with mean close to zero

## ��� Visualizations

![Executive Dashboard](reports/images/12_executive_dashboard.png)
*Executive Dashboard - Complete Analysis Summary*

![Forecast Analysis](reports/images/10_forecast_analysis.png)
*24-Month Forecast with Confidence Intervals*

![Time Series Decomposition](reports/images/06_decomposition.png)
*Trend, Seasonal, and Residual Components*

![Model Performance](reports/images/08_model_performance.png)
*Actual vs Forecast Comparison*

## ���️ Technical Implementation

### Dependencies
```bash
pandas==2.3.1
numpy==1.26.4
matplotlib==3.8.2
seaborn==0.12.2
statsmodels==0.14.0
scikit-learn==1.6.1
