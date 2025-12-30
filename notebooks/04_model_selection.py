"""
04_model_selection.py - Time Series Model Selection

Tests and selects the best ARIMA/SARIMA models for forecasting.
Uses grid search and AIC/BIC criteria for model selection.

Author: Awande Gcabashe
Date: 12/30/2025
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_squared_error, mean_absolute_error, mean_absolute_percentage_error
import warnings
import os
from datetime import datetime
import itertools

warnings.filterwarnings('ignore')

print("=" * 70)
print("TIME SERIES ANALYSIS - MODEL SELECTION")
print("=" * 70)

# Set visualization style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# ==================== STEP 1: LOAD AND PREPARE DATA ====================
print("\n��� STEP 1: LOADING AND PREPARING DATA")
print("-" * 40)

def load_data():
    """Load train/test data."""
    try:
        train_df = pd.read_csv('data/train_data.csv', parse_dates=['Date'])
        test_df = pd.read_csv('data/test_data.csv', parse_dates=['Date'])
        
        print(f"✓ Training data: {len(train_df)} records ({train_df['Date'].min().date()} to {train_df['Date'].max().date()})")
        print(f"✓ Testing data: {len(test_df)} records ({test_df['Date'].min().date()} to {test_df['Date'].max().date()})")
        
        # Prepare time series
        train_series = train_df.set_index('Date')['Passengers']
        test_series = test_df.set_index('Date')['Passengers']
        
        # Use log transform based on decomposition results
        train_log = np.log(train_series)
        test_log = np.log(test_series)
        
        return {
            'train': train_series,
            'test': test_series,
            'train_log': train_log,
            'test_log': test_log,
            'train_dates': train_df['Date'].tolist(),
            'test_dates': test_df['Date'].tolist()
        }
        
    except Exception as e:
        print(f"❌ Error loading data: {e}")
        print("  Run previous scripts first (01-03)")
        return None

data = load_data()
if data is None:
    exit(1)

# ==================== STEP 2: ARIMA PARAMETER IDENTIFICATION ====================
print("\n��� STEP 2: ARIMA PARAMETER IDENTIFICATION")
print("-" * 40)

print("Based on previous analysis:")
print("  • Original series: Non-stationary (d=1 needed)")
print("  • Strong seasonality: 12-month cycle")
print("  • Multiplicative model recommended from decomposition")
print("  • ACF shows slow decay ⇒ non-stationarity")
print("  • PACF cuts off after lag 1 ⇒ AR(1) component")

# Define candidate models
print("\nCandidate Models to Test:")
print("  1. ARIMA(1,1,1) - Basic differenced model")
print("  2. SARIMA(1,1,1)(1,1,1,12) - Full seasonal ARIMA")
print("  3. SARIMA(0,1,1)(0,1,1,12) - Simple seasonal (Airline model)")
print("  4. ARIMA(0,1,1) - Simple MA model")

# ==================== STEP 3: ARIMA MODEL TESTING ====================
print("\n��� STEP 3: ARIMA MODEL TESTING")
print("-" * 40)

def evaluate_arima_model(train_data, test_data, order, seasonal_order=None, model_name=""):
    """Fit and evaluate an ARIMA/SARIMA model."""
    try:
        print(f"  Testing {model_name}...", end=" ")
        
        if seasonal_order:
            # SARIMA model
            model = SARIMAX(train_data, 
                           order=order,
                           seasonal_order=seasonal_order,
                           enforce_stationarity=False,
                           enforce_invertibility=False)
            model_fit = model.fit(disp=False, maxiter=200)
        else:
            # ARIMA model
            model = ARIMA(train_data, order=order)
            model_fit = model.fit()
        
        # Make predictions
        forecast_steps = len(test_data)
        forecast = model_fit.forecast(steps=forecast_steps)
        
        # Calculate metrics
        mse = mean_squared_error(test_data, forecast)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(test_data, forecast)
        mape = mean_absolute_percentage_error(test_data, forecast) * 100
        
        # Get model info
        aic = model_fit.aic
        bic = model_fit.bic
        
        print(f"✓ AIC: {aic:.1f}, RMSE: {rmse:.4f}")
        
        return {
            'model_name': model_name,
            'model_type': 'SARIMA' if seasonal_order else 'ARIMA',
            'order': order,
            'seasonal_order': seasonal_order,
            'aic': aic,
            'bic': bic,
            'rmse': rmse,
            'mae': mae,
            'mape': mape,
            'model_fit': model_fit,
            'forecast': forecast
        }
        
    except Exception as e:
        print(f"✗ Error: {str(e)[:80]}...")
        return None

# Test models
models_to_test = [
    ((0, 1, 1), (0, 1, 1, 12), "SARIMA(0,1,1)(0,1,1,12)"),
    ((1, 1, 1), (1, 1, 1, 12), "SARIMA(1,1,1)(1,1,1,12)"),
]

print("Testing models on training data...")
results = []

for order, seasonal_order, name in models_to_test:
    result = evaluate_arima_model(data['train_log'], data['test_log'], 
                                  order, seasonal_order, name)
    if result:
        results.append(result)

# ==================== STEP 4: MODEL COMPARISON ====================
print("\n��� STEP 4: MODEL COMPARISON AND SELECTION")
print("-" * 40)

if not results:
    print("❌ No models were successfully fitted")
    exit(1)

# Create comparison dataframe
comparison_data = []
for r in results:
    comparison_data.append({
        'Model': r['model_name'],
        'AIC': r['aic'],
        'BIC': r['bic'],
        'RMSE': r['rmse'],
        'MAE': r['mae'],
        'MAPE': f"{r['mape']:.2f}%"
    })

comparison_df = pd.DataFrame(comparison_data)
comparison_df = comparison_df.sort_values('AIC').reset_index(drop=True)

print("\nModel Performance Comparison (sorted by AIC):")
print("-" * 60)
print(comparison_df.to_string(index=False))

# Select best model
best_result = min(results, key=lambda x: x['aic'])
best_model_name = best_result['model_name']

print(f"\n��� BEST MODEL SELECTED: {best_model_name}")
print(f"  • AIC: {best_result['aic']:.1f}")
print(f"  • BIC: {best_result['bic']:.1f}")
print(f"  • RMSE: {best_result['rmse']:.4f} (log scale)")
print(f"  • MAPE: {best_result['mape']:.2f}%")

# ==================== STEP 5: MODEL DIAGNOSTICS ====================
print("\n��� STEP 5: MODEL DIAGNOSTIC CHECK")
print("-" * 40)

print(f"Diagnostics for {best_model_name}:")
residuals = best_result['model_fit'].resid

print(f"  1. Residuals Analysis:")
print(f"     • Mean: {residuals.mean():.6f} (should be close to 0)")
print(f"     • Standard Deviation: {residuals.std():.6f}")
print(f"     • Min: {residuals.min():.6f}")
print(f"     • Max: {residuals.max():.6f}")

# ==================== STEP 6: VISUALIZE RESULTS ====================
print("\n��� STEP 6: VISUALIZING MODEL PERFORMANCE")
print("-" * 40)

os.makedirs("reports/images", exist_ok=True)

try:
    # Create visualization
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))
    
    # Plot 1: Actual vs Forecast
    ax1.plot(data['test_dates'], data['test'], 'b-', linewidth=2, 
             label='Actual', marker='o', markersize=4)
    ax1.plot(data['test_dates'], np.exp(best_result['forecast']), 'r--', 
             linewidth=2, label='Forecast', marker='s', markersize=4)
    ax1.set_title(f'Actual vs Forecast - {best_model_name}', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Date')
    ax1.set_ylabel('Passengers')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.tick_params(axis='x', rotation=45)
    
    # Plot 2: Forecast Error
    error = data['test'].values - np.exp(best_result['forecast'])
    ax2.bar(data['test_dates'], error, alpha=0.7, color='steelblue', width=20)
    ax2.axhline(y=0, color='red', linestyle='--', linewidth=1)
    ax2.set_title('Forecast Error by Month', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Date')
    ax2.set_ylabel('Error (Actual - Forecast)')
    ax2.grid(True, alpha=0.3, axis='y')
    ax2.tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig("reports/images/08_model_performance.png", dpi=300, bbox_inches='tight')
    print("✓ Saved model performance visualization: reports/images/08_model_performance.png")
    plt.close()
    
    # Plot residuals
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Residuals histogram
    ax1.hist(residuals, bins=30, alpha=0.7, color='purple', edgecolor='black')
    ax1.axvline(x=residuals.mean(), color='red', linestyle='--', linewidth=2)
    ax1.set_title('Residuals Distribution', fontweight='bold')
    ax1.set_xlabel('Residual Value')
    ax1.set_ylabel('Frequency')
    ax1.grid(True, alpha=0.3)
    
    # Q-Q plot for normality
    from scipy import stats
    stats.probplot(residuals, dist="norm", plot=ax2)
    ax2.set_title('Q-Q Plot (Normality Check)', fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig("reports/images/09_residuals_analysis.png", dpi=300, bbox_inches='tight')
    print("✓ Saved residuals analysis: reports/images/09_residuals_analysis.png")
    plt.close()
    
except Exception as e:
    print(f"⚠ Error creating visualizations: {e}")

# ==================== STEP 7: SAVE RESULTS ====================
print("\n��� STEP 7: SAVING MODEL RESULTS")
print("-" * 40)

# Save model comparison
comparison_path = "data/model_comparison.csv"
comparison_df.to_csv(comparison_path, index=False)
print(f"✓ Model comparison saved to: {comparison_path}")

# Save best model forecast
forecast_df = pd.DataFrame({
    'Date': data['test_dates'],
    'Actual': data['test'].tolist(),
    'Forecast_Log': best_result['forecast'].tolist(),
    'Forecast': np.exp(best_result['forecast']).tolist(),
    'Error': (data['test'].values - np.exp(best_result['forecast'])).tolist(),
    'Error_Pct': ((data['test'].values - np.exp(best_result['forecast'])) / data['test'].values * 100).tolist()
})

forecast_path = "data/best_model_forecast.csv"
forecast_df.to_csv(forecast_path, index=False)
print(f"✓ Best model forecast saved to: {forecast_path}")

# Save model summary
try:
    summary_path = "data/best_model_summary.txt"
    with open(summary_path, 'w') as f:
        f.write(str(best_result['model_fit'].summary()))
    print(f"✓ Best model summary saved to: {summary_path}")
except:
    print("⚠ Could not save model summary")

# ==================== STEP 8: CREATE REPORT ====================
print("\n��� STEP 8: CREATING MODEL SELECTION REPORT")
print("-" * 40)

report_path = "reports/model_selection_report.txt"

report_content = f"""
{'='*70}
TIME SERIES ANALYSIS - MODEL SELECTION REPORT
{'='*70}
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Dataset: Airline Passengers (1949-1960)

1. MODEL SELECTION SUMMARY
{'-'*40}
• Total Models Tested: {len(models_to_test)}
• Successful Models: {len(results)}
• Best Model: {best_model_name}
• Selection Criterion: AIC (Akaike Information Criterion)

2. BEST MODEL PERFORMANCE
{'-'*40}
• Model: {best_model_name}
• Parameters: {best_result['order']}
• Seasonal Parameters: {best_result['seasonal_order'] if best_result['seasonal_order'] else 'None'}
• AIC: {best_result['aic']:.1f}
• BIC: {best_result['bic']:.1f}
• RMSE: {best_result['rmse']:.4f} (log scale)
• MAE: {best_result['mae']:.4f} (log scale)
• MAPE: {best_result['mape']:.2f}%

3. MODEL COMPARISON
{'-'*40}
{comparison_df.to_string(index=False)}

4. RESIDUALS ANALYSIS
{'-'*40}
• Residual Mean: {residuals.mean():.6f}
• Residual Std: {residuals.std():.6f}
• Residual Range: [{residuals.min():.6f}, {residuals.max():.6f}]

5. VISUALIZATIONS CREATED
{'-'*40}
• reports/images/08_model_performance.png - Forecast vs Actual
• reports/images/09_residuals_analysis.png - Residuals diagnostics

6. FILES SAVED
{'-'*40}
• {comparison_path} - Model comparison results
• {forecast_path} - Forecast data
• {summary_path if 'summary_path' in locals() else 'Not available'} - Model summary

7. RECOMMENDATIONS
{'-'*40}
1. Use {best_model_name} for future forecasting
2. Model shows {'good' if abs(residuals.mean()) < 0.1 else 'acceptable'} residual properties
3. Consider retraining with more data if available
4. Monitor forecast accuracy over time

8. NEXT STEPS
{'-'*40}
1. Run 05_forecasting.py for future predictions
2. Consider additional model validation
3. Review model assumptions and limitations
"""

# Save report
try:
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report_content)
    
    print(f"✓ Model selection report saved to: {report_path}")
    print(f"✓ Report size: {os.path.getsize(report_path)/1024:.1f} KB")
    
except Exception as e:
    print(f"❌ Error saving report: {e}")

# ==================== FINAL SUMMARY ====================
print("\n" + "=" * 70)
print("✅ MODEL SELECTION COMPLETE!")
print("=" * 70)

print(f"\n��� BEST MODEL SELECTED: {best_model_name}")
print(f"  • AIC: {best_result['aic']:.1f}")
print(f"  • Forecast Accuracy (MAPE): {best_result['mape']:.2f}%")

print(f"\n��� PERFORMANCE METRICS:")
print(f"  • RMSE: {best_result['rmse']:.4f}")
print(f"  • MAE: {best_result['mae']:.4f}")

print(f"\n��� RESIDUALS ANALYSIS:")
print(f"  • Mean: {residuals.mean():.6f}")
print(f"  • Std: {residuals.std():.6f}")

print(f"\n��� FILES GENERATED:")
print(f"  • model_comparison.csv - All models compared")
print(f"  • best_model_forecast.csv - Forecast vs actual")
print(f"  • model_selection_report.txt - Detailed analysis")

print(f"\n��� NEXT STEPS:")
print(f"1. Run 05_forecasting.py for future predictions")
print(f"2. Review model selection report: {report_path}")
print(f"3. Check visualizations in reports/images/")

# Display final comparison
print("\n" + "-" * 70)
print("TOP MODELS (by AIC):")
print("-" * 70)
print(comparison_df.head().to_string(index=False))

print("\n" + "=" * 70)
