"""
05_forecasting.py - Time Series Forecasting

Generates future forecasts using the selected best model.
Creates predictions for the next 24 months and analyzes forecast uncertainty.

Author: Awande Gcabashe
Date: 12/30/2025
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.statespace.sarimax import SARIMAX
import warnings
import os
from datetime import datetime, timedelta

warnings.filterwarnings('ignore')

print("=" * 70)
print("TIME SERIES ANALYSIS - FORECASTING")
print("=" * 70)

# Set visualization style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# ==================== STEP 1: LOAD ALL DATA ====================
print("\n��� STEP 1: LOADING DATA")
print("-" * 40)

# Load full dataset
full_df = pd.read_csv('data/full_processed_data.csv', parse_dates=['Date'])
full_series = full_df.set_index('Date')['Passengers']

print(f"✓ Full dataset: {len(full_df)} records")
print(f"  • Time range: {full_df['Date'].min().date()} to {full_df['Date'].max().date()}")

# Load best model info
try:
    forecast_df = pd.read_csv('data/best_model_forecast_fixed.csv', parse_dates=['Date'])
    print(f"✓ Best model forecasts loaded")
    print(f"  • Model: SARIMA(0,1,1)(0,1,1,12)")
    print(f"  • Test MAPE: {forecast_df['Error_Pct'].abs().mean():.2f}%")
except:
    print("⚠ Could not load model forecasts, using default model")

# ==================== STEP 2: RETRAIN MODEL ON FULL DATA ====================
print("\n��� STEP 2: TRAINING FINAL MODEL")
print("-" * 40)

# Use log transform on full data
full_log = np.log(full_series)

print("Training SARIMA(0,1,1)(0,1,1,12) on full dataset...")
model = SARIMAX(full_log,
                order=(0, 1, 1),
                seasonal_order=(0, 1, 1, 12),
                enforce_stationarity=False,
                enforce_invertibility=False)

model_fit = model.fit(disp=False, maxiter=200)
print("✓ Model trained successfully")
print(f"  • AIC: {model_fit.aic:.1f}")
print(f"  • BIC: {model_fit.bic:.1f}")

# ==================== STEP 3: GENERATE FUTURE FORECASTS ====================
print("\n��� STEP 3: GENERATING FUTURE FORECASTS")
print("-" * 40)

# Forecast next 24 months (2 years)
forecast_months = 24
print(f"Generating forecasts for next {forecast_months} months...")

# Generate forecasts with confidence intervals
forecast_result = model_fit.get_forecast(steps=forecast_months)
forecast_mean = forecast_result.predicted_mean
forecast_ci = forecast_result.conf_int()

# Convert from log scale back to original scale
forecast_values = np.exp(forecast_mean)
forecast_lower = np.exp(forecast_ci.iloc[:, 0])
forecast_upper = np.exp(forecast_ci.iloc[:, 1])

# Create future dates
last_date = full_series.index[-1]
future_dates = pd.date_range(start=last_date + pd.DateOffset(months=1), 
                             periods=forecast_months, 
                             freq='MS')

print(f"✓ Forecasts generated: {forecast_months} months")
print(f"  • From: {future_dates[0].date()}")
print(f"  • To: {future_dates[-1].date()}")

# ==================== STEP 4: ANALYZE FORECAST UNCERTAINTY ====================
print("\n��� STEP 4: ANALYZING FORECAST UNCERTAINTY")
print("-" * 40)

# Calculate forecast statistics
forecast_stats = pd.DataFrame({
    'Date': future_dates,
    'Forecast': forecast_values,
    'Lower_95': forecast_lower,
    'Upper_95': forecast_upper,
    'Uncertainty_Range': forecast_upper - forecast_lower,
    'Uncertainty_Pct': ((forecast_upper - forecast_lower) / forecast_values) * 100
})

print("Forecast Statistics:")
print(f"  • Average forecast: {forecast_values.mean():.0f} passengers")
print(f"  • Maximum forecast: {forecast_values.max():.0f} passengers")
print(f"  • Minimum forecast: {forecast_values.min():.0f} passengers")
print(f"  • Average uncertainty: ±{(forecast_stats['Uncertainty_Range'].mean()/2):.0f} passengers")
print(f"  • Average uncertainty: ±{forecast_stats['Uncertainty_Pct'].mean()/2:.1f}%")

# Growth analysis
total_growth = ((forecast_values[-1] / forecast_values[0]) - 1) * 100
monthly_growth = ((forecast_values[-1] / forecast_values[0]) ** (1/forecast_months) - 1) * 100

print(f"\nGrowth Analysis:")
print(f"  • Total 2-year growth: {total_growth:.1f}%")
print(f"  • Monthly growth rate: {monthly_growth:.1f}%")

# ==================== STEP 5: VISUALIZE FORECASTS ====================
print("\n��� STEP 5: VISUALIZING FORECASTS")
print("-" * 40)

os.makedirs("reports/images", exist_ok=True)

try:
    # Create comprehensive forecast visualization
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Airline Passengers - 2-Year Forecast Analysis', fontsize=18, fontweight='bold')
    
    # Plot 1: Historical data with forecasts
    ax1 = axes[0, 0]
    
    # Plot last 3 years of historical data
    historical_cutoff = full_series.index[-36]  # Last 3 years
    historical_recent = full_series[historical_cutoff:]
    
    ax1.plot(historical_recent.index, historical_recent.values, 'b-', 
             linewidth=2, label='Historical Data', marker='o', markersize=4)
    
    # Plot forecasts with confidence interval
    ax1.plot(future_dates, forecast_values, 'r-', linewidth=2, 
             label='Forecast', marker='s', markersize=4)
    ax1.fill_between(future_dates, forecast_lower, forecast_upper, 
                     color='red', alpha=0.2, label='95% Confidence Interval')
    
    ax1.set_title('Historical Data & Future Forecast', fontweight='bold')
    ax1.set_xlabel('Date')
    ax1.set_ylabel('Passengers (Thousands)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.tick_params(axis='x', rotation=45)
    
    # Plot 2: Forecast values only
    ax2 = axes[0, 1]
    bars = ax2.bar(range(len(forecast_values)), forecast_values, 
                   color='steelblue', alpha=0.7)
    
    # Color peaks
    peak_idx = forecast_values.argmax()
    trough_idx = forecast_values.argmin()
    bars[peak_idx].set_color('green')
    bars[trough_idx].set_color('orange')
    
    ax2.set_title('24-Month Forecast Values', fontweight='bold')
    ax2.set_xlabel('Months Ahead')
    ax2.set_ylabel('Passengers (Thousands)')
    ax2.set_xticks(range(0, 24, 3))
    ax2.set_xticklabels([f'M+{i}' for i in range(0, 24, 3)])
    ax2.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for i, (bar, value) in enumerate(zip(bars, forecast_values)):
        if i in [peak_idx, trough_idx, 0, 11, 23]:  # Label important points
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                    f'{value:.0f}', ha='center', va='bottom', fontsize=8)
    
    # Plot 3: Uncertainty analysis
    ax3 = axes[1, 0]
    months = [f'{date.month}/{date.year}' for date in future_dates]
    
    x_pos = np.arange(len(forecast_values))
    ax3.bar(x_pos, forecast_stats['Uncertainty_Range'], 
            bottom=forecast_stats['Lower_95'], 
            color='lightgray', alpha=0.5, label='Uncertainty Range')
    ax3.plot(x_pos, forecast_values, 'ro-', linewidth=2, markersize=4, label='Forecast')
    
    ax3.set_title('Forecast Uncertainty Analysis', fontweight='bold')
    ax3.set_xlabel('Forecast Period')
    ax3.set_ylabel('Passengers (Thousands)')
    ax3.set_xticks(x_pos[::3])
    ax3.set_xticklabels(months[::3], rotation=45)
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Seasonal pattern in forecast
    ax4 = axes[1, 1]
    
    # Extract seasonal pattern (first 12 months)
    seasonal_pattern = forecast_values[:12].values
    
    months_short = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                    'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    
    bars_seasonal = ax4.bar(months_short, seasonal_pattern, 
                           color='purple', alpha=0.7)
    
    # Color seasonal peak and trough
    bars_seasonal[seasonal_pattern.argmax()].set_color('green')
    bars_seasonal[seasonal_pattern.argmin()].set_color('orange')
    
    ax4.set_title('Seasonal Pattern in Forecast (Year 1)', fontweight='bold')
    ax4.set_xlabel('Month')
    ax4.set_ylabel('Passengers (Thousands)')
    ax4.grid(True, alpha=0.3, axis='y')
    
    # Add seasonal statistics
    seasonal_amplitude = seasonal_pattern.max() - seasonal_pattern.min()
    ax4.text(0.02, 0.98, f'Peak: {seasonal_pattern.max():.0f}\n'
                        f'Trough: {seasonal_pattern.min():.0f}\n'
                        f'Amplitude: {seasonal_amplitude:.0f}',
            transform=ax4.transAxes, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig("reports/images/10_forecast_analysis.png", dpi=300, bbox_inches='tight')
    print("✓ Saved forecast analysis visualization: reports/images/10_forecast_analysis.png")
    plt.close()
    
    # Additional plot: Forecast growth
    plt.figure(figsize=(10, 6))
    cumulative_growth = ((forecast_values / forecast_values[0]) - 1) * 100
    
    plt.plot(future_dates, cumulative_growth, 'g-', linewidth=2, marker='o')
    plt.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    plt.fill_between(future_dates, 0, cumulative_growth.where(cumulative_growth > 0), 
                     color='green', alpha=0.2)
    plt.fill_between(future_dates, 0, cumulative_growth.where(cumulative_growth < 0), 
                     color='red', alpha=0.2)
    
    plt.title('Cumulative Forecast Growth (%)', fontsize=14, fontweight='bold')
    plt.xlabel('Date')
    plt.ylabel('Growth (%)')
    plt.grid(True, alpha=0.3)
    plt.tick_params(axis='x', rotation=45)
    plt.tight_layout()
    plt.savefig("reports/images/11_forecast_growth.png", dpi=300, bbox_inches='tight')
    print("✓ Saved forecast growth visualization: reports/images/11_forecast_growth.png")
    plt.close()
    
except Exception as e:
    print(f"⚠ Error creating visualizations: {e}")

# ==================== STEP 6: SAVE FORECAST DATA ====================
print("\n��� STEP 6: SAVING FORECAST DATA")
print("-" * 40)

# Create comprehensive forecast dataframe
forecast_details = pd.DataFrame({
    'Date': future_dates,
    'Year': future_dates.year,
    'Month': future_dates.month,
    'Month_Name': future_dates.strftime('%B'),
    'Forecast_Passengers': forecast_values.round(0),
    'Lower_95_CI': forecast_lower.round(0),
    'Upper_95_CI': forecast_upper.round(0),
    'Uncertainty_Range': (forecast_upper - forecast_lower).round(0),
    'Uncertainty_Pct': ((forecast_upper - forecast_lower) / forecast_values * 100).round(1)
})

# Add growth calculations
forecast_details['Growth_vs_PriorMonth'] = forecast_details['Forecast_Passengers'].pct_change() * 100
forecast_details['Growth_vs_YearAgo'] = forecast_details['Forecast_Passengers'].pct_change(periods=12) * 100

# Save forecast data
forecast_path = "data/future_forecasts.csv"
forecast_details.to_csv(forecast_path, index=False)
print(f"✓ Future forecasts saved to: {forecast_path}")
print(f"  • Records: {len(forecast_details)}")
print(f"  • Time period: {future_dates[0].date()} to {future_dates[-1].date()}")

# Save summary statistics
summary_stats = {
    'total_forecast_periods': forecast_months,
    'average_passengers': forecast_values.mean(),
    'peak_passengers': forecast_values.max(),
    'trough_passengers': forecast_values.min(),
    'average_uncertainty_pct': forecast_stats['Uncertainty_Pct'].mean(),
    'total_growth_pct': total_growth,
    'monthly_growth_rate_pct': monthly_growth,
    'seasonal_amplitude': forecast_values[:12].max() - forecast_values[:12].min()
}

summary_df = pd.DataFrame([summary_stats])
summary_path = "data/forecast_summary.csv"
summary_df.to_csv(summary_path, index=False)
print(f"✓ Forecast summary saved to: {summary_path}")

# ==================== STEP 7: CREATE FORECAST REPORT ====================
print("\n��� STEP 7: CREATING FORECAST REPORT")
print("-" * 40)

report_path = "reports/forecasting_report.txt"

# Get key forecast insights
peak_month = forecast_details.loc[forecast_details['Forecast_Passengers'].idxmax()]
trough_month = forecast_details.loc[forecast_details['Forecast_Passengers'].idxmin()]
first_month = forecast_details.iloc[0]
last_month = forecast_details.iloc[-1]

report_content = f"""
{'='*80}
AIRLINE PASSENGERS - 2-YEAR FORECASTING REPORT
{'='*80}
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Model: SARIMA(0,1,1)(0,1,1,12) - "Airline Model"
Forecast Period: {forecast_months} months ({future_dates[0].date()} to {future_dates[-1].date()})

1. EXECUTIVE SUMMARY
{'-'*80}
• Expected average passengers: {forecast_values.mean():.0f} (thousands)
• Forecast uncertainty: ±{forecast_stats['Uncertainty_Pct'].mean()/2:.1f}%
• Total 2-year growth: {total_growth:.1f}%
• Monthly growth rate: {monthly_growth:.1f}%

2. KEY FORECAST POINTS
{'-'*80}
• Peak forecast: {peak_month['Forecast_Passengers']:.0f} passengers in {peak_month['Month_Name']} {peak_month['Year']}
• Trough forecast: {trough_month['Forecast_Passengers']:.0f} passengers in {trough_month['Month_Name']} {trough_month['Year']}
• Starting forecast: {first_month['Forecast_Passengers']:.0f} passengers in {first_month['Month_Name']} {first_month['Year']}
• Ending forecast: {last_month['Forecast_Passengers']:.0f} passengers in {last_month['Month_Name']} {last_month['Year']}

3. SEASONAL PATTERN ANALYSIS
{'-'*80}
• Seasonal amplitude: {summary_stats['seasonal_amplitude']:.0f} passengers
• Typical peak: Summer months (June-August)
• Typical trough: Winter months (November-February)
• Seasonal variation: Approximately {summary_stats['seasonal_amplitude']/forecast_values.mean()*100:.1f}% of average

4. UNCERTAINTY ASSESSMENT
{'-'*80}
• Average 95% confidence interval: ±{(forecast_stats['Uncertainty_Range'].mean()/2):.0f} passengers
• Uncertainty increases over time (standard for time series forecasts)
• Highest uncertainty in: {forecast_details.loc[forecast_details['Uncertainty_Range'].idxmax(), 'Month_Name']} {forecast_details.loc[forecast_details['Uncertainty_Range'].idxmax(), 'Year']}

5. MONTHLY FORECAST DETAILS (First 6 months)
{'-'*80}
{forecast_details.head(6).to_string(index=False)}

6. RECOMMENDATIONS FOR PLANNING
{'-'*80}
1. Plan for {total_growth:.1f}% growth over next 2 years
2. Expect seasonal peaks of {peak_month['Forecast_Passengers']:.0f} passengers
3. Maintain capacity for at least {forecast_upper.max():.0f} passengers (upper confidence bound)
4. Monitor actual vs forecast monthly for model recalibration
5. Consider external factors (economy, events) that may affect travel

7. MODEL PERFORMANCE
{'-'*80}
• Model: SARIMA(0,1,1)(0,1,1,12)
• AIC: {model_fit.aic:.1f}
• Training period: {full_df['Date'].min().date()} to {full_df['Date'].max().date()}
• Historical accuracy (test set): {forecast_df['Error_Pct'].abs().mean():.2f}% MAPE

8. FILES GENERATED
{'-'*80}
• {forecast_path} - Detailed monthly forecasts
• {summary_path} - Summary statistics
• reports/images/10_forecast_analysis.png - Comprehensive visualization
• reports/images/11_forecast_growth.png - Growth analysis

9. LIMITATIONS AND ASSUMPTIONS
{'-'*80}
• Assumes historical patterns continue
• Does not account for external shocks or events
• Uncertainty increases with forecast horizon
• Based on data up to {full_df['Date'].max().date()}

{'='*80}
END OF FORECAST REPORT
{'='*80}
"""

# Save report
try:
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report_content)
    
    print(f"✓ Forecasting report saved to: {report_path}")
    print(f"✓ Report size: {os.path.getsize(report_path)/1024:.1f} KB")
    
except Exception as e:
    print(f"❌ Error saving report: {e}")

# ==================== FINAL SUMMARY ====================
print("\n" + "=" * 70)
print("✅ FORECASTING COMPLETE!")
print("=" * 70)

print(f"\n��� 2-YEAR FORECAST GENERATED:")
print(f"  • Period: {future_dates[0].date()} to {future_dates[-1].date()}")
print(f"  • Average passengers: {forecast_values.mean():.0f}")
print(f"  • Total growth: {total_growth:.1f}%")

print(f"\n��� KEY INSIGHTS:")
print(f"  • Peak: {peak_month['Forecast_Passengers']:.0f} in {peak_month['Month_Name']}")
print(f"  • Trough: {trough_month['Forecast_Passengers']:.0f} in {trough_month['Month_Name']}")
print(f"  • Uncertainty: ±{forecast_stats['Uncertainty_Pct'].mean()/2:.1f}%")

print(f"\n��� FILES CREATED:")
print(f"  • future_forecasts.csv - Detailed monthly forecasts")
print(f"  • forecast_summary.csv - Summary statistics")
print(f"  • 10_forecast_analysis.png - Comprehensive visualization")
print(f"  • 11_forecast_growth.png - Growth analysis")
print(f"  • forecasting_report.txt - Complete report")

print(f"\n��� NEXT STEPS:")
print(f"1. Review forecast report: {report_path}")
print(f"2. Check visualizations in reports/images/")
print(f"3. Consider model deployment for ongoing forecasting")

print(f"\n��� SAMPLE FORECAST (First 3 months):")
sample = forecast_details.head(3)
for _, row in sample.iterrows():
    print(f"  • {row['Month_Name']} {row['Year']}: {row['Forecast_Passengers']:.0f} passengers (±{row['Uncertainty_Range']/2:.0f})")

print("\n" + "=" * 70)
