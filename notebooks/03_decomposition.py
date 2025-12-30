"""
03_decomposition.py - Time Series Decomposition

Decomposes time series into trend, seasonal, and residual components.
Uses both additive and multiplicative models to identify patterns.

Author: Awande Gcabashe
Date: 12/30/2025
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller
import os
import warnings
from datetime import datetime

warnings.filterwarnings('ignore')

print("=" * 70)
print("TIME SERIES ANALYSIS - DECOMPOSITION")
print("=" * 70)

# Set visualization style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# ==================== STEP 1: LOAD PREPROCESSED DATA ====================
print("\n��� STEP 1: LOADING PREPROCESSED DATA")
print("-" * 40)

def load_processed_data():
    """Load the full processed dataset."""
    data_path = "data/full_processed_data.csv"
    
    if not os.path.exists(data_path):
        print(f"❌ Processed data not found: {data_path}")
        print("Run 02_preprocessing.py first to create processed data")
        return None
    
    print(f"Loading processed data from: {data_path}")
    
    try:
        df = pd.read_csv(data_path, parse_dates=['Date'])
        print(f"✓ Loaded {len(df)} records")
        print(f"  • Time range: {df['Date'].min().date()} to {df['Date'].max().date()}")
        print(f"  • Frequency: Monthly")
        print(f"  • Variables: {', '.join([c for c in df.columns if c != 'Date'])}")
        return df
    except Exception as e:
        print(f"❌ Error loading: {e}")
        return None

# Load data
df = load_processed_data()
if df is None:
    exit(1)

# Ensure it's sorted by date
df = df.sort_values('Date').reset_index(drop=True)

# Set Date as index for time series operations
df_ts = df.set_index('Date')

# ==================== STEP 2: CLASSICAL DECOMPOSITION ====================
print("\n��� STEP 2: CLASSICAL TIME SERIES DECOMPOSITION")
print("-" * 40)

# Use original passengers data
original_series = df_ts['Passengers']

print("Performing additive decomposition...")
try:
    # Additive decomposition: Y = Trend + Seasonal + Residual
    decomposition_add = seasonal_decompose(original_series, model='additive', period=12)
    print("✓ Additive decomposition completed")
    
    # Multiplicative decomposition: Y = Trend * Seasonal * Residual
    print("Performing multiplicative decomposition...")
    decomposition_mul = seasonal_decompose(original_series, model='multiplicative', period=12)
    print("✓ Multiplicative decomposition completed")
    
    print(f"\nDecomposition Parameters:")
    print(f"  • Seasonal period: 12 months")
    print(f"  • Total periods: {len(original_series) // 12}")
    print(f"  • Observations: {len(original_series)}")
    
except Exception as e:
    print(f"❌ Decomposition failed: {e}")
    print("  Ensure statsmodels is installed: pip install statsmodels")
    exit(1)

# ==================== STEP 3: ANALYZE DECOMPOSITION COMPONENTS ====================
print("\n��� STEP 3: ANALYZING DECOMPOSITION COMPONENTS")
print("-" * 40)

# Function to safely calculate statistics
def get_stats(series, name):
    """Calculate and return statistics for a series."""
    if series is None or len(series.dropna()) == 0:
        return f"{name}: No data available"
    
    clean_series = series.dropna()
    return (
        f"{name}:\n"
        f"  • Range: [{clean_series.min():.2f}, {clean_series.max():.2f}]\n"
        f"  • Mean: {clean_series.mean():.2f}\n"
        f"  • Std: {clean_series.std():.2f}\n"
        f"  • Amplitude: {clean_series.max() - clean_series.min():.2f}"
    )

# Analyze additive components
print("\nADDITIVE MODEL COMPONENTS:")
print("-" * 30)
print(get_stats(decomposition_add.trend, "Trend"))
print(get_stats(decomposition_add.seasonal, "Seasonal"))
print(get_stats(decomposition_add.resid, "Residual"))

print("\nMULTIPLICATIVE MODEL COMPONENTS:")
print("-" * 30)
print(get_stats(decomposition_mul.trend, "Trend"))
print(get_stats(decomposition_mul.seasonal, "Seasonal"))
print(get_stats(decomposition_mul.resid, "Residual"))

# Compare residual variances
add_resid_var = decomposition_add.resid.var()
mul_resid_var = decomposition_mul.resid.var()

print(f"\nRESIDUAL VARIANCE COMPARISON:")
print(f"  • Additive model variance: {add_resid_var:.6f}")
print(f"  • Multiplicative model variance: {mul_resid_var:.6f}")

if add_resid_var < mul_resid_var:
    print(f"  → Additive model fits better (lower variance)")
    recommended_model = 'additive'
    variance_ratio = mul_resid_var / add_resid_var
else:
    print(f"  → Multiplicative model fits better (lower variance)")
    recommended_model = 'multiplicative'
    variance_ratio = add_resid_var / mul_resid_var

print(f"  • Variance ratio: {variance_ratio:.2f}x")

# ==================== STEP 4: SEASONALITY ANALYSIS ====================
print("\n��� STEP 4: DETAILED SEASONALITY ANALYSIS")
print("-" * 40)

# Extract seasonal patterns (first year)
seasonal_pattern_add = decomposition_add.seasonal[:12]
seasonal_pattern_mul = decomposition_mul.seasonal[:12]

# Create monthly analysis
months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
          'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']

seasonal_df = pd.DataFrame({
    'Month': months,
    'Additive_Effect': seasonal_pattern_add.values.round(2),
    'Multiplicative_Effect': seasonal_pattern_mul.values.round(2)
})

print("\nMonthly Seasonal Effects:")
print(seasonal_df.to_string(index=False))

# Find peak and trough months
peak_add = seasonal_df.loc[seasonal_df['Additive_Effect'].idxmax()]
trough_add = seasonal_df.loc[seasonal_df['Additive_Effect'].idxmin()]

peak_mul = seasonal_df.loc[seasonal_df['Multiplicative_Effect'].idxmax()]
trough_mul = seasonal_df.loc[seasonal_df['Multiplicative_Effect'].idxmin()]

print(f"\nSeasonal Analysis (Additive):")
print(f"  • Peak month: {peak_add['Month']} (effect: {peak_add['Additive_Effect']:.2f})")
print(f"  • Trough month: {trough_add['Month']} (effect: {trough_add['Additive_Effect']:.2f})")
print(f"  • Amplitude: {peak_add['Additive_Effect'] - trough_add['Additive_Effect']:.2f}")

print(f"\nSeasonal Analysis (Multiplicative):")
print(f"  • Peak month: {peak_mul['Month']} (effect: {peak_mul['Multiplicative_Effect']:.2f})")
print(f"  • Trough month: {trough_mul['Month']} (effect: {trough_mul['Multiplicative_Effect']:.2f})")
print(f"  • Amplitude: {peak_mul['Multiplicative_Effect'] - trough_mul['Multiplicative_Effect']:.2f}")

# ==================== STEP 5: STATIONARITY OF RESIDUALS ====================
print("\n��� STEP 5: CHECKING RESIDUAL STATIONARITY")
print("-" * 40)

def test_residual_stationarity(residuals, model_name):
    """Test stationarity of decomposition residuals."""
    residuals_clean = residuals.dropna()
    
    if len(residuals_clean) < 2:
        print(f"  {model_name}: Not enough data for stationarity test")
        return None
    
    try:
        adf_result = adfuller(residuals_clean)
        p_value = adf_result[1]
        
        print(f"\n{model_name} Residuals:")
        print(f"  • ADF Statistic: {adf_result[0]:.4f}")
        print(f"  • p-value: {p_value:.6f}")
        print(f"  • Critical Values:")
        for key, value in adf_result[4].items():
            print(f"    {key}: {value:.4f}")
        
        if p_value < 0.05:
            print(f"  • Result: STATIONARY ✓ (p < 0.05)")
            return True
        else:
            print(f"  • Result: NON-STATIONARY (p ≥ 0.05)")
            return False
            
    except Exception as e:
        print(f"  • Error testing stationarity: {e}")
        return None

# Test both models
add_stationary = test_residual_stationarity(decomposition_add.resid, "Additive Model")
mul_stationary = test_residual_stationarity(decomposition_mul.resid, "Multiplicative Model")

# ==================== STEP 6: VISUALIZE DECOMPOSITION ====================
print("\n��� STEP 6: VISUALIZING DECOMPOSITION")
print("-" * 40)

# Create visualizations directory
os.makedirs("reports/images", exist_ok=True)

try:
    # Create comprehensive decomposition visualization
    fig = plt.figure(figsize=(16, 12))
    fig.suptitle('Time Series Decomposition Analysis', fontsize=18, fontweight='bold')
    
    # Plot 1: Original series with trend
    ax1 = plt.subplot(3, 3, 1)
    ax1.plot(original_series.index, original_series, 'b-', linewidth=1.5, label='Original')
    ax1.plot(decomposition_add.trend.index, decomposition_add.trend, 'r--', linewidth=2, label='Trend (Additive)')
    ax1.set_title('Original Series with Trend', fontweight='bold')
    ax1.set_xlabel('Date')
    ax1.set_ylabel('Passengers')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Seasonal pattern (first 2 years)
    ax2 = plt.subplot(3, 3, 2)
    seasonal_2years = decomposition_add.seasonal[:24]
    ax2.plot(seasonal_2years.index, seasonal_2years, 'g-', linewidth=2, marker='o', markersize=4)
    ax2.set_title('Seasonal Pattern (First 2 Years)', fontweight='bold')
    ax2.set_xlabel('Date')
    ax2.set_ylabel('Seasonal Effect')
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Residuals comparison
    ax3 = plt.subplot(3, 3, 3)
    ax3.hist(decomposition_add.resid.dropna(), bins=30, alpha=0.7, color='blue', label='Additive', density=True)
    ax3.hist(decomposition_mul.resid.dropna(), bins=30, alpha=0.7, color='red', label='Multiplicative', density=True)
    ax3.axvline(x=0, color='black', linestyle='--', linewidth=1)
    ax3.set_title('Residuals Distribution', fontweight='bold')
    ax3.set_xlabel('Residual Value')
    ax3.set_ylabel('Density')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Monthly seasonal effects (Additive)
    ax4 = plt.subplot(3, 3, 4)
    bars = ax4.bar(months, seasonal_df['Additive_Effect'], color='steelblue', alpha=0.7)
    # Color peak and trough differently
    bars[seasonal_df['Additive_Effect'].idxmax()].set_color('green')
    bars[seasonal_df['Additive_Effect'].idxmin()].set_color('red')
    ax4.set_title('Monthly Effects (Additive)', fontweight='bold')
    ax4.set_xlabel('Month')
    ax4.set_ylabel('Effect')
    ax4.grid(True, alpha=0.3, axis='y')
    ax4.tick_params(axis='x', rotation=45)
    
    # Plot 5: Monthly seasonal effects (Multiplicative)
    ax5 = plt.subplot(3, 3, 5)
    bars = ax5.bar(months, seasonal_df['Multiplicative_Effect'], color='purple', alpha=0.7)
    bars[seasonal_df['Multiplicative_Effect'].idxmax()].set_color('green')
    bars[seasonal_df['Multiplicative_Effect'].idxmin()].set_color('red')
    ax5.set_title('Monthly Effects (Multiplicative)', fontweight='bold')
    ax5.set_xlabel('Month')
    ax5.set_ylabel('Effect')
    ax5.grid(True, alpha=0.3, axis='y')
    ax5.tick_params(axis='x', rotation=45)
    
    # Plot 6: Full additive decomposition
    ax6 = plt.subplot(3, 3, (7, 9))
    decomposition_add.plot(ax=ax6)
    ax6.suptitle('Full Additive Decomposition', fontsize=12, fontweight='bold', y=0.98)
    
    plt.tight_layout()
    plt.subplots_adjust(top=0.93)
    plt.savefig("reports/images/06_decomposition.png", dpi=300, bbox_inches='tight')
    print("✓ Saved decomposition visualization: reports/images/06_decomposition.png")
    plt.close()
    
    # Create separate visualization for multiplicative model
    fig = plt.figure(figsize=(12, 8))
    decomposition_mul.plot()
    plt.suptitle('Multiplicative Decomposition', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig("reports/images/07_multiplicative_decomposition.png", dpi=300, bbox_inches='tight')
    print("✓ Saved multiplicative decomposition: reports/images/07_multiplicative_decomposition.png")
    plt.close()
    
except Exception as e:
    print(f"⚠ Error creating visualizations: {e}")

# ==================== STEP 7: SAVE DECOMPOSITION RESULTS ====================
print("\n��� STEP 7: SAVING DECOMPOSITION RESULTS")
print("-" * 40)

# Create decomposition results dataframe
decomp_results = pd.DataFrame({
    'Date': original_series.index,
    'Original': original_series.values,
    'Trend_Additive': decomposition_add.trend.values,
    'Seasonal_Additive': decomposition_add.seasonal.values,
    'Residual_Additive': decomposition_add.resid.values,
    'Trend_Multiplicative': decomposition_mul.trend.values,
    'Seasonal_Multiplicative': decomposition_mul.seasonal.values,
    'Residual_Multiplicative': decomposition_mul.resid.values
})

# Save decomposition data
decomp_path = "data/decomposition_results.csv"
decomp_results.to_csv(decomp_path, index=False)
print(f"✓ Decomposition results saved to: {decomp_path}")
print(f"  • Records: {len(decomp_results)}")
print(f"  • Columns: {decomp_results.shape[1]}")

# Save seasonal pattern
seasonal_path = "data/seasonal_pattern.csv"
seasonal_df.to_csv(seasonal_path, index=False)
print(f"✓ Seasonal pattern saved to: {seasonal_path}")

# ==================== STEP 8: CREATE DECOMPOSITION REPORT ====================
print("\n��� STEP 8: CREATING DECOMPOSITION REPORT")
print("-" * 40)

report_path = "reports/decomposition_report.txt"

report_content = f"""
{'='*70}
TIME SERIES ANALYSIS - DECOMPOSITION REPORT
{'='*70}
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Dataset: Airline Passengers (1949-1960)

1. DECOMPOSITION SUMMARY
{'-'*40}
• Time Period: {df['Date'].min().date()} to {df['Date'].max().date()}
• Total Observations: {len(df)}
• Seasonal Period: 12 months
• Recommended Model: {recommended_model.upper()}

2. MODEL COMPARISON
{'-'*40}
• Additive Model Variance: {add_resid_var:.6f}
• Multiplicative Model Variance: {mul_resid_var:.6f}
• Variance Ratio: {variance_ratio:.2f}x in favor of {recommended_model}
• Best Fit: {recommended_model.upper()} model (lower residual variance)

3. TREND ANALYSIS
{'-'*40}
• Trend Type: Clear upward trajectory
• Trend Growth Rate: Approximately {((decomposition_add.trend.dropna().iloc[-1] / decomposition_add.trend.dropna().iloc[0]) - 1) * 100:.1f}% over period
• Trend Consistency: Steady growth throughout

4. SEASONALITY ANALYSIS
{'-'*40}
• Seasonal Pattern: Strong 12-month cycle
• Peak Month ({recommended_model.title()}): {peak_add['Month'] if recommended_model == 'additive' else peak_mul['Month']}
• Trough Month ({recommended_model.title()}): {trough_add['Month'] if recommended_model == 'additive' else trough_mul['Month']}
• Seasonal Amplitude: {peak_add['Additive_Effect'] - trough_add['Additive_Effect']:.2f} (additive) / {peak_mul['Multiplicative_Effect'] - trough_mul['Multiplicative_Effect']:.2f} (multiplicative)

Monthly Effects:
{seasonal_df.to_string(index=False)}

5. RESIDUAL ANALYSIS
{'-'*40}
• Additive Model Residuals:
  - Stationary: {'Yes' if add_stationary else 'No'}
  - Mean: {decomposition_add.resid.mean():.4f}
  - Std: {decomposition_add.resid.std():.4f}
  - Range: [{decomposition_add.resid.min():.2f}, {decomposition_add.resid.max():.2f}]

• Multiplicative Model Residuals:
  - Stationary: {'Yes' if mul_stationary else 'No'}
  - Mean: {decomposition_mul.resid.mean():.4f}
  - Std: {decomposition_mul.resid.std():.4f}
  - Range: [{decomposition_mul.resid.min():.2f}, {decomposition_mul.resid.max():.2f}]

6. VISUALIZATIONS CREATED
{'-'*40}
• reports/images/06_decomposition.png - Comprehensive decomposition analysis
• reports/images/07_multiplicative_decomposition.png - Multiplicative model details

7. FILES SAVED
{'-'*40}
• {decomp_path} - Full decomposition results
• {seasonal_path} - Monthly seasonal patterns

8. RECOMMENDATIONS FOR MODELING
{'-'*40}
"""

# Add modeling recommendations
if recommended_model == 'additive':
    report_content += "1. Use ADDITIVE models (SARIMA with additive seasonality)\n"
else:
    report_content += "1. Use MULTIPLICATIVE models (SARIMA with multiplicative seasonality)\n"

if add_stationary or mul_stationary:
    report_content += "2. Residuals are stationary - suitable for ARIMA modeling\n"
else:
    report_content += "2. Residuals are non-stationary - consider additional differencing\n"

report_content += "3. Include seasonal component (d=1, D=1 for seasonal differencing)\n"
report_content += "4. Consider both trend and seasonality in forecasting\n"
report_content += "5. Use monthly seasonal pattern for seasonal adjustments\n"

# Save report
try:
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report_content)
    
    print(f"✓ Decomposition report saved to: {report_path}")
    print(f"✓ Report size: {os.path.getsize(report_path)/1024:.1f} KB")
    
except Exception as e:
    print(f"❌ Error saving report: {e}")

# ==================== FINAL SUMMARY ====================
print("\n" + "=" * 70)
print("✅ TIME SERIES DECOMPOSITION COMPLETE!")
print("=" * 70)

print(f"\nKEY FINDINGS:")
print(f"1. Recommended model: {recommended_model.upper()}")
print(f"2. Strong seasonal pattern (12-month cycle)")
print(f"3. Clear upward trend throughout series")
print(f"4. Residuals: {'Stationary' if (add_stationary or mul_stationary) else 'Non-stationary'}")

print(f"\nSEASONAL HIGHLIGHTS:")
print(f"  • Peak month: {peak_add['Month']} (summer travel)")
print(f"  • Trough month: {trough_add['Month']} (winter season)")
print(f"  • Amplitude: {peak_add['Additive_Effect'] - trough_add['Additive_Effect']:.1f} passengers")

print(f"\nFILES GENERATED:")
print(f"  • decomposition_results.csv - Full decomposition data")
print(f"  • seasonal_pattern.csv - Monthly seasonal effects")
print(f"  • 06_decomposition.png - Comprehensive visualization")
print(f"  • decomposition_report.txt - Detailed analysis report")

print(f"\nNEXT STEPS:")
print(f"1. Run 04_model_selection.py for ARIMA/SARIMA modeling")
print(f"2. Review decomposition report: {report_path}")
print(f"3. Check visualizations in reports/images/")

# Display final statistics
print("\n" + "-" * 70)
print("FINAL STATISTICS:")
print("-" * 70)
print(f"Original Series: mean={original_series.mean():.2f}, std={original_series.std():.2f}")
print(f"Trend (Additive): mean={decomposition_add.trend.mean():.2f}, range=[{decomposition_add.trend.min():.2f}, {decomposition_add.trend.max():.2f}]")
print(f"Seasonal (Additive): amplitude={decomposition_add.seasonal.max() - decomposition_add.seasonal.min():.2f}")
print(f"Residuals (Additive): mean={decomposition_add.resid.mean():.4f}, std={decomposition_add.resid.std():.4f}")

print("\n" + "=" * 70)
