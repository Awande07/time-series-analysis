"""
01_exploration.py - Time Series Data Exploration

Explores the Airline Passengers dataset, visualizes trends,
and performs initial time series analysis.

Author: Awande Gcabashe
Date: 12/30/2025
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import os
import warnings

warnings.filterwarnings('ignore')

print("=" * 70)
print("TIME SERIES ANALYSIS - DATA EXPLORATION")
print("=" * 70)

# Set visualization style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# ==================== STEP 1: LOAD DATA ====================
print("\n📁 STEP 1: LOADING DATASET")
print("-" * 40)

def load_dataset():
    """Load the Airline Passengers dataset."""
    data_path = "data/airline_passengers.csv"
    
    if not os.path.exists(data_path):
        print(f"❌ Dataset not found: {data_path}")
        print("Please download the dataset first.")
        print("Manual download: https://raw.githubusercontent.com/jbrownlee/Datasets/master/airline-passengers.csv")
        return None
    
    print(f"Loading dataset from: {data_path}")
    
    try:
        df = pd.read_csv(data_path)
        print(f"✓ Dataset loaded successfully")
        print(f"  • Shape: {df.shape[0]} rows, {df.shape[1]} columns")
        return df
    except Exception as e:
        print(f"❌ Error loading dataset: {e}")
        return None

# Load data
df = load_dataset()
if df is None:
    exit(1)

# ==================== STEP 2: INITIAL EXPLORATION ====================
print("\n🔍 STEP 2: INITIAL DATA EXPLORATION")
print("-" * 40)

print("Dataset Info:")
print(df.info())

print("\nFirst 5 rows:")
print(df.head())

print("\nStatistical Summary:")
print(df.describe())

print("\nMissing Values:")
print(df.isnull().sum())

# ==================== STEP 3: TIME SERIES SPECIFIC ANALYSIS ====================
print("\n📅 STEP 3: TIME SERIES CHARACTERISTICS")
print("-" * 40)

# Check column names
print("Column Names:")
for i, col in enumerate(df.columns, 1):
    print(f"  {i}. {col} (dtype: {df[col].dtype})")

# Check if we have time column
time_column = None
for col in df.columns:
    if 'date' in col.lower() or 'month' in col.lower() or 'time' in col.lower():
        time_column = col
        break

if time_column:
    print(f"\nTime column identified: '{time_column}'")
    
    # Convert to datetime if needed
    if df[time_column].dtype == 'object':
        print("Converting to datetime...")
        try:
            df['Date'] = pd.to_datetime(df[time_column])
            print("✓ Successfully converted to datetime")
        except:
            print("⚠ Could not convert to datetime, using as-is")
    else:
        df['Date'] = df[time_column]
    
    # Analyze time range
    print(f"\nTime Range Analysis:")
    print(f"  • Start: {df['Date'].min()}")
    print(f"  • End: {df['Date'].max()}")
    print(f"  • Duration: {(df['Date'].max() - df['Date'].min()).days} days")
    print(f"  • Number of periods: {df['Date'].nunique()}")
    
    # Check for gaps in time series
    df_sorted = df.sort_values('Date')
    time_diff = df_sorted['Date'].diff()
    gaps = time_diff[time_diff > pd.Timedelta(days=32)]  # More than a month gap
    
    if len(gaps) > 0:
        print(f"⚠ Found {len(gaps)} gaps in time series")
        for gap in gaps.head(3):
            print(f"  • Gap of {gap.days} days")
    else:
        print("✓ No gaps found in time series")
else:
    print("⚠ No obvious time column found")
    # Create a time index if needed
    df['Date'] = pd.date_range(start='1949-01-01', periods=len(df), freq='M')
    print("Created synthetic Date column for analysis")

# Identify value column (passenger count)
value_column = None
for col in df.columns:
    if col.lower() != 'date' and col != time_column:
        if df[col].dtype in ['int64', 'float64']:
            value_column = col
            break

if value_column:
    print(f"\nValue column identified: '{value_column}'")
    print(f"  • Min: {df[value_column].min():.0f}")
    print(f"  • Max: {df[value_column].max():.0f}")
    print(f"  • Mean: {df[value_column].mean():.0f}")
    print(f"  • Std: {df[value_column].std():.0f}")
else:
    print("⚠ No numeric value column found")
    # Try to find any numeric column
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 0:
        value_column = numeric_cols[0]
        print(f"Using first numeric column: {value_column}")

# ==================== STEP 4: BASIC VISUALIZATIONS ====================
print("\n📊 STEP 4: CREATING BASIC VISUALIZATIONS")
print("-" * 40)

# Create reports directory
os.makedirs("reports/images", exist_ok=True)

try:
    # 1. Time Series Plot
    plt.figure(figsize=(14, 6))
    
    plt.subplot(1, 2, 1)
    plt.plot(df['Date'], df[value_column], color='steelblue', linewidth=2)
    plt.title('Airline Passengers Over Time', fontsize=14, fontweight='bold')
    plt.xlabel('Date')
    plt.ylabel('Passengers (Thousands)')
    plt.grid(True, alpha=0.3)
    
    # Add trend line
    z = np.polyfit(range(len(df)), df[value_column], 1)
    p = np.poly1d(z)
    plt.plot(df['Date'], p(range(len(df))), 'r--', alpha=0.7, label='Trend Line')
    plt.legend()
    
    # 2. Distribution Plot
    plt.subplot(1, 2, 2)
    plt.hist(df[value_column], bins=20, edgecolor='black', alpha=0.7, color='lightgreen')
    plt.title('Distribution of Passenger Counts', fontsize=14, fontweight='bold')
    plt.xlabel('Passengers (Thousands)')
    plt.ylabel('Frequency')
    plt.grid(True, alpha=0.3)
    
    # Add mean line
    mean_val = df[value_column].mean()
    plt.axvline(mean_val, color='red', linestyle='--', label=f'Mean: {mean_val:.0f}')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig("reports/images/01_time_series_basic.png", dpi=150, bbox_inches='tight')
    print("✓ Saved basic time series plot: reports/images/01_time_series_basic.png")
    
    # 3. Seasonal Plot (by month)
    plt.figure(figsize=(12, 6))
    
    # Extract month and year
    df['Year'] = df['Date'].dt.year
    df['Month'] = df['Date'].dt.month
    
    # Pivot for seasonal view
    seasonal_df = df.pivot(index='Month', columns='Year', values=value_column)
    
    plt.plot(seasonal_df.index, seasonal_df, marker='o', alpha=0.7)
    plt.title('Seasonal Patterns by Year', fontsize=14, fontweight='bold')
    plt.xlabel('Month')
    plt.ylabel('Passengers (Thousands)')
    plt.xticks(range(1, 13), ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
                              'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'])
    plt.grid(True, alpha=0.3)
    plt.legend(seasonal_df.columns, title='Year', bbox_to_anchor=(1.05, 1), loc='upper left')
    
    plt.tight_layout()
    plt.savefig("reports/images/02_seasonal_patterns.png", dpi=150, bbox_inches='tight')
    print("✓ Saved seasonal patterns plot: reports/images/02_seasonal_patterns.png")
    
    plt.close('all')
    
except Exception as e:
    print(f"⚠ Error creating visualizations: {e}")

# ==================== STEP 5: TIME SERIES STATISTICS ====================
print("\n📈 STEP 5: TIME SERIES STATISTICAL ANALYSIS")
print("-" * 40)

# Calculate basic statistics
print("Time Series Statistics:")
print(f"  • Mean: {df[value_column].mean():.2f}")
print(f"  • Standard Deviation: {df[value_column].std():.2f}")
print(f"  • Coefficient of Variation: {(df[value_column].std() / df[value_column].mean() * 100):.2f}%")

# Check for stationarity (basic tests)
from statsmodels.tsa.stattools import adfuller

print("\nStationarity Test (Augmented Dickey-Fuller):")
try:
    adf_result = adfuller(df[value_column])
    print(f"  • ADF Statistic: {adf_result[0]:.4f}")
    print(f"  • p-value: {adf_result[1]:.4f}")
    
    if adf_result[1] <= 0.05:
        print("  • Result: Series is STATIONARY (good for many models)")
    else:
        print("  • Result: Series is NON-STATIONARY (may need differencing)")
except:
    print("  • Could not perform ADF test")

# Calculate autocorrelation
print("\nAutocorrelation Analysis:")
print("  • Lag-1 Autocorrelation: {:.4f}".format(df[value_column].autocorr(lag=1)))
print("  • Lag-12 Autocorrelation: {:.4f}".format(df[value_column].autocorr(lag=12)))

# ==================== STEP 6: SAVE EXPLORATION REPORT ====================
print("\n💾 STEP 6: SAVING EXPLORATION REPORT")
print("-" * 40)

# Create report
report_path = "reports/data_exploration_report.txt"

report_content = f"""
{'='*70}
TIME SERIES ANALYSIS - DATA EXPLORATION REPORT
{'='*70}
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Dataset: Airline Passengers (1949-1960)

1. DATASET OVERVIEW
{'-'*40}
Rows: {df.shape[0]}
Columns: {df.shape[1]}
Time Column: {time_column if time_column else 'Date (created)'}
Value Column: {value_column}

2. TIME RANGE
{'-'*40}
Start: {df['Date'].min().date()}
End: {df['Date'].max().date()}
Duration: {(df['Date'].max() - df['Date'].min()).days} days
Periods: {df['Date'].nunique()}

3. DATA QUALITY
{'-'*40}
Missing Values: {df.isnull().sum().sum()}
Gaps in Time Series: {len(gaps) if 'gaps' in locals() else 0}

4. STATISTICAL SUMMARY
{'-'*40}
Minimum: {df[value_column].min():.0f}
Maximum: {df[value_column].max():.0f}
Mean: {df[value_column].mean():.0f}
Standard Deviation: {df[value_column].std():.0f}
Median: {df[value_column].median():.0f}

5. TIME SERIES CHARACTERISTICS
{'-'*40}
Trend: {'Increasing' if z[0] > 0 else 'Decreasing' if z[0] < 0 else 'Flat'}
Seasonality: {'Present (check autocorrelation at lag 12)' if abs(df[value_column].autocorr(lag=12)) > 0.5 else 'May be present'}
Stationarity: {'Non-stationary (p > 0.05)' if 'adf_result' in locals() and adf_result[1] > 0.05 else 'Stationary or inconclusive'}

6. VISUALIZATIONS CREATED
{'-'*40}
• reports/images/01_time_series_basic.png - Overall trend
• reports/images/02_seasonal_patterns.png - Seasonal patterns

7. RECOMMENDATIONS FOR NEXT STEPS
{'-'*40}
1. Check for outliers and anomalies
2. Apply transformations if variance is non-constant
3. Consider differencing for stationarity
4. Analyze seasonality more formally
5. Split data into train/test sets for modeling
"""

# Save report
try:
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report_content)
    
    print(f"✓ Exploration report saved to: {report_path}")
    print(f"✓ Report size: {os.path.getsize(report_path)/1024:.1f} KB")
    
except Exception as e:
    print(f"❌ Error saving report: {e}")

# ==================== STEP 7: SAVE PROCESSED DATA ====================
print("\n💾 STEP 7: SAVING PROCESSED DATA")
print("-" * 40)

# Save processed dataframe
processed_path = "data/processed_airline_passengers.csv"
df.to_csv(processed_path, index=False)

print(f"✓ Processed data saved to: {processed_path}")
print(f"  • Rows: {len(df)}")
print(f"  • Columns: {df.shape[1]}")

# ==================== FINAL SUMMARY ====================
print("\n" + "=" * 70)
print("✅ DATA EXPLORATION COMPLETE!")
print("=" * 70)

print(f"\nKEY FINDINGS:")
print(f"1. Dataset: {len(df)} monthly observations")
print(f"2. Time range: {df['Date'].min().date()} to {df['Date'].max().date()}")
print(f"3. Clear {('increasing' if z[0] > 0 else 'decreasing' if z[0] < 0 else 'flat')} trend")
print(f"4. Strong seasonality indicated")

print(f"\nNEXT STEPS:")
print(f"1. Run 02_preprocessing.py for time series preprocessing")
print(f"2. Review exploration report: {report_path}")
print(f"3. Check visualizations in reports/images/")

# Display sample of data
print("\n" + "-" * 70)
print("SAMPLE OF PROCESSED DATA (First 10 rows):")
print("-" * 70)
print(df[['Date', value_column, 'Year', 'Month']].head(10))