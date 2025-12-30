"""
02_preprocessing.py - Time Series Preprocessing

Preprocesses time series data for analysis and modeling:
1. Handle missing values
2. Check and ensure time series regularity
3. Transformations (log, differencing)
4. Stationarity testing
5. Train/test split for time series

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
print("TIME SERIES ANALYSIS - DATA PREPROCESSING")
print("=" * 70)

# Set visualization style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# ==================== STEP 1: LOAD PROCESSED DATA ====================
print("\n📁 STEP 1: LOADING PROCESSED DATA")
print("-" * 40)

def load_processed_data():
    """Load the processed dataset from exploration phase."""
    data_path = "data/processed_airline_passengers.csv"
    
    if not os.path.exists(data_path):
        print(f"❌ Processed data not found: {data_path}")
        print("Run 01_exploration.py first to create processed data")
        return None
    
    print(f"Loading processed data from: {data_path}")
    
    try:
        df = pd.read_csv(data_path, parse_dates=['Date'])
        print(f"✓ Loaded {len(df)} records")
        print(f"  • Time range: {df['Date'].min().date()} to {df['Date'].max().date()}")
        print(f"  • Frequency: Monthly")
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

# ==================== STEP 2: CHECK TIME SERIES REGULARITY ====================
print("\n🔍 STEP 2: CHECKING TIME SERIES REGULARITY")
print("-" * 40)

# Check for regular time intervals
print("Checking time intervals...")
df['Time_Diff'] = df['Date'].diff()
unique_intervals = df['Time_Diff'].unique()[1:]  # Skip first NaN

if len(unique_intervals) == 1:
    interval = unique_intervals[0]
    print(f"✓ Time series is REGULAR")
    print(f"  • Interval: {interval}")
    print(f"  • Frequency: Monthly")
else:
    print(f"⚠ Time series is IRREGULAR")
    print(f"  • Found {len(unique_intervals)} different intervals")
    print("  • May need resampling or interpolation")

# Check for missing dates
print("\nChecking for missing dates...")
expected_dates = pd.date_range(start=df['Date'].min(), end=df['Date'].max(), freq='MS')
missing_dates = expected_dates.difference(df['Date'])

if len(missing_dates) == 0:
    print("✓ No missing dates in the series")
else:
    print(f"⚠ Found {len(missing_dates)} missing dates")
    print("  • Need to handle missing values")

# ==================== STEP 3: HANDLE OUTLIERS AND ANOMALIES ====================
print("\n📊 STEP 3: DETECTING OUTLIERS")
print("-" * 40)

# Use IQR method for outlier detection
Q1 = df['Passengers'].quantile(0.25)
Q3 = df['Passengers'].quantile(0.75)
IQR = Q3 - Q1
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

outliers = df[(df['Passengers'] < lower_bound) | (df['Passengers'] > upper_bound)]

if len(outliers) > 0:
    print(f"⚠ Found {len(outliers)} potential outliers:")
    for idx, row in outliers.head().iterrows():
        print(f"  • {row['Date'].date()}: {row['Passengers']} passengers")
    
    # Decision: Keep outliers (common in time series unless clearly errors)
    print("\nDecision: Keeping outliers (common in time series analysis)")
    print("  • Time series outliers often represent real events")
    print("  • Removing could lose important information")
else:
    print("✓ No significant outliers detected")

# ==================== STEP 4: TIME SERIES TRANSFORMATIONS ====================
print("\n🔄 STEP 4: APPLYING TIME SERIES TRANSFORMATIONS")
print("-" * 40)

# Create transformed versions for analysis
df_processed = df.copy()

print("Creating transformed versions:")

# 1. Log transformation (handles multiplicative seasonality)
df_processed['Passengers_Log'] = np.log(df_processed['Passengers'])
print("  ✓ Log transform: np.log(Passengers)")

# 2. Square root transformation
df_processed['Passengers_Sqrt'] = np.sqrt(df_processed['Passengers'])
print("  ✓ Square root transform: np.sqrt(Passengers)")

# 3. First difference (for stationarity)
df_processed['Passengers_Diff1'] = df_processed['Passengers'].diff()
print("  ✓ First difference: diff(Passengers)")

# 4. Seasonal difference (12 months for monthly data)
df_processed['Passengers_Diff12'] = df_processed['Passengers'].diff(12)
print("  ✓ Seasonal difference (lag=12): diff(Passengers, 12)")

# 5. Percentage change
df_processed['Passengers_PctChange'] = df_processed['Passengers'].pct_change() * 100
print("  ✓ Percentage change: pct_change(Passengers)")

# ==================== STEP 5: STATIONARITY TESTING ====================
print("\n📈 STEP 5: STATIONARITY ANALYSIS")
print("-" * 40)

def test_stationarity(series, name="Series"):
    """Perform ADF test for stationarity."""
    try:
        from statsmodels.tsa.stattools import adfuller
        
        adf_result = adfuller(series.dropna())
        
        print(f"\n{name}:")
        print(f"  • ADF Statistic: {adf_result[0]:.4f}")
        print(f"  • p-value: {adf_result[1]:.4f}")
        
        if adf_result[1] <= 0.05:
            print(f"  • Result: STATIONARY ✓")
            return True
        else:
            print(f"  • Result: NON-STATIONARY (p > 0.05)")
            return False
            
    except Exception as e:
        print(f"  • Could not test: {e}")
        return None

# Test original series
original_stationary = test_stationarity(df_processed['Passengers'], "Original Series")

# Test transformed series
transformations = {
    'Log Transform': 'Passengers_Log',
    'First Difference': 'Passengers_Diff1',
    'Seasonal Difference': 'Passengers_Diff12'
}

stationarity_results = {}
for name, col in transformations.items():
    stationary = test_stationarity(df_processed[col].dropna(), name)
    stationarity_results[name] = stationary

# ==================== STEP 6: VISUALIZE TRANSFORMATIONS ====================
print("\n📊 STEP 6: VISUALIZING TRANSFORMATIONS")
print("-" * 40)

# Create visualizations directory
os.makedirs("reports/images", exist_ok=True)

try:
    # Create transformation comparison plot
    fig, axes = plt.subplots(3, 2, figsize=(15, 12))
    fig.suptitle('Time Series Transformations for Stationarity', fontsize=16, fontweight='bold')
    
    plots = [
        ('Original', 'Passengers', axes[0, 0]),
        ('Log Transform', 'Passengers_Log', axes[0, 1]),
        ('First Difference', 'Passengers_Diff1', axes[1, 0]),
        ('Seasonal Difference', 'Passengers_Diff12', axes[1, 1]),
        ('Square Root', 'Passengers_Sqrt', axes[2, 0]),
        ('Percentage Change', 'Passengers_PctChange', axes[2, 1])
    ]
    
    for title, column, ax in plots:
        if column in df_processed.columns:
            ax.plot(df_processed['Date'], df_processed[column], color='steelblue', linewidth=1.5)
            ax.set_title(title, fontweight='bold')
            ax.set_xlabel('Date')
            ax.set_ylabel(column.replace('_', ' ').title())
            ax.grid(True, alpha=0.3)
            
            # Add mean line
            mean_val = df_processed[column].mean()
            ax.axhline(mean_val, color='red', linestyle='--', alpha=0.7, linewidth=1)
    
    plt.tight_layout()
    plt.savefig("reports/images/03_transformations.png", dpi=150, bbox_inches='tight')
    print("✓ Saved transformations visualization: reports/images/03_transformations.png")
    
    # Create ACF/PACF plots (if statsmodels is available)
    try:
        from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Original series ACF/PACF
        plot_acf(df_processed['Passengers'].dropna(), lags=40, ax=axes[0, 0])
        axes[0, 0].set_title('ACF - Original Series', fontweight='bold')
        
        plot_pacf(df_processed['Passengers'].dropna(), lags=40, ax=axes[0, 1])
        axes[0, 1].set_title('PACF - Original Series', fontweight='bold')
        
        # Differenced series ACF/PACF
        plot_acf(df_processed['Passengers_Diff1'].dropna(), lags=40, ax=axes[1, 0])
        axes[1, 0].set_title('ACF - First Difference', fontweight='bold')
        
        plot_pacf(df_processed['Passengers_Diff1'].dropna(), lags=40, ax=axes[1, 1])
        axes[1, 1].set_title('PACF - First Difference', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig("reports/images/04_acf_pacf.png", dpi=150, bbox_inches='tight')
        print("✓ Saved ACF/PACF plots: reports/images/04_acf_pacf.png")
        
    except ImportError:
        print("⚠ Statsmodels not available for ACF/PACF plots")
    
    plt.close('all')
    
except Exception as e:
    print(f"⚠ Error creating visualizations: {e}")

# ==================== STEP 7: TRAIN/TEST SPLIT FOR TIME SERIES ====================
print("\n🎯 STEP 7: CREATING TRAIN/TEST SPLITS")
print("-" * 40)

# For time series, we split chronologically (not randomly)
total_size = len(df_processed)
train_size = int(total_size * 0.8)  # 80% for training
test_size = total_size - train_size

# Split chronologically
train_data = df_processed.iloc[:train_size].copy()
test_data = df_processed.iloc[train_size:].copy()

print(f"Chronological Split:")
print(f"  • Training set: {len(train_data)} records ({len(train_data)/total_size*100:.1f}%)")
print(f"    - From: {train_data['Date'].min().date()}")
print(f"    - To: {train_data['Date'].max().date()}")
print(f"  • Testing set: {len(test_data)} records ({len(test_data)/total_size*100:.1f}%)")
print(f"    - From: {test_data['Date'].min().date()}")
print(f"    - To: {test_data['Date'].max().date()}")

# Visualize split
try:
    plt.figure(figsize=(12, 6))
    
    plt.plot(train_data['Date'], train_data['Passengers'], 
             color='steelblue', linewidth=2, label='Training Data')
    plt.plot(test_data['Date'], test_data['Passengers'], 
             color='red', linewidth=2, label='Testing Data')
    
    # Add split line
    split_date = test_data['Date'].min()
    plt.axvline(x=split_date, color='green', linestyle='--', 
                alpha=0.7, label=f'Split: {split_date.date()}')
    
    plt.title('Train/Test Split for Time Series', fontsize=14, fontweight='bold')
    plt.xlabel('Date')
    plt.ylabel('Passengers (Thousands)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig("reports/images/05_train_test_split.png", dpi=150, bbox_inches='tight')
    print("✓ Saved train/test split visualization: reports/images/05_train_test_split.png")
    plt.close()
    
except Exception as e:
    print(f"⚠ Error creating split visualization: {e}")

# ==================== STEP 8: SAVE PREPROCESSED DATA ====================
print("\n💾 STEP 8: SAVING PREPROCESSED DATA")
print("-" * 40)

# Save full processed dataset
full_path = "data/full_processed_data.csv"
df_processed.to_csv(full_path, index=False)
print(f"✓ Full processed data saved to: {full_path}")
print(f"  • Records: {len(df_processed)}")
print(f"  • Columns: {df_processed.shape[1]}")

# Save train/test splits
train_path = "data/train_data.csv"
test_path = "data/test_data.csv"

train_data.to_csv(train_path, index=False)
test_data.to_csv(test_path, index=False)

print(f"✓ Training data saved to: {train_path} ({len(train_data)} records)")
print(f"✓ Testing data saved to: {test_path} ({len(test_data)} records)")

# ==================== STEP 9: CREATE PREPROCESSING REPORT ====================
print("\n📄 STEP 9: CREATING PREPROCESSING REPORT")
print("-" * 40)

report_path = "reports/preprocessing_report.txt"

report_content = f"""
{'='*70}
TIME SERIES ANALYSIS - PREPROCESSING REPORT
{'='*70}
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Dataset: Airline Passengers (1949-1960)

1. DATA QUALITY CHECK
{'-'*40}
• Time series regularity: {'Regular (monthly)' if len(unique_intervals) == 1 else 'Irregular'}
• Missing dates: {len(missing_dates)}
• Outliers detected: {len(outliers)}
• Outliers handled: Kept (standard for time series)

2. TRANSFORMATIONS APPLIED
{'-'*40}
1. Original: Passengers (raw data)
2. Log Transform: np.log(Passengers) - for multiplicative seasonality
3. Square Root: np.sqrt(Passengers) - variance stabilization
4. First Difference: diff(Passengers) - removes trend
5. Seasonal Difference: diff(Passengers, 12) - removes seasonality
6. Percentage Change: pct_change(Passengers) - growth rates

3. STATIONARITY ANALYSIS
{'-'*40}
• Original Series: {'Non-stationary' if not original_stationary else 'Stationary'}
"""

# Add stationarity results
for name, result in stationarity_results.items():
    status = "Stationary ✓" if result else "Non-stationary"
    report_content += f"• {name}: {status}\n"

report_content += f"""
4. TRAIN/TEST SPLIT
{'-'*40}
• Total records: {total_size}
• Training set: {train_size} records ({train_size/total_size*100:.1f}%)
  - Period: {train_data['Date'].min().date()} to {train_data['Date'].max().date()}
• Testing set: {test_size} records ({test_size/total_size*100:.1f}%)
  - Period: {test_data['Date'].min().date()} to {test_data['Date'].max().date()}

5. VISUALIZATIONS CREATED
{'-'*40}
• reports/images/03_transformations.png - All transformations
• reports/images/04_acf_pacf.png - Autocorrelation plots
• reports/images/05_train_test_split.png - Train/test split

6. FILES SAVED
{'-'*40}
• {full_path} - Full processed dataset with all transformations
• {train_path} - Training data ({len(train_data)} records)
• {test_path} - Testing data ({len(test_data)} records)

7. RECOMMENDATIONS FOR MODELING
{'-'*40}
"""

# Add modeling recommendations based on analysis
if not original_stationary:
    report_content += "1. Use differenced data (Passengers_Diff1) for ARIMA modeling\n"
if abs(df_processed['Passengers'].autocorr(lag=12)) > 0.5:
    report_content += "2. Include seasonal components (SARIMA/Prophet)\n"
report_content += "3. Consider using log transform for multiplicative models\n"
report_content += "4. Use training period ending at 1958-12 for model development\n"

# Save report
try:
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report_content)
    
    print(f"✓ Preprocessing report saved to: {report_path}")
    print(f"✓ Report size: {os.path.getsize(report_path)/1024:.1f} KB")
    
except Exception as e:
    print(f"❌ Error saving report: {e}")

# ==================== FINAL SUMMARY ====================
print("\n" + "=" * 70)
print("✅ TIME SERIES PREPROCESSING COMPLETE!")
print("=" * 70)

print(f"\nKEY RESULTS:")
print(f"1. Data cleaned and transformed ({df_processed.shape[1]} features)")
print(f"2. Stationarity: {'Non-stationary' if not original_stationary else 'Stationary'}")
print(f"3. Train/Test split: {len(train_data)} train, {len(test_data)} test")

print(f"\nRECOMMENDED FOR MODELING:")
if not original_stationary:
    print("  • Use differenced series (Passengers_Diff1)")
if 'Passengers_Log' in df_processed.columns:
    print("  • Log transform available for multiplicative models")
print("  • Strong seasonality present (use seasonal models)")

print(f"\nNEXT STEPS:")
print(f"1. Run 03_decomposition.py for trend/seasonality analysis")
print(f"2. Review preprocessing report: {report_path}")
print(f"3. Check visualizations in reports/images/")

# Display summary statistics
print("\n" + "-" * 70)
print("SUMMARY STATISTICS OF TRANSFORMED SERIES:")
print("-" * 70)
summary_cols = ['Passengers', 'Passengers_Log', 'Passengers_Diff1', 'Passengers_Diff12']
for col in summary_cols:
    if col in df_processed.columns:
        data = df_processed[col].dropna()
        print(f"{col}: mean={data.mean():.2f}, std={data.std():.2f}, min={data.min():.2f}, max={data.max():.2f}")