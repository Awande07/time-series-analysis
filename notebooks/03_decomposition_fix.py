# Quick fix for the visualization issue
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import seasonal_decompose
import pandas as pd

# Load data
df = pd.read_csv('data/full_processed_data.csv', parse_dates=['Date'])
df_ts = df.set_index('Date')
original_series = df_ts['Passengers']

# Create decompositions
decomposition_add = seasonal_decompose(original_series, model='additive', period=12)
decomposition_mul = seasonal_decompose(original_series, model='multiplicative', period=12)

# Fix: Don't pass ax parameter
fig = plt.figure(figsize=(12, 8))
decomposition_add.plot()
plt.suptitle('Additive Decomposition', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig("reports/images/06_additive_decomposition.png", dpi=300, bbox_inches='tight')
plt.close()

fig = plt.figure(figsize=(12, 8))
decomposition_mul.plot()
plt.suptitle('Multiplicative Decomposition', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig("reports/images/07_multiplicative_decomposition.png", dpi=300, bbox_inches='tight')
plt.close()

print("✓ Fixed visualizations saved:")
print("  • reports/images/06_additive_decomposition.png")
print("  • reports/images/07_multiplicative_decomposition.png")
