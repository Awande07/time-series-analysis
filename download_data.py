"""
download_data.py - Download time series dataset
"""
import pandas as pd
import os

# Create data directory
os.makedirs('data', exist_ok=True)

# Airline Passengers dataset (1949-1960)
url = 'https://raw.githubusercontent.com/jbrownlee/Datasets/master/airline-passengers.csv'

try:
    print("Downloading Airline Passengers dataset...")
    df = pd.read_csv(url)
    
    # Save to data folder
    df.to_csv('data/airline_passengers.csv', index=False)
    print(f"✓ Dataset saved: data/airline_passengers.csv")
    print(f"  • Rows: {len(df)}")
    print(f"  • Columns: {df.columns.tolist()}")
    print(f"  • Date range: {df['Month'].min()} to {df['Month'].max()}")
    
except Exception as e:
    print(f"Error downloading: {e}")
    print("\nManual download option:")
    print("1. Visit: https://raw.githubusercontent.com/jbrownlee/Datasets/master/airline-passengers.csv")
    print("2. Save as 'airline_passengers.csv' in the 'data/' folder")
