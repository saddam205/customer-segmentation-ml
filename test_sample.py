# test_sample.py
import os
import pandas as pd

print("Testing sample data path...")
path = "CSV_DATA_CUSTOMER/Customer_Data (1).csv"
print(f"Path exists: {os.path.exists(path)}")
print(f"Absolute path: {os.path.abspath(path)}")

if os.path.exists(path):
    df = pd.read_csv(path)
    print(f"Columns: {list(df.columns)}")
    print(f"First 5 rows:")
    print(df.head())