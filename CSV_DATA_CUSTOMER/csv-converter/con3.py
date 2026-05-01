import pandas as pd
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Auto-detect Excel or CSV file, skip output CSVs
input_file = None
for f in os.listdir(BASE_DIR):
    if f.lower().endswith((".xls", ".xlsx", ".csv")) and f.lower() not in ["customer_dataset.csv", "data.csv"]:
        input_file = os.path.join(BASE_DIR, f)
        break

if not input_file:
    raise FileNotFoundError("No raw Excel or CSV file found. Please provide the original dataset.")

print("📄 Using file:", input_file)

# Load file based on type
if input_file.lower().endswith((".xls", ".xlsx")):
    df = pd.read_excel(input_file)
elif input_file.lower().endswith(".csv"):
    try:
        df = pd.read_csv(input_file, encoding="utf-8")
    except UnicodeDecodeError:
        df = pd.read_csv(input_file, encoding="latin1")
else:
    raise ValueError("Unsupported file format")

# Normalize column names
df.columns = df.columns.str.strip().str.lower()

# 🔍 Detailed dataset info
print("\n🔎 RAW DATASET INFO")
print("📊 Total rows in RAW dataset:", df.shape[0])
print("📊 Columns:", df.shape[1])
print("\n📑 Column Names and Data Types:")
print(df.dtypes)
print("\n❗ Missing Values per Column:")
print(df.isna().sum())
print("\n📊 Basic Statistics:")
print(df.describe(include='all'))

# REQUIRED Online Retail columns check
required = {"customerid", "quantity", "unitprice", "invoiceno"}
if not required.issubset(df.columns):
    raise ValueError(f"Dataset missing required columns: {required - set(df.columns)}")

# Remove invalid customers
df = df.dropna(subset=["customerid"])
df["customerid"] = df["customerid"].astype(str)

# Create total price
df["total_price"] = df["quantity"] * df["unitprice"]

# 🔧 Aggregate per customer
agg = df.groupby("customerid").agg(
    BALANCE=("total_price", "sum"),
    PURCHASES=("total_price", "sum"),
    PAYMENTS=("total_price", "sum"),
    purchases_frequency=("invoiceno", "nunique")
).reset_index()

# Normalize balance frequency
agg["balance_frequency"] = agg["BALANCE"] / (agg["BALANCE"].max() + 1e-6)

# Rename for ML compatibility
agg.rename(columns={"customerid": "CUST_ID"}, inplace=True)

# 🔍 Aggregated data info
print("\n📈 AGGREGATED DATASET INFO")
print("📊 Total rows in AGGREGATED dataset:", agg.shape[0])
print("📊 Columns:", agg.shape[1])
print("📑 Column Names:")
for col in agg.columns:
    print(" -", col)

# Save as customer_dataset.csv
csv_path = os.path.join(BASE_DIR, "customer_dataset.csv")
agg.to_csv(csv_path, index=False)

print("\n✅ CSV created successfully")
print("📁 Path:", csv_path)
