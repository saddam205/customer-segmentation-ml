import pandas as pd
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Auto-detect Excel file
excel_file = None
for f in os.listdir(BASE_DIR):
    if f.lower().endswith((".xls", ".xlsx")):
        excel_file = os.path.join(BASE_DIR, f)
        break

if not excel_file:
    raise FileNotFoundError("No Excel file found")

print("📄 Using file:", excel_file)

# Load Excel
df = pd.read_excel(excel_file)

# Normalize column names
df.columns = df.columns.str.strip().str.lower()

# REQUIRED Online Retail columns check
required = {"customerid", "quantity", "unitprice", "invoiceno"}
if not required.issubset(df.columns):
    raise ValueError(f"Dataset missing required columns: {required - set(df.columns)}")

# Remove invalid customers
df = df.dropna(subset=["customerid"])
df["customerid"] = df["customerid"].astype(str)

# Create total price
df["total_price"] = df["quantity"] * df["unitprice"]

# 🔧 Aggregate per customer (THIS IS THE FIX)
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

# # Limit rows (<25MB safety)
# agg = agg.head(200_00)

# Save CSV
csv_path = os.path.join(BASE_DIR, "customer_dataset.csv")
agg.to_csv(csv_path, index=False)

print("✅ CSV created successfully")
print("📊 Columns:", list(agg.columns))
print("📦 Rows:", len(agg))
