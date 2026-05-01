import pandas as pd
import os

# Get directory of this script
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Exact filename (match spelling!)
excel_path = os.path.join(BASE_DIR, "Online-Retail.xlsx")
# If your file is "Online Retail.xlsx", change above line exactly

# Load Excel
df = pd.read_excel(excel_path)

# Create required schema
num_cols = df.select_dtypes(include="number")

out = pd.DataFrame({
    "CUST_ID": df.index.astype(str),
    "BALANCE": num_cols.iloc[:, 0],
    "PURCHASES": num_cols.iloc[:, 1],
    "PAYMENTS": num_cols.iloc[:, 2]
})

# # Limit rows to keep file < 25MB
# out = out.head(200_000)

# Save CSV in same directory
csv_path = os.path.join(BASE_DIR, "customer_dataset.csv")
out.to_csv(csv_path, index=False)

print("CSV created successfully:", csv_path)
