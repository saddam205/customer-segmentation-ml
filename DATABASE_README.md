# Sample Database Setup Instructions

This directory contains files to create a sample SQLite database for testing the customer segmentation application.

## Files Created:
- `db.py` - Python script to generate sample_database.db with 1550 customer records
- `schema.sql` - SQL schema file for manual database creation
- `run_db.bat` - Windows batch file to run the Python script
- `run_db.ps1` - PowerShell script to run the Python script

## Option 1: Run Python Script (Recommended)

### Method A: Using Python directly
```bash
python db.py
```

### Method B: Using the batch file (Windows)
Double-click `run_db.bat` or run in command prompt:
```cmd
run_db.bat
```

### Method C: Using PowerShell script
```powershell
.\run_db.ps1
```

## Option 2: Manual Database Creation

If Python is not available, you can create the database manually:

1. Install SQLite3 command line tool
2. Run:
```bash
sqlite3 sample_database.db < schema.sql
```

## Database Contents

The generated database contains:

- **customers** table: 1550 records with RFM data
  - Required columns: CUST_ID, BALANCE, PURCHASES, PAYMENTS, PURCHASES_FREQUENCY, BALANCE_FREQUENCY
  - Additional columns: CREDIT_LIMIT, CASH_ADVANCE, etc.

- **products** table: 10 sample products
- **orders** table: ~3000 sample orders
- **order_items** table: Order line items
- **employees** table: 9 sample employees

## Testing the Database

After creating the database:

1. Start your Flask app: `python 32.py`
2. Go to the upload page
3. Click "Connect to SQL Database"
4. Select SQLite and upload `sample_database.db`
5. Click "Test Connection" to see available tables
6. Select the "customers" table and click "Connect and Import Data"

The customers table contains all required columns for RFM analysis and should import successfully.

## Troubleshooting

- If Python is not found, install it from https://python.org
- Make sure you're in the correct directory when running the scripts
- The database file `sample_database.db` will be created in the current directory