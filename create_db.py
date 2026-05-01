#!/usr/bin/env python3
"""
Minimal Sample Database Generator - Creates sample_database.db with 10 customer records
For testing SQLite import functionality when full Python environment is not available
"""

import sqlite3
import random

def create_minimal_database():
    """Create sample_database.db with 10 customer records for testing"""

    conn = sqlite3.connect('sample_database.db')
    cursor = conn.cursor()

    # Create customers table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS customers (
            CUST_ID INTEGER PRIMARY KEY,
            BALANCE REAL NOT NULL,
            PURCHASES REAL NOT NULL,
            PAYMENTS REAL NOT NULL,
            PURCHASES_FREQUENCY REAL NOT NULL,
            BALANCE_FREQUENCY REAL NOT NULL
        )
    ''')

    # Create other tables for completeness
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS products (
            PRODUCT_ID INTEGER PRIMARY KEY,
            PRODUCT_NAME TEXT NOT NULL,
            PRICE REAL
        )
    ''')

    cursor.execute('''
        CREATE TABLE IF NOT EXISTS orders (
            ORDER_ID INTEGER PRIMARY KEY,
            CUST_ID INTEGER,
            TOTAL_AMOUNT REAL
        )
    ''')

    # Insert 10 sample customers with RFM data
    customers_data = [
        (1, 1500.50, 2500.75, 1800.25, 0.85, 0.92),
        (2, 3200.00, 1800.50, 2200.75, 0.65, 0.78),
        (3, 750.25, 3200.00, 2800.50, 0.95, 0.88),
        (4, 4200.75, 950.25, 3100.00, 0.45, 0.62),
        (5, 1800.00, 4100.50, 3500.25, 0.78, 0.85),
        (6, 950.50, 2800.75, 2400.00, 0.82, 0.91),
        (7, 2800.25, 1600.00, 1900.50, 0.58, 0.74),
        (8, 3600.00, 2200.25, 2600.75, 0.72, 0.79),
        (9, 1200.75, 3800.50, 3200.00, 0.88, 0.94),
        (10, 2100.50, 2900.25, 2700.75, 0.76, 0.83)
    ]

    cursor.executemany('''
        INSERT OR REPLACE INTO customers
        (CUST_ID, BALANCE, PURCHASES, PAYMENTS, PURCHASES_FREQUENCY, BALANCE_FREQUENCY)
        VALUES (?, ?, ?, ?, ?, ?)
    ''', customers_data)

    # Insert sample products
    products_data = [
        (1, 'Laptop', 1200.00),
        (2, 'Mouse', 25.00),
        (3, 'Keyboard', 75.00),
        (4, 'Monitor', 300.00),
        (5, 'Headphones', 150.00)
    ]

    cursor.executemany('''
        INSERT OR REPLACE INTO products
        (PRODUCT_ID, PRODUCT_NAME, PRICE)
        VALUES (?, ?, ?)
    ''', products_data)

    # Insert sample orders
    orders_data = [
        (1, 1, 1225.00),
        (2, 2, 325.00),
        (3, 3, 375.00),
        (4, 1, 300.00),
        (5, 2, 150.00)
    ]

    cursor.executemany('''
        INSERT OR REPLACE INTO orders
        (ORDER_ID, CUST_ID, TOTAL_AMOUNT)
        VALUES (?, ?, ?)
    ''', orders_data)

    conn.commit()
    conn.close()

    print("✅ Minimal sample database created!")
    print("📊 10 customer records ready for testing")
    print("💾 File: sample_database.db")
    print("\n📋 Customer data preview:")
    print("CUST_ID | BALANCE | PURCHASES | PAYMENTS | PURCHASES_FREQ | BALANCE_FREQ")
    for cust in customers_data[:3]:
        print(f"{cust[0]:7} | {cust[1]:7.2f} | {cust[2]:9.2f} | {cust[3]:8.2f} | {cust[4]:12.2f} | {cust[5]:11.2f}")

if __name__ == "__main__":
    create_minimal_database()