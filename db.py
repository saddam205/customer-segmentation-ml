#!/usr/bin/env python3
"""
Sample Database Generator for Customer Segmentation Testing
Creates a SQLite database with 1550 customer records for RFM analysis
"""

import sqlite3
import random
from datetime import datetime, timedelta


def create_sample_database():
    conn = sqlite3.connect("sample_database.db")
    cursor = conn.cursor()

    # ================= CLEAN RESET =================
    cursor.execute("DROP TABLE IF EXISTS order_items")
    cursor.execute("DROP TABLE IF EXISTS orders")
    cursor.execute("DROP TABLE IF EXISTS products")
    cursor.execute("DROP TABLE IF EXISTS employees")
    cursor.execute("DROP TABLE IF EXISTS customers")

    # ================= TABLES =================
    cursor.execute("""
        CREATE TABLE customers (
            CUST_ID INTEGER PRIMARY KEY,
            BALANCE REAL,
            PURCHASES REAL,
            PAYMENTS REAL,
            PURCHASES_FREQUENCY REAL,
            BALANCE_FREQUENCY REAL,
            CREDIT_LIMIT REAL,
            CASH_ADVANCE REAL,
            CASH_ADVANCE_FREQUENCY REAL,
            CASH_ADVANCE_TRX INTEGER,
            PURCHASES_TRX INTEGER,
            TENURE INTEGER,
            CREATED_AT TEXT
        )
    """)

    cursor.execute("""
        CREATE TABLE products (
            PRODUCT_ID INTEGER PRIMARY KEY,
            PRODUCT_NAME TEXT,
            CATEGORY TEXT,
            PRICE REAL,
            STOCK_QUANTITY INTEGER,
            CREATED_AT TEXT
        )
    """)

    cursor.execute("""
        CREATE TABLE orders (
            ORDER_ID INTEGER PRIMARY KEY,
            CUST_ID INTEGER,
            ORDER_DATE TEXT,
            TOTAL_AMOUNT REAL,
            STATUS TEXT
        )
    """)

    cursor.execute("""
        CREATE TABLE order_items (
            ITEM_ID INTEGER PRIMARY KEY,
            ORDER_ID INTEGER,
            PRODUCT_ID INTEGER,
            QUANTITY INTEGER,
            UNIT_PRICE REAL,
            TOTAL_PRICE REAL
        )
    """)

    cursor.execute("""
        CREATE TABLE employees (
            EMPLOYEE_ID INTEGER PRIMARY KEY,
            FIRST_NAME TEXT,
            LAST_NAME TEXT,
            DEPARTMENT TEXT,
            SALARY REAL,
            HIRE_DATE TEXT,
            MANAGER_ID INTEGER
        )
    """)

    print("✅ Tables created")

    # ================= CUSTOMERS =================
    base_date = datetime.now() - timedelta(days=730)
    customers = []

    for cust_id in range(1, 1551):
        customers.append((
            cust_id,
            round(random.uniform(0, 5000), 2),
            round(random.uniform(0, 10000), 2),
            round(random.uniform(0, 12000), 2),
            round(random.uniform(0, 1), 3),
            round(random.uniform(0, 1), 3),
            round(random.uniform(1000, 10000), 2),
            round(random.uniform(0, 2000), 2),
            round(random.uniform(0, 1), 3),
            random.randint(0, 20),
            random.randint(0, 50),
            random.randint(6, 144),
            (base_date + timedelta(days=random.randint(0, 730))).strftime("%Y-%m-%d %H:%M:%S")
        ))

    cursor.executemany("""
        INSERT INTO customers VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, customers)

    # ================= PRODUCTS =================
    cursor.executemany("""
        INSERT INTO products VALUES (?, ?, ?, ?, ?, ?)
    """, [
        (1, "Wireless Headphones", "Electronics", 199.99, 50, "2024-01-15"),
        (2, "Smart Watch", "Electronics", 299.99, 30, "2024-01-16"),
        (3, "Running Shoes", "Sports", 129.99, 75, "2024-01-17")
    ])

    # ================= EMPLOYEES =================
    cursor.executemany("""
        INSERT INTO employees VALUES (?, ?, ?, ?, ?, ?, ?)
    """, [
        (1, "John", "Smith", "Sales", 55000, "2023-01-15", None),
        (2, "Sarah", "Johnson", "Marketing", 62000, "2023-02-20", 1),
        (3, "Mike", "Davis", "IT", 70000, "2023-03-10", None)
    ])

    conn.commit()

    # ================= VERIFY =================
    for table in ["customers", "products", "employees"]:
        cursor.execute(f"SELECT COUNT(*) FROM {table}")
        print(f"📊 {table}: {cursor.fetchone()[0]} rows")

    conn.close()
    print("\n🎯 sample_database.db READY")


if __name__ == "__main__":
    create_sample_database()
