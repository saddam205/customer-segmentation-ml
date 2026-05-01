# create_sample_db.py
import sqlite3
import pandas as pd
from datetime import datetime, timedelta
import random

def create_sample_database(db_name='sample_database.db'):
    """Create a sample SQLite database with multiple tables"""
    
    # Connect to SQLite database (creates file if it doesn't exist)
    conn = sqlite3.connect(db_name)
    cursor = conn.cursor()
    
    print(f"Creating sample database: {db_name}")
    
    # ========== CUSTOMERS TABLE ==========
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS customers (
        customer_id INTEGER PRIMARY KEY AUTOINCREMENT,
        first_name TEXT NOT NULL,
        last_name TEXT NOT NULL,
        email TEXT UNIQUE NOT NULL,
        phone TEXT,
        city TEXT,
        country TEXT DEFAULT 'USA',
        registration_date DATE,
        customer_type TEXT CHECK(customer_type IN ('Regular', 'Premium', 'VIP')),
        credit_score INTEGER CHECK(credit_score BETWEEN 300 AND 850)
    )
    ''')
    
    # Sample customer data
    customers_data = [
        ('John', 'Doe', 'john.doe@email.com', '555-0101', 'New York', 'USA', '2023-01-15', 'Regular', 720),
        ('Jane', 'Smith', 'jane.smith@email.com', '555-0102', 'Los Angeles', 'USA', '2023-02-20', 'Premium', 780),
        ('Bob', 'Johnson', 'bob.johnson@email.com', '555-0103', 'Chicago', 'USA', '2023-03-10', 'VIP', 810),
        ('Alice', 'Williams', 'alice.williams@email.com', '555-0104', 'Houston', 'USA', '2023-04-05', 'Regular', 690),
        ('Charlie', 'Brown', 'charlie.brown@email.com', '555-0105', 'Phoenix', 'USA', '2023-05-12', 'Premium', 750),
        ('Eva', 'Davis', 'eva.davis@email.com', '555-0106', 'Philadelphia', 'USA', '2023-06-18', 'Regular', 710),
        ('Frank', 'Miller', 'frank.miller@email.com', '555-0107', 'San Antonio', 'USA', '2023-07-22', 'VIP', 790),
        ('Grace', 'Wilson', 'grace.wilson@email.com', '555-0108', 'San Diego', 'USA', '2023-08-30', 'Premium', 760),
        ('Henry', 'Moore', 'henry.moore@email.com', '555-0109', 'Dallas', 'USA', '2023-09-14', 'Regular', 680),
        ('Ivy', 'Taylor', 'ivy.taylor@email.com', '555-0110', 'San Jose', 'USA', '2023-10-25', 'VIP', 820)
    ]
    
    cursor.executemany('''
    INSERT OR IGNORE INTO customers 
    (first_name, last_name, email, phone, city, country, registration_date, customer_type, credit_score)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    ''', customers_data)
    
    # ========== PRODUCTS TABLE ==========
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS products (
        product_id INTEGER PRIMARY KEY AUTOINCREMENT,
        product_name TEXT NOT NULL,
        category TEXT NOT NULL,
        price DECIMAL(10, 2) NOT NULL,
        cost DECIMAL(10, 2) NOT NULL,
        stock_quantity INTEGER NOT NULL,
        supplier TEXT,
        rating DECIMAL(3, 2) CHECK(rating BETWEEN 0 AND 5),
        is_active BOOLEAN DEFAULT 1
    )
    ''')
    
    # Sample product data
    products_data = [
        ('Laptop Pro', 'Electronics', 1299.99, 850.00, 45, 'TechSuppliers Inc.', 4.5, 1),
        ('Wireless Mouse', 'Electronics', 29.99, 12.50, 150, 'TechSuppliers Inc.', 4.2, 1),
        ('Office Chair', 'Furniture', 249.99, 150.00, 30, 'Furniture World', 4.3, 1),
        ('Desk Lamp', 'Home Goods', 39.99, 18.00, 85, 'Home Essentials', 4.0, 1),
        ('Coffee Maker', 'Appliances', 89.99, 45.00, 60, 'Appliance Corp', 4.6, 1),
        ('Notebook Set', 'Stationery', 19.99, 8.00, 200, 'Paper Products Co.', 4.1, 1),
        ('Backpack', 'Accessories', 59.99, 25.00, 75, 'Accessory World', 4.4, 1),
        ('Water Bottle', 'Accessories', 24.99, 9.00, 120, 'Accessory World', 4.7, 1),
        ('Monitor 24"', 'Electronics', 199.99, 120.00, 25, 'TechSuppliers Inc.', 4.3, 1),
        ('Keyboard', 'Electronics', 79.99, 35.00, 90, 'TechSuppliers Inc.', 4.0, 1)
    ]
    
    cursor.executemany('''
    INSERT OR IGNORE INTO products 
    (product_name, category, price, cost, stock_quantity, supplier, rating, is_active)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    ''', products_data)
    
    # ========== ORDERS TABLE ==========
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS orders (
        order_id INTEGER PRIMARY KEY AUTOINCREMENT,
        customer_id INTEGER NOT NULL,
        order_date DATE NOT NULL,
        status TEXT CHECK(status IN ('Pending', 'Processing', 'Shipped', 'Delivered', 'Cancelled')),
        total_amount DECIMAL(10, 2) NOT NULL,
        shipping_city TEXT,
        payment_method TEXT CHECK(payment_method IN ('Credit Card', 'PayPal', 'Bank Transfer', 'Cash')),
        FOREIGN KEY (customer_id) REFERENCES customers (customer_id)
    )
    ''')
    
    # Generate sample orders
    orders_data = []
    for i in range(1, 21):
        customer_id = random.randint(1, 10)
        order_date = (datetime(2023, 1, 1) + timedelta(days=random.randint(0, 300))).strftime('%Y-%m-%d')
        status = random.choice(['Pending', 'Processing', 'Shipped', 'Delivered'])
        total_amount = round(random.uniform(50, 500), 2)
        shipping_city = random.choice(['New York', 'Los Angeles', 'Chicago', 'Houston', 'Phoenix'])
        payment_method = random.choice(['Credit Card', 'PayPal', 'Bank Transfer'])
        
        orders_data.append((
            customer_id, order_date, status, total_amount, 
            shipping_city, payment_method
        ))
    
    cursor.executemany('''
    INSERT OR IGNORE INTO orders 
    (customer_id, order_date, status, total_amount, shipping_city, payment_method)
    VALUES (?, ?, ?, ?, ?, ?)
    ''', orders_data)
    
    # ========== ORDER_ITEMS TABLE ==========
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS order_items (
        order_item_id INTEGER PRIMARY KEY AUTOINCREMENT,
        order_id INTEGER NOT NULL,
        product_id INTEGER NOT NULL,
        quantity INTEGER NOT NULL CHECK(quantity > 0),
        unit_price DECIMAL(10, 2) NOT NULL,
        discount DECIMAL(5, 2) DEFAULT 0.00,
        FOREIGN KEY (order_id) REFERENCES orders (order_id),
        FOREIGN KEY (product_id) REFERENCES products (product_id)
    )
    ''')
    
    # Generate sample order items
    order_items_data = []
    for order_id in range(1, 21):
        num_items = random.randint(1, 4)
        for _ in range(num_items):
            product_id = random.randint(1, 10)
            quantity = random.randint(1, 3)
            unit_price = round(random.uniform(10, 300), 2)
            discount = round(random.uniform(0, 20), 2)
            
            order_items_data.append((
                order_id, product_id, quantity, unit_price, discount
            ))
    
    cursor.executemany('''
    INSERT OR IGNORE INTO order_items 
    (order_id, product_id, quantity, unit_price, discount)
    VALUES (?, ?, ?, ?, ?)
    ''', order_items_data)
    
    # ========== EMPLOYEES TABLE ==========
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS employees (
        employee_id INTEGER PRIMARY KEY AUTOINCREMENT,
        first_name TEXT NOT NULL,
        last_name TEXT NOT NULL,
        department TEXT NOT NULL,
        position TEXT NOT NULL,
        salary DECIMAL(10, 2) NOT NULL,
        hire_date DATE NOT NULL,
        email TEXT UNIQUE NOT NULL,
        manager_id INTEGER,
        FOREIGN KEY (manager_id) REFERENCES employees (employee_id)
    )
    ''')
    
    employees_data = [
        ('Michael', 'Scott', 'Management', 'Regional Manager', 75000.00, '2018-03-15', 'michael.scott@company.com', None),
        ('Dwight', 'Schrute', 'Sales', 'Assistant Regional Manager', 55000.00, '2019-05-20', 'dwight.schrute@company.com', 1),
        ('Jim', 'Halpert', 'Sales', 'Sales Representative', 52000.00, '2019-06-10', 'jim.halpert@company.com', 1),
        ('Pam', 'Beesly', 'Administration', 'Receptionist', 45000.00, '2019-07-15', 'pam.beesly@company.com', 1),
        ('Angela', 'Martin', 'Accounting', 'Accountant', 58000.00, '2020-01-10', 'angela.martin@company.com', 1),
        ('Kevin', 'Malone', 'Accounting', 'Accountant', 53000.00, '2020-02-15', 'kevin.malone@company.com', 5),
        ('Stanley', 'Hudson', 'Sales', 'Sales Representative', 54000.00, '2018-11-20', 'stanley.hudson@company.com', 1)
    ]
    
    cursor.executemany('''
    INSERT OR IGNORE INTO employees 
    (first_name, last_name, department, position, salary, hire_date, email, manager_id)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    ''', employees_data)
    
    # ========== SAMPLE ANALYTICS QUERY VIEW ==========
    cursor.execute('''
    CREATE VIEW IF NOT EXISTS sales_summary AS
    SELECT 
        o.order_date,
        c.first_name || ' ' || c.last_name as customer_name,
        COUNT(oi.order_item_id) as items_count,
        SUM(oi.quantity * oi.unit_price * (1 - oi.discount/100)) as total_sales,
        AVG(oi.quantity * oi.unit_price * (1 - oi.discount/100)) as avg_order_value,
        o.status
    FROM orders o
    JOIN customers c ON o.customer_id = c.customer_id
    JOIN order_items oi ON o.order_id = oi.order_id
    GROUP BY o.order_id
    ORDER BY o.order_date DESC
    ''')
    
    # Commit changes and close connection
    conn.commit()
    
    # Print database statistics
    print("\n📊 Database Statistics:")
    tables = ['customers', 'products', 'orders', 'order_items', 'employees']
    for table in tables:
        cursor.execute(f"SELECT COUNT(*) FROM {table}")
        count = cursor.fetchone()[0]
        print(f"  {table.capitalize()}: {count} records")
    
    cursor.execute("SELECT COUNT(*) FROM sales_summary")
    view_count = cursor.fetchone()[0]
    print(f"  Sales Summary View: {view_count} records")
    
    print(f"\n✅ Sample database '{db_name}' created successfully!")
    
    # Show sample queries
    print("\n📝 Sample Queries you can use:")
    print("1. SELECT * FROM customers LIMIT 5")
    print("2. SELECT product_name, category, price FROM products WHERE price > 100")
    print("3. SELECT * FROM orders WHERE status = 'Delivered'")
    print("4. SELECT c.first_name, o.order_date, o.total_amount FROM customers c JOIN orders o ON c.customer_id = o.customer_id")
    print("5. SELECT * FROM sales_summary")
    
    conn.close()
    return db_name

if __name__ == "__main__":
    # Create the sample database
    db_file = create_sample_database()
    
    # Optional: Create a smaller version for testing
    create_sample_database('small_sample.db')