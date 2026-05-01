-- Sample Database Schema for Customer Segmentation Testing
-- Run this with: sqlite3 sample_database.db < schema.sql

-- Create customers table with required RFM columns
CREATE TABLE customers (
    CUST_ID INTEGER PRIMARY KEY,
    BALANCE REAL NOT NULL,
    PURCHASES REAL NOT NULL,
    PAYMENTS REAL NOT NULL,
    PURCHASES_FREQUENCY REAL NOT NULL,
    BALANCE_FREQUENCY REAL NOT NULL,
    CREDIT_LIMIT REAL,
    CASH_ADVANCE REAL,
    CASH_ADVANCE_FREQUENCY REAL,
    CASH_ADVANCE_TRX INTEGER,
    PURCHASES_TRX INTEGER,
    TENURE INTEGER,
    CREATED_AT TEXT
);

-- Create additional sample tables
CREATE TABLE products (
    PRODUCT_ID INTEGER PRIMARY KEY,
    PRODUCT_NAME TEXT NOT NULL,
    CATEGORY TEXT,
    PRICE REAL,
    STOCK_QUANTITY INTEGER,
    CREATED_AT TEXT
);

CREATE TABLE orders (
    ORDER_ID INTEGER PRIMARY KEY,
    CUST_ID INTEGER,
    ORDER_DATE TEXT,
    TOTAL_AMOUNT REAL,
    STATUS TEXT,
    FOREIGN KEY (CUST_ID) REFERENCES customers (CUST_ID)
);

CREATE TABLE order_items (
    ITEM_ID INTEGER PRIMARY KEY,
    ORDER_ID INTEGER,
    PRODUCT_ID INTEGER,
    QUANTITY INTEGER,
    UNIT_PRICE REAL,
    TOTAL_PRICE REAL,
    FOREIGN KEY (ORDER_ID) REFERENCES orders (ORDER_ID),
    FOREIGN KEY (PRODUCT_ID) REFERENCES products (PRODUCT_ID)
);

CREATE TABLE employees (
    EMPLOYEE_ID INTEGER PRIMARY KEY,
    FIRST_NAME TEXT,
    LAST_NAME TEXT,
    DEPARTMENT TEXT,
    SALARY REAL,
    HIRE_DATE TEXT,
    MANAGER_ID INTEGER
);

-- Insert sample products
INSERT INTO products VALUES
(1, 'Wireless Headphones', 'Electronics', 199.99, 50, '2024-01-15 10:00:00'),
(2, 'Smart Watch', 'Electronics', 299.99, 30, '2024-01-16 11:00:00'),
(3, 'Laptop Backpack', 'Accessories', 79.99, 100, '2024-01-17 12:00:00'),
(4, 'Coffee Maker', 'Appliances', 149.99, 25, '2024-01-18 13:00:00'),
(5, 'Running Shoes', 'Sports', 129.99, 75, '2024-01-19 14:00:00'),
(6, 'Bluetooth Speaker', 'Electronics', 89.99, 60, '2024-01-20 15:00:00'),
(7, 'Yoga Mat', 'Sports', 39.99, 120, '2024-01-21 16:00:00'),
(8, 'Desk Lamp', 'Furniture', 69.99, 40, '2024-01-22 17:00:00'),
(9, 'Water Bottle', 'Accessories', 24.99, 200, '2024-01-23 18:00:00'),
(10, 'Wireless Mouse', 'Electronics', 49.99, 80, '2024-01-24 19:00:00');

-- Insert sample employees
INSERT INTO employees VALUES
(1, 'John', 'Smith', 'Sales', 55000.00, '2023-01-15', NULL),
(2, 'Sarah', 'Johnson', 'Marketing', 62000.00, '2023-02-20', 1),
(3, 'Mike', 'Davis', 'IT', 70000.00, '2023-03-10', NULL),
(4, 'Emily', 'Brown', 'HR', 58000.00, '2023-04-05', 1),
(5, 'David', 'Wilson', 'Finance', 65000.00, '2023-05-12', 3),
(6, 'Lisa', 'Garcia', 'Sales', 52000.00, '2023-06-18', 1),
(7, 'Tom', 'Miller', 'IT', 68000.00, '2023-07-22', 3),
(8, 'Anna', 'Taylor', 'Marketing', 59000.00, '2023-08-30', 2),
(9, 'James', 'Anderson', 'HR', 56000.00, '2023-09-14', 4);