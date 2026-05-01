#!/usr/bin/env python3
"""
Completely fix the database connection method
"""
import re

with open('31-posg.py', 'r') as f:
    content = f.read()

# Find the get_connection method pattern
pattern = r'(@staticmethod\s*\n\s*def get_connection\([^)]*\):.*?)(?=\n\s*@staticmethod|\n\s*def |\Z)'

def fix_get_connection(match):
    method_text = match.group(1)
    
    # Replace with fixed version
    fixed_method = '''@staticmethod
    def get_connection():
        """Get database connection with proper transaction handling"""
        conn = psycopg2.connect(**DB_CONFIG)
        conn.autocommit = False  # Set autocommit first
        register_vector(conn)    # Then register vector type
        return conn'''
    
    return fixed_method

# Apply the fix
content = re.sub(pattern, fix_get_connection, content, flags=re.DOTALL)

with open('31-posg.py', 'w') as f:
    f.write(content)

print("✅ Fixed get_connection method")
