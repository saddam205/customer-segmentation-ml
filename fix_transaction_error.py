#!/usr/bin/env python3
"""
Fix the 'set_session cannot be used inside a transaction' error
"""
import re

with open('31-posg.py', 'r') as f:
    lines = f.readlines()

# Find the get_connection method
for i, line in enumerate(lines):
    if 'def get_connection' in line:
        # Look for the method body
        for j in range(i, min(i+20, len(lines))):
            if 'conn = psycopg2.connect' in lines[j]:
                # Found connection creation
                # Insert autocommit setting after connection
                indent = len(lines[j]) - len(lines[j].lstrip())
                indent_str = ' ' * indent
                
                # Check if autocommit is already set
                has_autocommit = any('autocommit' in lines[k] for k in range(j, j+5))
                
                if not has_autocommit:
                    # Insert autocommit = False after connection
                    lines.insert(j + 1, f'{indent_str}conn.autocommit = False\n')
                    print(f"Inserted autocommit = False at line {j+2}")
                break
        break

# Also check for register_vector - it should come AFTER autocommit
for i, line in enumerate(lines):
    if 'register_vector' in line and 'conn' in line:
        # Make sure autocommit is set before register_vector
        for j in range(max(0, i-5), i):
            if 'autocommit' in lines[j]:
                print(f"autocommit is set before register_vector at line {j+1}")
                break
        else:
            print("Warning: register_vector found but no autocommit before it")

with open('31-posg.py', 'w') as f:
    f.writelines(lines)

print("✅ Applied fix for transaction error")
