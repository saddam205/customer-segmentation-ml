#!/usr/bin/env python3
# Script to update DB_CONFIG in 31-posg.py
import sys

# Read the file
with open('31-posg.py', 'r') as f:
    lines = f.readlines()

# New DB_CONFIG configuration
new_config = [
    "DB_CONFIG = {\n",
    "    'host': 'localhost',\n",
    "    'database': 'flask_ml_app',\n",
    "    'user': 'sksaddam',\n",
    "    'password': 'saddam',  # Password you set\n",
    "    'port': 5432\n",
    "}\n"
]

# Find where DB_CONFIG starts (line 58)
start_line = 57  # Python is 0-indexed, line 58 is index 57

# Find where the DB_CONFIG block ends
end_line = start_line
for i in range(start_line, len(lines)):
    if '}' in lines[i] and lines[i].strip().startswith('}'):
        end_line = i
        break

# Replace the old config with new config
lines[start_line:end_line+1] = new_config

# Write back to file
with open('31-posg.py', 'w') as f:
    f.writelines(lines)

print(f"Updated DB_CONFIG from line {start_line+1} to {start_line+len(new_config)}")
print("New configuration:")
for line in new_config:
    print(line.rstrip())
