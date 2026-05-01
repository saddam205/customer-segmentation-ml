#!/bin/bash

echo "Starting Customer Segmentation System..."

# Create required directories
mkdir -p logs artifacts uploads static

# Set environment variables
export FLASK_APP=app.py
export FLASK_ENV=production
export PYTHONUNBUFFERED=TRUE

# Install dependencies
pip install -r requirements.txt

# Start Gunicorn
exec gunicorn --bind 0.0.0.0:$PORT --workers 4 --threads 4 --timeout 120 app:app