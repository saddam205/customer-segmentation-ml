#!/bin/bash

# PostgreSQL setup script for Customer Segmentation System

echo "Setting up PostgreSQL for Customer Segmentation System..."
echo "======================================================"

# Set environment variables for PostgreSQL
export DB_HOST="localhost"
export DB_NAME="customer_segmentation"
export DB_USER="postgres"
export DB_PASSWORD="saddam"  # Change this!
export DB_PORT="5432"

# Check if PostgreSQL is running
if ! pg_isready -h $DB_HOST -p $DB_PORT; then
    echo "PostgreSQL is not running. Starting PostgreSQL..."
    
    # Try to start PostgreSQL (Ubuntu/Debian)
    sudo systemctl start postgresql 2>/dev/null || \
    sudo service postgresql start 2>/dev/null || \
    echo "Please start PostgreSQL manually and run this script again."
    exit 1
fi

echo "PostgreSQL is running."

# Create database if it doesn't exist
sudo -u postgres psql -c "SELECT 1 FROM pg_database WHERE datname = '$DB_NAME'" | grep -q 1 || \
sudo -u postgres psql -c "CREATE DATABASE $DB_NAME;"

echo "Database '$DB_NAME' created or already exists."

# Create user if it doesn't exist
sudo -u postgres psql -c "SELECT 1 FROM pg_roles WHERE rolname = '$DB_USER'" | grep -q 1 || \
sudo -u postgres psql -c "CREATE USER $DB_USER WITH PASSWORD '$DB_PASSWORD';"

echo "User '$DB_USER' created or already exists."

# Grant privileges
sudo -u postgres psql -c "GRANT ALL PRIVILEGES ON DATABASE $DB_NAME TO $DB_USER;"

# Enable pgvector extension
sudo -u postgres psql -d $DB_NAME -c "CREATE EXTENSION IF NOT EXISTS vector;"

echo "pgvector extension enabled."

# Create a .env file with database configuration
cat > .env << EOF
# Database Configuration
DB_HOST=$DB_HOST
DB_NAME=$DB_NAME
DB_USER=$DB_USER
DB_PASSWORD=$DB_PASSWORD
DB_PORT=$DB_PORT

# Redis Configuration (optional)
REDIS_HOST=localhost
REDIS_PORT=6379

# OpenAI Configuration (optional)
OPENAI_API_KEY=your_openai_api_key_here

# Flask Secret Key
SECRET_KEY=$(openssl rand -hex 32)
EOF

echo ".env file created with database configuration."
echo ""
echo "Next steps:"
echo "1. Review the .env file and update passwords as needed"
echo "2. Run the application: python3 31-posg.py"
echo "3. Access the application at: http://localhost:5000"