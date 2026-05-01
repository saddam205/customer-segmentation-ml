#!/usr/bin/env python3
import psycopg2

# Test the exact configuration from your file
config = {
    'host': 'localhost',
    'database': 'flask_ml_app',
    'user': 'sksaddam',
    'password': 'saddam',
    'port': 5432
}

print("Testing PostgreSQL connection with:")
print(f"  User: {config['user']}")
print(f"  Password: {config['password']}")
print(f"  Database: {config['database']}")

try:
    conn = psycopg2.connect(**config)
    print("\n✅ Connection successful!")
    
    with conn.cursor() as cur:
        # Test basic queries
        cur.execute("SELECT version();")
        print(f"PostgreSQL: {cur.fetchone()[0]}")
        
        cur.execute("SELECT current_user, current_database();")
        user, db = cur.fetchone()
        print(f"Connected as: {user} to database: {db}")
        
        # Try to enable pgvector
        try:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            print("✅ pgvector extension enabled")
        except Exception as e:
            print(f"⚠️ Note about pgvector: {e}")
    
    conn.close()
    
except psycopg2.OperationalError as e:
    print(f"\n❌ Connection failed: {e}")
    print("\nTroubleshooting:")
    print("1. Make sure PostgreSQL is running: sudo service postgresql status")
    print("2. Check if user exists: sudo -u postgres psql -c '\\du'")
    print("3. Try connecting manually: psql -h localhost -U sksaddam -d flask_ml_app")
except Exception as e:
    print(f"\n❌ Error: {e}")