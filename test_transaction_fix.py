#!/usr/bin/env python3
import psycopg2
from pgvector.psycopg2 import register_vector

DB_CONFIG = {
    'host': 'localhost',
    'database': 'flask_ml_app',
    'user': 'sksaddam',
    'password': 'saddam',
    'port': 5432
}

def test_connection():
    """Test the fixed connection pattern"""
    try:
        # Method 1: Correct way (what we want)
        print("Testing correct connection pattern...")
        conn = psycopg2.connect(**DB_CONFIG)
        conn.autocommit = False  # Set BEFORE any operations
        register_vector(conn)
        print("✅ Connection created with autocommit=False")
        
        # Test a transaction
        with conn.cursor() as cur:
            cur.execute("SELECT 1")
            print("✅ Query executed successfully")
        
        conn.close()
        
        # Method 2: Test inside a transaction (what was failing)
        print("\nTesting problematic pattern...")
        conn2 = psycopg2.connect(**DB_CONFIG)
        
        # Start a transaction
        with conn2.cursor() as cur:
            cur.execute("BEGIN")
            
            try:
                # This should fail
                conn2.autocommit = False
                print("❌ Unexpected: autocommit change worked inside transaction")
            except Exception as e:
                print(f"✅ Expected error: {e}")
        
        conn2.close()
        return True
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    test_connection()
