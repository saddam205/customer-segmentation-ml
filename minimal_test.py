#!/usr/bin/env python3
"""
Minimal test of database connection without the full app
"""
import psycopg2
from pgvector.psycopg2 import register_vector

DB_CONFIG = {
    'host': 'localhost',
    'database': 'flask_ml_app',
    'user': 'sksaddam',
    'password': 'saddam',
    'port': 5432
}

def test_database_initialization():
    """Test just the database initialization part"""
    print("Testing database initialization...")
    
    try:
        # Create connection (same as get_connection should)
        conn = psycopg2.connect(**DB_CONFIG)
        conn.autocommit = False
        register_vector(conn)
        print("✅ Connection created successfully")
        
        # Try to create a table (like init_database does)
        with conn.cursor() as cur:
            # Check if pgvector extension exists
            cur.execute("SELECT 1 FROM pg_extension WHERE extname = 'vector'")
            if cur.fetchone():
                print("✅ pgvector extension is installed")
            
            # Create a test table
            cur.execute("""
                CREATE TABLE IF NOT EXISTS test_init (
                    id SERIAL PRIMARY KEY,
                    name TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            print("✅ Table creation successful")
            
            # Insert test data
            cur.execute("INSERT INTO test_init (name) VALUES (%s)", ("test",))
            print("✅ Insert successful")
            
            # Query data
            cur.execute("SELECT COUNT(*) FROM test_init")
            count = cur.fetchone()[0]
            print(f"✅ Query successful: {count} rows")
            
            # Clean up
            cur.execute("DROP TABLE test_init")
            print("✅ Cleanup successful")
        
        conn.commit()
        conn.close()
        print("✅ All database operations completed successfully")
        return True
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_database_initialization()
    exit(0 if success else 1)
