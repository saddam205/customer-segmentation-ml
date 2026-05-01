#!/usr/bin/env python3
"""
Replace the DatabaseManager class with a working version
"""
import re

with open('31-posg.py', 'r') as f:
    content = f.read()

# Find the DatabaseManager class and replace it
new_database_manager = '''
class DatabaseManager:
    """Fixed database manager with proper transaction handling"""
    
    @staticmethod
    def get_connection():
        """Get database connection - FIXED VERSION"""
        conn = psycopg2.connect(**DB_CONFIG)
        conn.autocommit = False  # Must be set before register_vector
        register_vector(conn)
        return conn
    
    @staticmethod
    def init_database():
        """Initialize database tables"""
        try:
            with DatabaseManager.get_connection() as conn:
                with conn.cursor() as cur:
                    # Create table with pgvector
                    cur.execute("""
                        CREATE TABLE IF NOT EXISTS embeddings (
                            id SERIAL PRIMARY KEY,
                            text TEXT NOT NULL,
                            embedding vector(384),
                            metadata JSONB,
                            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                        )
                    """)
                    
                    # Create index for similarity search
                    cur.execute("""
                        CREATE INDEX IF NOT EXISTS embeddings_embedding_idx 
                        ON embeddings USING ivfflat (embedding vector_cosine_ops)
                    """)
                    
                    conn.commit()
                    logger.info("✅ Database initialized with pgvector support")
                    return True
                    
        except Exception as e:
            logger.error(f"❌ Database initialization failed: {e}")
            return False
    
    @staticmethod
    def insert_embedding(text, embedding, metadata=None):
        """Insert text with its embedding"""
        try:
            with DatabaseManager.get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute("""
                        INSERT INTO embeddings (text, embedding, metadata)
                        VALUES (%s, %s, %s)
                        RETURNING id
                    """, (text, embedding, json.dumps(metadata) if metadata else None))
                    
                    doc_id = cur.fetchone()[0]
                    conn.commit()
                    return doc_id
        except Exception as e:
            logger.error(f"Error inserting embedding: {e}")
            return None
    
    @staticmethod
    def search_similar(query_embedding, limit=5):
        """Search for similar embeddings"""
        try:
            with DatabaseManager.get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute("""
                        SELECT id, text, metadata,
                               1 - (embedding <=> %s) as similarity
                        FROM embeddings
                        ORDER BY embedding <=> %s
                        LIMIT %s
                    """, (query_embedding, query_embedding, limit))
                    
                    results = cur.fetchall()
                    return [{
                        'id': row[0],
                        'text': row[1],
                        'metadata': json.loads(row[2]) if row[2] else {},
                        'similarity': row[3]
                    } for row in results]
        except Exception as e:
            logger.error(f"Error searching similar: {e}")
            return []
'''

# Replace from "class DatabaseManager:" to next class definition
pattern = r'class DatabaseManager:.*?(?=class \w+:|def \w+\(|if __name__)'
content = re.sub(pattern, new_database_manager, content, flags=re.DOTALL)

with open('31-posg.py', 'w') as f:
    f.write(content)

print("✅ Replaced DatabaseManager class with fixed version")
