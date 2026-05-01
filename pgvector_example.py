#!/usr/bin/env python3
"""
Example of using pgvector with PostgreSQL for vector similarity search
"""
import psycopg2
from psycopg2.extras import RealDictCursor
import numpy as np
from sentence_transformers import SentenceTransformer

# Install pgvector extension in PostgreSQL first:
# CREATE EXTENSION IF NOT EXISTS vector;

class PgVectorStore:
    def __init__(self, connection_string):
        self.connection_string = connection_string
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        self.dimension = 384  # Dimension of all-MiniLM-L6-v2 embeddings
        
    def get_connection(self):
        """Get database connection"""
        return psycopg2.connect(self.connection_string)
    
    def create_table(self, table_name="documents"):
        """Create table with vector column"""
        with self.get_connection() as conn:
            with conn.cursor() as cur:
                # Create table with vector column
                cur.execute(f"""
                    CREATE TABLE IF NOT EXISTS {table_name} (
                        id SERIAL PRIMARY KEY,
                        content TEXT NOT NULL,
                        embedding vector({self.dimension}),
                        metadata JSONB,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    )
                """)
                
                # Create index for similarity search
                cur.execute(f"""
                    CREATE INDEX IF NOT EXISTS {table_name}_embedding_idx 
                    ON {table_name} 
                    USING ivfflat (embedding vector_cosine_ops)
                """)
                conn.commit()
        print(f"Table '{table_name}' created with vector support")
    
    def insert_document(self, content, metadata=None, table_name="documents"):
        """Insert a document with its embedding"""
        # Generate embedding
        embedding = self.model.encode(content)
        
        with self.get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(f"""
                    INSERT INTO {table_name} (content, embedding, metadata)
                    VALUES (%s, %s, %s)
                    RETURNING id
                """, (content, embedding.tolist(), metadata))
                doc_id = cur.fetchone()[0]
                conn.commit()
        return doc_id
    
    def search_similar(self, query, limit=5, table_name="documents"):
        """Search for similar documents"""
        # Generate query embedding
        query_embedding = self.model.encode(query)
        
        with self.get_connection() as conn:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute(f"""
                    SELECT 
                        id,
                        content,
                        metadata,
                        1 - (embedding <=> %s) as similarity
                    FROM {table_name}
                    ORDER BY embedding <=> %s
                    LIMIT %s
                """, (query_embedding.tolist(), query_embedding.tolist(), limit))
                
                results = cur.fetchall()
                return results
    
    def batch_insert(self, documents, metadata_list=None, table_name="documents"):
        """Insert multiple documents"""
        if metadata_list is None:
            metadata_list = [None] * len(documents)
        
        embeddings = self.model.encode(documents)
        
        with self.get_connection() as conn:
            with conn.cursor() as cur:
                # Prepare data
                data = [(doc, emb.tolist(), meta) 
                       for doc, emb, meta in zip(documents, embeddings, metadata_list)]
                
                # Use executemany for batch insert
                cur.executemany(f"""
                    INSERT INTO {table_name} (content, embedding, metadata)
                    VALUES (%s, %s, %s)
                """, data)
                conn.commit()
        
        print(f"Inserted {len(documents)} documents")

# Example usage
if __name__ == "__main__":
    # PostgreSQL connection string
    # Format: postgresql://username:password@host:port/database
    connection_string = "postgresql://postgres:password@localhost:5432/vectordb"
    
    # Initialize vector store
    vector_store = PgVectorStore(connection_string)
    
    # Create table
    vector_store.create_table()
    
    # Insert sample documents
    documents = [
        "Machine learning is a subset of artificial intelligence.",
        "Deep learning uses neural networks with multiple layers.",
        "Natural language processing helps computers understand human language.",
        "Computer vision enables machines to interpret visual information.",
        "Reinforcement learning agents learn by interacting with environments."
    ]
    
    print("Inserting documents...")
    for doc in documents:
        doc_id = vector_store.insert_document(doc)
        print(f"Inserted document {doc_id}: {doc[:50]}...")
    
    # Search for similar documents
    query = "How do computers understand language?"
    print(f"\nSearching for: '{query}'")
    
    results = vector_store.search_similar(query, limit=3)
    
    print("\nSearch results:")
    for i, result in enumerate(results, 1):
        print(f"{i}. Similarity: {result['similarity']:.4f}")
        print(f"   Content: {result['content']}")
        print()