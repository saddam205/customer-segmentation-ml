#!/usr/bin/env python3
"""
SQLite version with vector similarity using FAISS or in-memory
"""
import sqlite3
import json
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss  # For vector similarity search
import pickle
from datetime import datetime
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SQLiteVectorStore:
    def __init__(self, db_path="vector_store.db"):
        self.db_path = db_path
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        self.dimension = 384
        self.index = None
        self.documents = []
        
        # Initialize database and FAISS index
        self.init_database()
        self.init_faiss_index()
    
    def init_database(self):
        """Initialize SQLite database"""
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row
        cursor = self.conn.cursor()
        
        # Create documents table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                content TEXT NOT NULL,
                embedding BLOB,  # Store embeddings as pickle
                metadata TEXT,   # Store as JSON
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Create index for faster searches
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_created ON documents(created_at)')
        
        self.conn.commit()
        logger.info("SQLite database initialized")
    
    def init_faiss_index(self):
        """Initialize FAISS index for similarity search"""
        self.index = faiss.IndexFlatIP(self.dimension)  # Inner product (cosine similarity)
    
    def insert_document(self, content, metadata=None):
        """Insert document with embedding"""
        # Generate embedding
        embedding = self.model.encode(content).astype('float32')
        
        # Add to FAISS index
        self.index.add(embedding.reshape(1, -1))
        self.documents.append({
            'content': content,
            'metadata': metadata,
            'embedding': embedding
        })
        
        # Store in SQLite
        cursor = self.conn.cursor()
        cursor.execute('''
            INSERT INTO documents (content, embedding, metadata)
            VALUES (?, ?, ?)
        ''', (content, pickle.dumps(embedding), json.dumps(metadata) if metadata else None))
        
        self.conn.commit()
        doc_id = cursor.lastrowid
        logger.info(f"Inserted document {doc_id}")
        return doc_id
    
    def search_similar(self, query, limit=5):
        """Search for similar documents"""
        # Generate query embedding
        query_embedding = self.model.encode(query).astype('float32').reshape(1, -1)
        
        # Search in FAISS index
        distances, indices = self.index.search(query_embedding, limit)
        
        # Get results
        results = []
        for i, idx in enumerate(indices[0]):
            if idx < len(self.documents) and idx >= 0:
                doc = self.documents[idx]
                results.append({
                    'id': idx + 1,  # FAISS indices are 0-based
                    'content': doc['content'],
                    'metadata': doc['metadata'],
                    'similarity': float(distances[0][i])  # FAISS returns inner product
                })
        
        return results
    
    def get_all_documents(self):
        """Get all documents from database"""
        cursor = self.conn.cursor()
        cursor.execute('SELECT * FROM documents ORDER BY created_at DESC')
        return cursor.fetchall()
    
    def close(self):
        """Close database connection"""
        self.conn.close()

# Flask app with SQLite
from flask import Flask, request, jsonify

app = Flask(__name__)
vector_store = SQLiteVectorStore()

@app.route('/api/vector/insert', methods=['POST'])
def insert_document():
    """Insert a document with vector embedding"""
    data = request.get_json()
    content = data.get('content', '')
    metadata = data.get('metadata', {})
    
    if not content:
        return jsonify({'error': 'Content is required'}), 400
    
    try:
        doc_id = vector_store.insert_document(content, metadata)
        return jsonify({
            'success': True,
            'id': doc_id,
            'message': 'Document inserted successfully'
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/vector/search', methods=['POST'])
def search_documents():
    """Search for similar documents"""
    data = request.get_json()
    query = data.get('query', '')
    limit = data.get('limit', 5)
    
    if not query:
        return jsonify({'error': 'Query is required'}), 400
    
    try:
        results = vector_store.search_similar(query, limit)
        return jsonify({
            'success': True,
            'results': results,
            'count': len(results)
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/vector/documents', methods=['GET'])
def list_documents():
    """List all documents"""
    try:
        documents = vector_store.get_all_documents()
        results = []
        for doc in documents:
            results.append({
                'id': doc['id'],
                'content': doc['content'],
                'metadata': json.loads(doc['metadata']) if doc['metadata'] else {},
                'created_at': doc['created_at']
            })
        
        return jsonify({
            'success': True,
            'documents': results,
            'count': len(results)
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'database': 'SQLite',
        'vector_store': 'FAISS + Sentence Transformers',
        'model': 'all-MiniLM-L6-v2'
    })

if __name__ == '__main__':
    # Insert some sample data
    sample_docs = [
        "Machine learning enables computers to learn from data.",
        "Deep learning uses neural networks with multiple layers.",
        "Natural language processing helps computers understand human language.",
        "Computer vision allows machines to interpret visual information.",
        "Reinforcement learning agents learn through trial and error."
    ]
    
    print("Inserting sample documents...")
    for doc in sample_docs:
        vector_store.insert_document(doc, {'type': 'sample', 'source': 'demo'})
    
    print("Starting Flask app...")
    app.run(host='0.0.0.0', port=5000, debug=True)
    