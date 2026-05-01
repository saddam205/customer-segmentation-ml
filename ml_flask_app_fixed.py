#!/usr/bin/env python3
"""
Comprehensive ML Flask Application
Includes: Sentence Transformers, ML models, and API endpoints
"""
import os
import json
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from sentence_transformers import SentenceTransformer, util
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# Try to import psutil, but handle if not available
try:
    import psutil
    PSUTIL_AVAILABLE = True
except ImportError:
    PSUTIL_AVAILABLE = False
    print("Note: psutil not installed. Memory usage will not be displayed.")

# Initialize Flask app
app = Flask(__name__)
CORS(app)  # Enable CORS for all routes
app.secret_key = os.environ.get('SECRET_KEY', 'dev-secret-key-123')

# Global variables for models
sentence_model = None
ml_model = None
scaler = None

def load_models():
    """Load all ML models"""
    global sentence_model, ml_model, scaler
    
    print("Loading models...")
    
    # Load sentence transformer model
    try:
        sentence_model = SentenceTransformer('all-MiniLM-L6-v2')
        print(f"✓ Sentence Transformer loaded ({sentence_model.get_sentence_embedding_dimension()}D)")
    except Exception as e:
        print(f"✗ Failed to load sentence transformer: {e}")
    
    # Try to load pre-trained ML model
    try:
        if os.path.exists('ml_model.pkl'):
            ml_model = joblib.load('ml_model.pkl')
            print("✓ Pre-trained ML model loaded")
        else:
            # Create a dummy model for demo
            ml_model = RandomForestClassifier(n_estimators=10, random_state=42)
            print("✓ Created demo ML model")
    except Exception as e:
        print(f"✗ Failed to load ML model: {e}")
    
    # Initialize scaler
    scaler = StandardScaler()
    print("✓ Scaler initialized")

# Load models when app starts
load_models()

@app.route('/')
def home():
    """Home page with API documentation"""
    return jsonify({
        'app': 'ML Flask Application',
        'version': '1.0.0',
        'endpoints': {
            '/': 'API documentation',
            '/health': 'Health check',
            '/api/embed': 'Get text embeddings (POST)',
            '/api/similarity': 'Calculate text similarity (POST)',
            '/api/search': 'Semantic search (POST)',
            '/api/predict': 'ML prediction (POST)',
            '/api/train': 'Train ML model (POST)',
            '/api/models': 'List available models (GET)'
        },
        'models_loaded': {
            'sentence_transformer': sentence_model is not None,
            'ml_model': ml_model is not None
        }
    })

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    memory_info = 'unknown'
    if PSUTIL_AVAILABLE:
        memory_info = f"{psutil.Process().memory_info().rss / 1024 / 1024:.2f} MB"
    
    return jsonify({
        'status': 'healthy',
        'sentence_model_loaded': sentence_model is not None,
        'ml_model_loaded': ml_model is not None,
        'memory_usage': memory_info,
        'psutil_available': PSUTIL_AVAILABLE
    })

@app.route('/api/embed', methods=['POST'])
def get_embeddings():
    """Get embeddings for text"""
    if not sentence_model:
        return jsonify({'error': 'Sentence model not loaded'}), 500
    
    data = request.get_json()
    if not data or 'text' not in data:
        return jsonify({'error': 'Missing "text" field'}), 400
    
    text = data['text']
    is_batch = isinstance(text, list)
    
    try:
        embeddings = sentence_model.encode(text, convert_to_numpy=True)
        
        # Convert to list for JSON
        if is_batch:
            embeddings_list = embeddings.tolist()
        else:
            embeddings_list = embeddings.tolist() if len(embeddings.shape) == 1 else embeddings.tolist()[0]
        
        return jsonify({
            'success': True,
            'embeddings': embeddings_list,
            'dimensions': embeddings.shape[-1],
            'is_batch': is_batch,
            'count': len(text) if is_batch else 1
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/similarity', methods=['POST'])
def calculate_similarity():
    """Calculate similarity between texts"""
    if not sentence_model:
        return jsonify({'error': 'Sentence model not loaded'}), 500
    
    data = request.get_json()
    text1 = data.get('text1', '')
    text2 = data.get('text2', '')
    
    if not text1 or not text2:
        return jsonify({'error': 'Both text1 and text2 are required'}), 400
    
    try:
        # Encode both texts
        embedding1 = sentence_model.encode(text1, convert_to_numpy=True)
        embedding2 = sentence_model.encode(text2, convert_to_numpy=True)
        
        # Calculate cosine similarity
        similarity = util.cos_sim(embedding1, embedding2).item()
        
        # Interpretation
        if similarity > 0.8:
            interpretation = "Very similar meaning"
        elif similarity > 0.6:
            interpretation = "Similar meaning"
        elif similarity > 0.4:
            interpretation = "Somewhat related"
        elif similarity > 0.2:
            interpretation = "Slightly related"
        elif similarity > 0:
            interpretation = "Minimal relation"
        else:
            interpretation = "Opposite meaning"
        
        return jsonify({
            'success': True,
            'similarity': float(similarity),
            'interpretation': interpretation,
            'text1_preview': text1[:100] + '...' if len(text1) > 100 else text1,
            'text2_preview': text2[:100] + '...' if len(text2) > 100 else text2
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/search', methods=['POST'])
def semantic_search():
    """Semantic search in a corpus"""
    if not sentence_model:
        return jsonify({'error': 'Sentence model not loaded'}), 500
    
    data = request.get_json()
    query = data.get('query', '')
    corpus = data.get('corpus', [])
    top_k = data.get('top_k', 5)
    
    if not query:
        return jsonify({'error': 'Query text is required'}), 400
    
    if not corpus:
        # Use a demo corpus
        corpus = [
            "Machine learning is a subset of artificial intelligence.",
            "Deep learning uses neural networks with multiple layers.",
            "Natural language processing deals with text understanding.",
            "Computer vision enables machines to see and interpret images.",
            "Reinforcement learning is about learning from rewards."
        ]
    
    try:
        # Encode query and corpus
        query_embedding = sentence_model.encode(query, convert_to_numpy=True)
        corpus_embeddings = sentence_model.encode(corpus, convert_to_numpy=True)
        
        # Calculate similarities
        similarities = util.cos_sim(query_embedding, corpus_embeddings)[0]
        
        # Get top-k results
        top_results = []
        for idx in similarities.argsort(descending=True)[:top_k]:
            top_results.append({
                'text': corpus[idx],
                'similarity': float(similarities[idx]),
                'rank': len(top_results) + 1
            })
        
        return jsonify({
            'success': True,
            'query': query,
            'results': top_results,
            'total_corpus_size': len(corpus)
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/predict', methods=['POST'])
def predict():
    """Make predictions using ML model"""
    if not ml_model:
        return jsonify({'error': 'ML model not loaded'}), 500
    
    data = request.get_json()
    features = data.get('features', [])
    
    if not features:
        return jsonify({'error': 'Features array is required'}), 400
    
    try:
        # Convert to numpy array and scale
        features_array = np.array(features).reshape(1, -1)
        
        # Make prediction
        prediction = ml_model.predict(features_array)
        probabilities = ml_model.predict_proba(features_array) if hasattr(ml_model, 'predict_proba') else []
        
        return jsonify({
            'success': True,
            'prediction': int(prediction[0]) if len(prediction) == 1 else prediction.tolist(),
            'probabilities': probabilities.tolist() if len(probabilities) > 0 else [],
            'feature_count': len(features)
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/train', methods=['POST'])
def train_model():
    """Train a simple ML model (demo)"""
    data = request.get_json()
    
    # Generate demo data if not provided
    if 'X' not in data or 'y' not in data:
        from sklearn.datasets import make_classification
        X, y = make_classification(n_samples=100, n_features=10, random_state=42)
        X = X.tolist()
        y = y.tolist()
    else:
        X = data['X']
        y = data['y']
    
    try:
        # Train a model
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.model_selection import train_test_split
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        global ml_model
        ml_model = RandomForestClassifier(n_estimators=50, random_state=42)
        ml_model.fit(X_train, y_train)
        
        # Calculate accuracy
        accuracy = ml_model.score(X_test, y_test)
        
        # Save model
        joblib.dump(ml_model, 'ml_model.pkl')
        
        return jsonify({
            'success': True,
            'message': 'Model trained successfully',
            'accuracy': float(accuracy),
            'samples_trained': len(X_train),
            'model_type': str(type(ml_model).__name__)
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/models', methods=['GET'])
def list_models():
    """List available sentence transformer models"""
    models = [
        'all-MiniLM-L6-v2',
        'paraphrase-MiniLM-L3-v2',
        'all-mpnet-base-v2',
        'multi-qa-mpnet-base-dot-v1',
        'all-distilroberta-v1'
    ]
    
    return jsonify({
        'sentence_transformers': models,
        'current_model': 'all-MiniLM-L6-v2',
        'embedding_dimensions': {
            'all-MiniLM-L6-v2': 384,
            'paraphrase-MiniLM-L3-v2': 384,
            'all-mpnet-base-v2': 768,
            'multi-qa-mpnet-base-dot-v1': 768,
            'all-distilroberta-v1': 768
        }
    })

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    print(f"\n=== ML Flask Application ===")
    print(f"Running on http://localhost:{port}")
    print("Available endpoints:")
    print("  /               - API documentation")
    print("  /health         - Health check")
    print("  /api/embed      - Get text embeddings")
    print("  /api/similarity - Calculate text similarity")
    print("  /api/search     - Semantic search")
    print("  /api/predict    - ML predictions")
    print("  /api/train      - Train ML model")
    print("  /api/models     - List available models")
    print("\nPress Ctrl+C to stop")
    app.run(host='0.0.0.0', port=port, debug=True)
