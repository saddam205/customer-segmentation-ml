#!/usr/bin/env python3
import sys

print("=== Testing All Dependencies ===\n")

# Test basic imports
try:
    import flask
    print(f"✓ Flask {flask.__version__}")
except ImportError as e:
    print(f"✗ Flask: {e}")

try:
    import pandas as pd
    print(f"✓ pandas {pd.__version__}")
except ImportError as e:
    print(f"✗ pandas: {e}")

try:
    import numpy as np
    print(f"✓ numpy {np.__version__}")
except ImportError as e:
    print(f"✗ numpy: {e}")

try:
    import sklearn
    print(f"✓ scikit-learn {sklearn.__version__}")
except ImportError as e:
    print(f"✗ scikit-learn: {e}")

# Test sentence-transformers
print("\n=== Testing Sentence Transformers ===")
try:
    from sentence_transformers import SentenceTransformer
    print("✓ sentence-transformers imported")
    
    # Quick test with a small model
    print("Testing model loading...")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    print(f"✓ Model loaded: {model.get_sentence_embedding_dimension()} dimensions")
    
    # Test encoding
    test_text = "This is a test sentence."
    embedding = model.encode(test_text)
    print(f"✓ Embedding created: shape {embedding.shape}")
    
except Exception as e:
    print(f"✗ sentence-transformers test failed: {e}")
    import traceback
    traceback.print_exc()

# Test ML libraries
print("\n=== Testing ML Libraries ===")
try:
    import xgboost as xgb
    print(f"✓ xgboost {xgb.__version__}")
except ImportError as e:
    print(f"✗ xgboost: {e}")

try:
    import lightgbm as lgb
    print(f"✓ lightgbm {lgb.__version__}")
except ImportError as e:
    print(f"✗ lightgbm: {e}")

try:
    import catboost
    print(f"✓ catboost {catboost.__version__}")
except ImportError as e:
    print(f"✗ catboost: {e}")

print("\n=== All Tests Complete ===")
