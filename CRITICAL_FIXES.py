"""
CRITICAL FIXES - Apply these changes immediately
"""

# ============================================================================
# FIX 1: Remove Hardcoded API Keys (Lines 69-81)
# ============================================================================

# REPLACE THIS SECTION:
"""
OPENAI_API_KEY = os.environ.get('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', '')
OPENAI_EMBEDDING_MODEL = os.environ.get('OPENAI_EMBEDDING_MODEL', 'text-embedding-ada-002')
OPENAI_CHAT_MODEL = os.environ.get('OPENAI_CHAT_MODEL', 'gpt-3.5-turbo')
REDIS_HOST = os.environ.get('REDIS_HOST', 'localhost')
REDIS_PORT = int(os.environ.get('REDIS_PORT', 6379))
REDIS_INDEX = os.environ.get('REDIS_INDEX', 'docs_index')

if openai and OPENAI_API_KEY:
    openai.api_key = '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'
"""

# WITH THIS:
from dotenv import load_dotenv
load_dotenv()  # Load environment variables from .env file

OPENAI_API_KEY = os.environ.get('OPENAI_API_KEY', '')
OPENAI_EMBEDDING_MODEL = os.environ.get('OPENAI_EMBEDDING_MODEL', 'text-embedding-ada-002')
OPENAI_CHAT_MODEL = os.environ.get('OPENAI_CHAT_MODEL', 'gpt-3.5-turbo')
REDIS_HOST = os.environ.get('REDIS_HOST', 'localhost')
REDIS_PORT = int(os.environ.get('REDIS_PORT', 6379))
REDIS_INDEX = os.environ.get('REDIS_INDEX', 'docs_index')

if openai and OPENAI_API_KEY:
    openai.api_key = OPENAI_API_KEY
else:
    print("⚠️ WARNING: OPENAI_API_KEY not set. AI features will be disabled.")

# ============================================================================
# FIX 2: Remove Stray Character (Line 1059)
# ============================================================================

# FIND THIS:
"""
def admin_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if not current_user.is_authenticated:
            return redirect(url_for('admin_login'))
        
        # Check if user is admin in database
        try:
            with get_db_connection() as conn:
                c = conn.cursor()
                c.execute('SELECT is_admin FROM users WHERE id = ?', (current_user.id,))
                user_data = c.fetchone()
                
                if not user_data or not user_data['is_admin']:
                    flash("Admin access required", "error")
                    return redirect(url_for('admin_login'))
        except Exception as e:
            print(f"Error checking admin status: {e}")
            flash("Error verifying admin access", "error")
            return redirect(url_for('admin_login'))
            
        return f(*args, **kwargs)
    return decorated_function
i  # <-- REMOVE THIS LINE
"""

# REPLACE WITH:
def admin_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if not current_user.is_authenticated:
            return redirect(url_for('admin_login'))
        
        # Check if user is admin in database
        try:
            with get_db_connection() as conn:
                c = conn.cursor()
                c.execute('SELECT is_admin FROM users WHERE id = ?', (current_user.id,))
                user_data = c.fetchone()
                
                if not user_data or not user_data['is_admin']:
                    flash("Admin access required", "error")
                    return redirect(url_for('admin_login'))
        except Exception as e:
            print(f"Error checking admin status: {e}")
            flash("Error verifying admin access", "error")
            return redirect(url_for('admin_login'))
            
        return f(*args, **kwargs)
    return decorated_function

# ============================================================================
# FIX 3: Update OpenAI API Usage (Modern Client Pattern)
# ============================================================================

# REPLACE create_embedding function (around line 117):
def create_embedding(text: str) -> list:
    """Create text embedding using OpenAI API"""
    if not text:
        return []
    
    if openai and OPENAI_API_KEY:
        try:
            # Use modern OpenAI client
            client = OpenAI(api_key=OPENAI_API_KEY)
            response = client.embeddings.create(
                model=OPENAI_EMBEDDING_MODEL,
                input=text
            )
            return response.data[0].embedding
        except Exception as e:
            print(f"Embedding error: {e}")
            # Fall through to fallback
    
    # Fallback: deterministic random embedding
    seed = hash(text)
    rng = random.Random(seed)
    return [rng.random() for _ in range(1536)]

# REPLACE generate_chat_response function (around line 159):
def generate_chat_response(prompt: str) -> str:
    """Generate chat response using OpenAI API"""
    if openai and OPENAI_API_KEY:
        try:
            # Use modern OpenAI client
            client = OpenAI(api_key=OPENAI_API_KEY)
            result = client.chat.completions.create(
                model=OPENAI_CHAT_MODEL,
                messages=[
                    {"role": "system", "content": "You are an expert in customer segmentation and RFM analysis."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.55,
                max_tokens=400
            )
            return result.choices[0].message.content.strip()
        except Exception as exc:
            print(f"Chat completion failed: {exc}")
            # Fall through to fallback
    
    # Fallback response
    return ("I'm currently running in offline mode, so here's a high-level response: "
            "Focus on segment-level insights from the RFM dataset and verify with your analytics pipeline.")

# ============================================================================
# FIX 4: Fix user_api endpoint exception handling (Line 1737)
# ============================================================================

# REPLACE:
@app.route("/api/user/<int:user_id>", methods=["GET", "PUT", "DELETE"])
def user_api(user_id: int):
    """API endpoint for user operations"""
    try:
        if request.method == 'GET':
            # Get user details
            return jsonify({"user_id": user_id})
            
        elif request.method == 'PUT':
            # Update user data
            _ = request.json
            return jsonify({'message': 'User updated successfully'})
            
        elif request.method == 'DELETE':
            # Delete user
            return jsonify({'message': 'User deleted successfully'})
    except Exception as e:
        return jsonify({'error': 'Method not allowed'}), 405  # Wrong exception!
    except Exception as e:
        return jsonify({'error': str(e)}), 400

# WITH THIS (Fixed):
@app.route("/api/user/<int:user_id>", methods=["GET", "PUT", "DELETE"])
def user_api(user_id: int):
    """API endpoint for user operations"""
    try:
        if request.method == 'GET':
            # Get user details
            return jsonify({"user_id": user_id})
            
        elif request.method == 'PUT':
            # Update user data
            data = request.json
            return jsonify({'message': 'User updated successfully'})
            
        elif request.method == 'DELETE':
            # Delete user
            return jsonify({'message': 'User deleted successfully'})
        else:
            return jsonify({'error': 'Method not allowed'}), 405
            
    except Exception as e:
        return jsonify({'error': str(e)}), 400

# ============================================================================
# ADDITIONAL REQUIREMENTS
# ============================================================================

# 1. Install python-dotenv:
#    pip install python-dotenv

# 2. Create .env file in project root:
"""
# .env
OPENAI_API_KEY=your_actual_api_key_here
OPENAI_EMBEDDING_MODEL=text-embedding-ada-002
OPENAI_CHAT_MODEL=gpt-3.5-turbo
REDIS_HOST=localhost
REDIS_PORT=6379
REDIS_INDEX=docs_index
SECRET_KEY=your_very_secure_secret_key_here
FLASK_ENV=development
"""

# 3. Update .gitignore:
"""
# Add these lines to .gitignore
.env
*.env
.env.local
.env.*.local
"""

# 4. IMMEDIATELY revoke the exposed API keys:
#    - Go to https://platform.openai.com/api-keys
#    - Delete/revoke both exposed keys
#    - Generate new keys and add to .env file

print("✅ All critical fixes documented")
print("⚠️  REMEMBER TO:")
print("   1. Remove hardcoded API keys")
print("   2. Revoke exposed keys immediately")
print("   3. Create .env file")
print("   4. Remove the stray 'i' character")
print("   5. Update OpenAI API calls")
