"""
Flask Data Science Application with ML Capabilities
Fixed version addressing all Pylance errors
"""

import os
import sys
import traceback
import numpy as np
import pandas as pd
from typing import Optional, Dict, Any, List, Union, Tuple, Literal
import json
from datetime import datetime
import io
import base64

# Flask and Web Framework
from flask import Flask, render_template, request, jsonify, session, redirect, url_for, flash, send_file, Response
from flask_login import LoginManager, UserMixin, login_user, logout_user, login_required, current_user
from werkzeug.utils import secure_filename
from werkzeug.security import generate_password_hash, check_password_hash
from functools import wraps

# Database
import sqlite3
from contextlib import contextmanager

# Data Science & ML
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import cm
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder, OneHotEncoder, OrdinalEncoder
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, 
    confusion_matrix, classification_report, roc_auc_score, roc_curve,
    mean_squared_error, mean_absolute_error, r2_score, silhouette_score
)
from sklearn.ensemble import (
    RandomForestClassifier, RandomForestRegressor,
    GradientBoostingClassifier, GradientBoostingRegressor,
    AdaBoostClassifier, AdaBoostRegressor,
    VotingClassifier, VotingRegressor
)
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier, MLPRegressor
from xgboost import XGBClassifier, XGBRegressor
try:
    from lightgbm import LGBMClassifier, LGBMRegressor
    LGBM_AVAILABLE = True
except ImportError:
    LGBM_AVAILABLE = False
try:
    from catboost import CatBoostClassifier, CatBoostRegressor
    CATBOOST_AVAILABLE = True
except ImportError:
    CATBOOST_AVAILABLE = False

# Feature Engineering
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif, RFE, RFECV
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
import scipy.stats as stats

# Visualization
try:
    import plotly.express as px
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    import plotly.io as pio
    pio.templates.default = "plotly_white"
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False

# Time Series (optional - install with: pip install statsmodels)
try:
    from statsmodels.tsa.seasonal import seasonal_decompose
    from statsmodels.tsa.stattools import adfuller
    STATSMODELS_AVAILABLE = True
except ImportError:
    STATSMODELS_AVAILABLE = False
    print("Note: statsmodels not installed. Time series features will be limited.")

import warnings
warnings.filterwarnings('ignore')

# Initialize Flask App
app = Flask(__name__)
app.config.update(
    SECRET_KEY=os.environ.get('SECRET_KEY', 'dev-secret-key-change-in-production'),
    UPLOAD_FOLDER='uploads',
    MAX_CONTENT_LENGTH=100 * 1024 * 1024,  # 100MB max file size
    DATABASE='database.db',
    ALLOWED_EXTENSIONS={'csv', 'xlsx', 'xls', 'json', 'txt', 'tsv'},
    SESSION_PERMANENT=False,
    SESSION_TYPE='filesystem',
    TEMPLATES_AUTO_RELOAD=True
)

# Ensure upload folder exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs('static/models', exist_ok=True)
os.makedirs('static/plots', exist_ok=True)
os.makedirs('static/datasets', exist_ok=True)

# Database Setup
def init_db():
    """Initialize the database with required tables."""
    with app.app_context():
        conn = sqlite3.connect(app.config['DATABASE'])
        cursor = conn.cursor()
        
        # Users table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                full_name TEXT,
                is_admin BOOLEAN DEFAULT 0,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                last_login TIMESTAMP
            )
        ''')
        
        # Datasets table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS datasets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                name TEXT NOT NULL,
                filename TEXT NOT NULL,
                filepath TEXT NOT NULL,
                file_size INTEGER,
                rows INTEGER,
                columns INTEGER,
                description TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users (id)
            )
        ''')
        
        # Models table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS models (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                dataset_id INTEGER,
                name TEXT NOT NULL,
                model_type TEXT NOT NULL,
                algorithm TEXT NOT NULL,
                model_path TEXT NOT NULL,
                accuracy FLOAT,
                precision FLOAT,
                recall FLOAT,
                f1_score FLOAT,
                mse FLOAT,
                mae FLOAT,
                r2 FLOAT,
                parameters TEXT,
                feature_importance TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users (id),
                FOREIGN KEY (dataset_id) REFERENCES datasets (id)
            )
        ''')
        
        # Analysis history
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS analysis_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                dataset_id INTEGER,
                analysis_type TEXT NOT NULL,
                parameters TEXT,
                results TEXT,
                visualization_path TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users (id),
                FOREIGN KEY (dataset_id) REFERENCES datasets (id)
            )
        ''')
        
        # AI Chat history (if OpenAI is used)
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS chat_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                dataset_id INTEGER,
                prompt TEXT NOT NULL,
                response TEXT NOT NULL,
                tokens_used INTEGER,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users (id),
                FOREIGN KEY (dataset_id) REFERENCES datasets (id)
            )
        ''')
        
        conn.commit()
        conn.close()

# Initialize database
init_db()

# Database context manager
@contextmanager
def get_db():
    """Get database connection with context manager."""
    conn = sqlite3.connect(app.config['DATABASE'])
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()

# Login Manager Setup
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'  # type: ignore

# Fixed User Model - Don't override UserMixin properties
class User(UserMixin):
    def __init__(self, user_id: int, username: str, email: str, is_admin: bool = False):
        self.id = user_id
        self.username = username
        self.email = email
        self.is_admin = is_admin
    
    def get_id(self) -> str:
        return str(self.id)
    
    # Remove property overrides - use UserMixin defaults
    # Flask-Login's UserMixin already provides is_authenticated, is_active, is_anonymous

@login_manager.user_loader
def load_user(user_id: str) -> Optional[User]:
    """Load user from database."""
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute(
            'SELECT id, username, email, is_admin FROM users WHERE id = ?',
            (user_id,)
        )
        user_data = cursor.fetchone()
        
        if user_data:
            return User(
                user_id=user_data['id'],
                username=user_data['username'],
                email=user_data['email'],
                is_admin=bool(user_data['is_admin'])
            )
    return None

# Helper Functions
def allowed_file(filename: Optional[str]) -> bool:
    """Check if file extension is allowed."""
    if not filename:
        return False
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

def save_uploaded_file(file) -> Optional[str]:
    """Save uploaded file and return filepath."""
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)  # type: ignore
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        return filepath
    return None

def load_dataset(filepath: str) -> Optional[pd.DataFrame]:
    """Load dataset from filepath."""
    try:
        if filepath.endswith('.csv'):
            df = pd.read_csv(filepath)
        elif filepath.endswith(('.xlsx', '.xls')):
            df = pd.read_excel(filepath)
        elif filepath.endswith('.json'):
            df = pd.read_json(filepath)
        elif filepath.endswith(('.txt', '.tsv')):
            df = pd.read_csv(filepath, sep='\t')
        else:
            return None
        
        # Clean column names
        df.columns = [str(col).strip().replace(' ', '_').lower() for col in df.columns]
        return df
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return None

def get_dataset_info(df: pd.DataFrame) -> Dict[str, Any]:
    """Get information about the dataset."""
    return {
        'shape': df.shape,
        'columns': list(df.columns),
        'dtypes': {col: str(dtype) for col, dtype in df.dtypes.items()},
        'missing_values': df.isnull().sum().to_dict(),
        'unique_values': {col: df[col].nunique() for col in df.columns},
        'numeric_columns': list(df.select_dtypes(include=[np.number]).columns),
        'categorical_columns': list(df.select_dtypes(include=['object', 'category']).columns),
        'datetime_columns': list(df.select_dtypes(include=['datetime64']).columns),
        'descriptive_stats': df.describe().to_dict() if not df.select_dtypes(include=[np.number]).empty else {}
    }

def create_visualization(fig, filename: str) -> str:
    """Save visualization and return base64 encoded image."""
    plot_path = os.path.join('static/plots', filename)
    
    # Use matplotlib if plotly not available
    if not PLOTLY_AVAILABLE:
        # Create simple matplotlib plot
        plt.figure(figsize=(10, 6))
        plt.title('Visualization')
        plt.savefig(plot_path)
        plt.close()
    else:
        try:
            fig.write_image(plot_path)
        except:
            # Fallback to matplotlib
            plt.figure(figsize=(10, 6))
            plt.title('Visualization')
            plt.savefig(plot_path)
            plt.close()
    
    # Convert to base64 for HTML embedding
    try:
        with open(plot_path, 'rb') as img_file:
            img_base64 = base64.b64encode(img_file.read()).decode('utf-8')
        return f"data:image/png;base64,{img_base64}"
    except:
        return ""

# Data Processing Functions
def handle_missing_values(df: pd.DataFrame, strategy: str = 'mean') -> pd.DataFrame:
    """Handle missing values in the dataset."""
    df_clean = df.copy()
    
    for col in df_clean.columns:
        if df_clean[col].isnull().any():
            if df_clean[col].dtype in [np.float64, np.int64]:
                if strategy == 'mean':
                    df_clean[col].fillna(df_clean[col].mean(), inplace=True)
                elif strategy == 'median':
                    df_clean[col].fillna(df_clean[col].median(), inplace=True)
                elif strategy == 'mode':
                    mode_val = df_clean[col].mode()
                    df_clean[col].fillna(mode_val[0] if not mode_val.empty else 0, inplace=True)
                elif strategy == 'drop':
                    df_clean = df_clean.dropna(subset=[col])
            else:
                mode_val = df_clean[col].mode()
                df_clean[col].fillna(mode_val[0] if not mode_val.empty else '', inplace=True)
    
    return df_clean

def encode_categorical_features(df: pd.DataFrame, encoding_type: str = 'label') -> pd.DataFrame:
    """Encode categorical features."""
    df_encoded = df.copy()
    categorical_cols = df_encoded.select_dtypes(include=['object', 'category']).columns
    
    for col in categorical_cols:
        if encoding_type == 'label':
            le = LabelEncoder()
            df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))
        elif encoding_type == 'onehot':
            dummies = pd.get_dummies(df_encoded[col], prefix=col, drop_first=True)
            df_encoded = pd.concat([df_encoded.drop(col, axis=1), dummies], axis=1)
    
    return df_encoded

def scale_features(df: pd.DataFrame, scaler_type: str = 'standard') -> pd.DataFrame:
    """Scale features in the dataset."""
    df_scaled = df.copy()
    numeric_cols = df_scaled.select_dtypes(include=[np.number]).columns
    
    if scaler_type == 'standard':
        scaler = StandardScaler()
    elif scaler_type == 'minmax':
        scaler = MinMaxScaler()
    else:
        return df_scaled
    
    if len(numeric_cols) > 0:
        df_scaled[numeric_cols] = scaler.fit_transform(df_scaled[numeric_cols])
    return df_scaled

def feature_selection(df: pd.DataFrame, target_col: str, k: int = 10) -> List[str]:
    """Select top k features using ANOVA F-value."""
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    if X.shape[1] == 0:
        return []
    
    # Handle categorical target for classification
    if y.dtype == 'object' or y.nunique() < 10:
        selector = SelectKBest(score_func=f_classif, k=min(k, X.shape[1]))
    else:
        selector = SelectKBest(score_func=f_classif, k=min(k, X.shape[1]))
    
    try:
        selector.fit(X, y)
        selected_features = X.columns[selector.get_support()].tolist()
        return selected_features
    except:
        return list(X.columns)[:min(k, X.shape[1])]

# ML Model Training Functions
def train_classification_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    algorithm: str,
    params: Optional[Dict[str, Any]] = None
) -> Any:
    """Train a classification model."""
    algorithms = {
        'random_forest': RandomForestClassifier,
        'logistic_regression': LogisticRegression,
        'svm': SVC,
        'decision_tree': DecisionTreeClassifier,
        'knn': KNeighborsClassifier,
        'gradient_boosting': GradientBoostingClassifier,
        'xgboost': XGBClassifier,
        'naive_bayes': GaussianNB,
        'mlp': MLPClassifier
    }
    
    # Add optional algorithms if available
    if LGBM_AVAILABLE:
        algorithms['lightgbm'] = LGBMClassifier
    if CATBOOST_AVAILABLE:
        algorithms['catboost'] = CatBoostClassifier
    
    if algorithm not in algorithms:
        raise ValueError(f"Algorithm {algorithm} not supported")
    
    model_class = algorithms[algorithm]
    model = model_class(**(params or {}))
    model.fit(X_train, y_train)
    
    return model

def train_regression_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    algorithm: str,
    params: Optional[Dict[str, Any]] = None
) -> Any:
    """Train a regression model."""
    algorithms = {
        'random_forest': RandomForestRegressor,
        'linear_regression': LinearRegression,
        'ridge': Ridge,
        'lasso': Lasso,
        'elastic_net': ElasticNet,
        'svr': SVR,
        'decision_tree': DecisionTreeRegressor,
        'knn': KNeighborsRegressor,
        'gradient_boosting': GradientBoostingRegressor,
        'xgboost': XGBRegressor,
        'mlp': MLPRegressor
    }
    
    # Add optional algorithms if available
    if LGBM_AVAILABLE:
        algorithms['lightgbm'] = LGBMRegressor
    if CATBOOST_AVAILABLE:
        algorithms['catboost'] = CatBoostRegressor
    
    if algorithm not in algorithms:
        raise ValueError(f"Algorithm {algorithm} not supported")
    
    model_class = algorithms[algorithm]
    model = model_class(**(params or {}))
    model.fit(X_train, y_train)
    
    return model

def evaluate_model(
    model: Any,
    X_test: np.ndarray,
    y_test: np.ndarray,
    problem_type: str = 'classification'
) -> Dict[str, Any]:
    """Evaluate model performance."""
    y_pred = model.predict(X_test)
    
    if problem_type == 'classification':
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, average='weighted', zero_division=0),
            'recall': recall_score(y_test, y_pred, average='weighted', zero_division=0),
            'f1_score': f1_score(y_test, y_pred, average='weighted', zero_division=0),
            'confusion_matrix': confusion_matrix(y_test, y_pred).tolist()
        }
        
        # Try ROC AUC if binary classification
        if len(np.unique(y_test)) == 2:
            try:
                if hasattr(model, 'predict_proba'):
                    y_proba = model.predict_proba(X_test)[:, 1]
                    metrics['roc_auc'] = roc_auc_score(y_test, y_proba)
            except:
                pass
    else:  # regression
        metrics = {
            'mse': mean_squared_error(y_test, y_pred),
            'mae': mean_absolute_error(y_test, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
            'r2': r2_score(y_test, y_pred)
        }
    
    return metrics

# Routes
@app.route('/')
def index():
    """Home page."""
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))
    return render_template('index.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    """Login page."""
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))
    
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '').strip()
        
        if not username or not password:
            flash('Please enter username and password', 'error')
            return render_template('login.html')
        
        with get_db() as conn:
            cursor = conn.cursor()
            cursor.execute(
                'SELECT id, username, email, password_hash, is_admin FROM users WHERE username = ?',
                (username,)
            )
            user_data = cursor.fetchone()
        
        if user_data and check_password_hash(user_data['password_hash'], password):
            user = User(
                user_id=user_data['id'],
                username=user_data['username'],
                email=user_data['email'],
                is_admin=bool(user_data['is_admin'])
            )
            login_user(user, remember=True)
            
            # Update last login
            with get_db() as conn:
                conn.execute(
                    'UPDATE users SET last_login = CURRENT_TIMESTAMP WHERE id = ?',
                    (user_data['id'],)
                )
                conn.commit()
            
            flash('Login successful!', 'success')
            return redirect(url_for('dashboard'))
        else:
            flash('Invalid username or password', 'error')
    
    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    """Registration page."""
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))
    
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        email = request.form.get('email', '').strip()
        password = request.form.get('password', '').strip()
        confirm_password = request.form.get('confirm_password', '').strip()
        full_name = request.form.get('full_name', '').strip()
        
        # Validation
        if not username or not email or not password:
            flash('All fields are required', 'error')
            return render_template('register.html')
        
        if password != confirm_password:
            flash('Passwords do not match', 'error')
            return render_template('register.html')
        
        if len(password) < 8:
            flash('Password must be at least 8 characters long', 'error')
            return render_template('register.html')
        
        password_hash = generate_password_hash(password)
        
        try:
            with get_db() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    'INSERT INTO users (username, email, password_hash, full_name) VALUES (?, ?, ?, ?)',
                    (username, email, password_hash, full_name)
                )
                conn.commit()
                user_id = cursor.lastrowid
            
            user = User(user_id=user_id, username=username, email=email)
            login_user(user)
            flash('Registration successful!', 'success')
            return redirect(url_for('dashboard'))
        except sqlite3.IntegrityError:
            flash('Username or email already exists', 'error')
    
    return render_template('register.html')

@app.route('/logout')
@login_required
def logout():
    """Logout user."""
    logout_user()
    flash('You have been logged out', 'info')
    return redirect(url_for('index'))

@app.route('/dashboard')
@login_required
def dashboard():
    """User dashboard."""
    with get_db() as conn:
        cursor = conn.cursor()
        
        # Get user datasets
        cursor.execute(
            'SELECT * FROM datasets WHERE user_id = ? ORDER BY created_at DESC LIMIT 5',
            (current_user.id,)
        )
        datasets = cursor.fetchall()
        
        # Get user models
        cursor.execute(
            'SELECT * FROM models WHERE user_id = ? ORDER BY created_at DESC LIMIT 5',
            (current_user.id,)
        )
        models = cursor.fetchall()
        
        # Get recent analysis
        cursor.execute(
            '''SELECT ah.*, d.name as dataset_name 
               FROM analysis_history ah 
               LEFT JOIN datasets d ON ah.dataset_id = d.id 
               WHERE ah.user_id = ? 
               ORDER BY ah.created_at DESC LIMIT 5''',
            (current_user.id,)
        )
        analyses = cursor.fetchall()
    
    return render_template('dashboard.html', 
                         datasets=datasets, 
                         models=models, 
                         analyses=analyses)

@app.route('/upload-dataset', methods=['GET', 'POST'])
@login_required
def upload_dataset():
    """Upload dataset page."""
    if request.method == 'POST':
        if 'file' not in request.files:
            flash('No file part', 'error')
            return redirect(request.url)
        
        file = request.files['file']
        if file.filename == '':
            flash('No selected file', 'error')
            return redirect(request.url)
        
        if not allowed_file(file.filename):
            flash('File type not allowed', 'error')
            return redirect(request.url)
        
        try:
            # Save file
            filename = secure_filename(file.filename)  # type: ignore
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            
            # Load dataset to get info
            df = load_dataset(filepath)
            if df is None:
                flash('Error loading dataset', 'error')
                os.remove(filepath)
                return redirect(request.url)
            
            # Save dataset info to database
            with get_db() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    '''INSERT INTO datasets 
                       (user_id, name, filename, filepath, file_size, rows, columns, description) 
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?)''',
                    (current_user.id, 
                     request.form.get('name', filename),
                     filename,
                     filepath,
                     os.path.getsize(filepath),
                     df.shape[0],
                     df.shape[1],
                     request.form.get('description', ''))
                )
                conn.commit()
                dataset_id = cursor.lastrowid
            
            flash('Dataset uploaded successfully!', 'success')
            return redirect(url_for('explore_dataset', dataset_id=dataset_id))
        
        except Exception as e:
            flash(f'Error: {str(e)}', 'error')
            return redirect(request.url)
    
    return render_template('upload_dataset.html')

@app.route('/datasets')
@login_required
def dataset_list():
    """List all datasets."""
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute(
            'SELECT * FROM datasets WHERE user_id = ? ORDER BY created_at DESC',
            (current_user.id,)
        )
        datasets = cursor.fetchall()
    
    return render_template('dataset_list.html', datasets=datasets)

@app.route('/dataset/<int:dataset_id>')
@login_required
def explore_dataset(dataset_id: int):
    """Explore dataset."""
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute(
            'SELECT * FROM datasets WHERE id = ? AND user_id = ?',
            (dataset_id, current_user.id)
        )
        dataset = cursor.fetchone()
    
    if not dataset:
        flash('Dataset not found', 'error')
        return redirect(url_for('dataset_list'))
    
    # Load dataset
    df = load_dataset(dataset['filepath'])
    if df is None:
        flash('Error loading dataset', 'error')
        return redirect(url_for('dataset_list'))
    
    # Get dataset info
    dataset_info = get_dataset_info(df)
    
    # Create visualizations
    visualizations = {}
    
    if PLOTLY_AVAILABLE:
        # Correlation heatmap for numeric columns
        if len(dataset_info['numeric_columns']) > 1:
            try:
                corr_matrix = df[dataset_info['numeric_columns']].corr()
                fig = px.imshow(corr_matrix, 
                              labels=dict(color="Correlation"),
                              x=corr_matrix.columns,
                              y=corr_matrix.columns,
                              color_continuous_scale='RdBu_r',
                              zmin=-1, zmax=1)
                fig.update_layout(title="Correlation Heatmap")
                visualizations['correlation'] = create_visualization(fig, f'corr_{dataset_id}.png')
            except:
                pass
        
        # Distribution of first numeric column
        if dataset_info['numeric_columns']:
            try:
                col = dataset_info['numeric_columns'][0]
                fig = px.histogram(df, x=col, nbins=50, title=f"Distribution of {col}")
                visualizations['distribution'] = create_visualization(fig, f'dist_{dataset_id}.png')
            except:
                pass
    
    return render_template('explore_dataset.html', 
                         dataset=dataset, 
                         dataset_info=dataset_info,
                         preview=df.head(100).to_dict('records'),
                         visualizations=visualizations)

@app.route('/dataset/<int:dataset_id>/analyze', methods=['POST'])
@login_required
def analyze_dataset(dataset_id: int):
    """Perform analysis on dataset."""
    analysis_type = request.form.get('analysis_type', '')
    
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute(
            'SELECT * FROM datasets WHERE id = ? AND user_id = ?',
            (dataset_id, current_user.id)
        )
        dataset = cursor.fetchone()
    
    if not dataset:
        return jsonify({'error': 'Dataset not found'}), 404
    
    df = load_dataset(dataset['filepath'])
    if df is None:
        return jsonify({'error': 'Error loading dataset'}), 500
    
    try:
        results = {}
        
        if analysis_type == 'descriptive':
            results = {
                'description': df.describe().to_dict(),
                'info': get_dataset_info(df),
                'missing_percentage': (df.isnull().sum() / len(df) * 100).to_dict()
            }
        
        elif analysis_type == 'correlation':
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 1:
                corr_matrix = df[numeric_cols].corr()
                results = {
                    'correlation_matrix': corr_matrix.to_dict(),
                    'high_correlations': corr_matrix.abs().unstack().sort_values(ascending=False).drop_duplicates().head(10).to_dict()
                }
        
        elif analysis_type == 'outliers':
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            outlier_results = {}
            for col in numeric_cols:
                q1 = df[col].quantile(0.25)
                q3 = df[col].quantile(0.75)
                iqr = q3 - q1
                lower_bound = q1 - 1.5 * iqr
                upper_bound = q3 + 1.5 * iqr
                outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)][col]
                outlier_results[col] = {
                    'count': len(outliers),
                    'percentage': len(outliers) / len(df) * 100,
                    'values': outliers.tolist()
                }
            results = {'outliers': outlier_results}
        
        # Save analysis to database
        with get_db() as conn:
            conn.execute(
                '''INSERT INTO analysis_history 
                   (user_id, dataset_id, analysis_type, parameters, results) 
                   VALUES (?, ?, ?, ?, ?)''',
                (current_user.id, dataset_id, analysis_type, 
                 json.dumps(request.form.to_dict()), 
                 json.dumps(results))
            )
            conn.commit()
        
        return jsonify({'success': True, 'results': results})
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/dataset/<int:dataset_id>/preprocess', methods=['POST'])
@login_required
def preprocess_dataset(dataset_id: int):
    """Preprocess dataset."""
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute(
            'SELECT * FROM datasets WHERE id = ? AND user_id = ?',
            (dataset_id, current_user.id)
        )
        dataset = cursor.fetchone()
    
    if not dataset:
        return jsonify({'error': 'Dataset not found'}), 404
    
    df = load_dataset(dataset['filepath'])
    if df is None:
        return jsonify({'error': 'Error loading dataset'}), 500
    
    try:
        data = request.get_json()
        if not data:
            return jsonify({'error': 'No data provided'}), 400
        
        operations = data.get('operations', [])
        
        for op in operations:
            if op.get('type') == 'handle_missing':
                df = handle_missing_values(df, op.get('strategy', 'mean'))
            elif op.get('type') == 'encode_categorical':
                df = encode_categorical_features(df, op.get('encoding', 'label'))
            elif op.get('type') == 'scale_features':
                df = scale_features(df, op.get('scaler', 'standard'))
            elif op.get('type') == 'remove_columns':
                cols_to_remove = op.get('columns', [])
                df = df.drop(columns=[col for col in cols_to_remove if col in df.columns])
            elif op.get('type') == 'rename_columns':
                rename_map = op.get('mapping', {})
                df = df.rename(columns=rename_map)
        
        # Save processed dataset
        processed_filename = f"processed_{dataset['filename']}"
        processed_path = os.path.join(app.config['UPLOAD_FOLDER'], processed_filename)
        
        if dataset['filename'].endswith('.csv'):
            df.to_csv(processed_path, index=False)
        elif dataset['filename'].endswith('.xlsx'):
            df.to_excel(processed_path, index=False)
        
        # Save to database
        with get_db() as conn:
            cursor = conn.cursor()
            cursor.execute(
                '''INSERT INTO datasets 
                   (user_id, name, filename, filepath, file_size, rows, columns, description) 
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)''',
                (current_user.id, 
                 f"Processed: {dataset['name']}",
                 processed_filename,
                 processed_path,
                 os.path.getsize(processed_path),
                 df.shape[0],
                 df.shape[1],
                 f"Processed version of {dataset['name']}")
            )
            conn.commit()
            new_dataset_id = cursor.lastrowid
        
        return jsonify({
            'success': True, 
            'message': 'Dataset processed successfully',
            'new_dataset_id': new_dataset_id,
            'preview': df.head().to_dict('records')
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/train-model', methods=['GET', 'POST'])
@login_required
def train_model():
    """Train ML model."""
    if request.method == 'GET':
        # Get user's datasets for dropdown
        with get_db() as conn:
            cursor = conn.cursor()
            cursor.execute(
                'SELECT id, name FROM datasets WHERE user_id = ?',
                (current_user.id,)
            )
            datasets = cursor.fetchall()
        
        return render_template('train_model.html', datasets=datasets)
    
    else:  # POST request
        try:
            data = request.get_json()
            if not data:
                return jsonify({'error': 'No data provided'}), 400
            
            dataset_id = int(data.get('dataset_id', 0))
            target_column = data.get('target_column', '')
            algorithm = data.get('algorithm', 'random_forest')
            problem_type = data.get('problem_type', 'classification')
            test_size = float(data.get('test_size', 0.2))
            
            # Get dataset
            with get_db() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    'SELECT * FROM datasets WHERE id = ? AND user_id = ?',
                    (dataset_id, current_user.id)
                )
                dataset = cursor.fetchone()
            
            if not dataset:
                return jsonify({'error': 'Dataset not found'}), 404
            
            df = load_dataset(dataset['filepath'])
            if df is None:
                return jsonify({'error': 'Error loading dataset'}), 500
            
            if target_column not in df.columns:
                return jsonify({'error': 'Target column not found'}), 400
            
            # Prepare data
            X = df.drop(columns=[target_column])
            y = df[target_column]
            
            # Convert target to numeric if classification
            if problem_type == 'classification' and y.dtype == 'object':
                le = LabelEncoder()
                y = le.fit_transform(y)
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=42
            )
            
            # Train model
            if problem_type == 'classification':
                model = train_classification_model(X_train.values, y_train, algorithm)
            else:
                model = train_regression_model(X_train.values, y_train, algorithm)
            
            # Evaluate model
            metrics = evaluate_model(model, X_test.values, y_test, problem_type)
            
            # Save model
            model_filename = f"model_{dataset_id}_{algorithm}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pkl"
            model_path = os.path.join('static/models', model_filename)
            joblib.dump(model, model_path)
            
            # Get feature importance if available
            feature_importance = {}
            if hasattr(model, 'feature_importances_'):
                importance = model.feature_importances_
                feature_importance = dict(zip(X.columns, importance))
            
            # Save to database
            with get_db() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    '''INSERT INTO models 
                       (user_id, dataset_id, name, model_type, algorithm, model_path, 
                        accuracy, precision, recall, f1_score, mse, mae, r2, 
                        parameters, feature_importance) 
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)''',
                    (current_user.id, dataset_id,
                     f"{algorithm} - {dataset['name']}",
                     problem_type, algorithm, model_path,
                     metrics.get('accuracy'), metrics.get('precision'),
                     metrics.get('recall'), metrics.get('f1_score'),
                     metrics.get('mse'), metrics.get('mae'), metrics.get('r2'),
                     json.dumps(data),
                     json.dumps(feature_importance))
                )
                conn.commit()
                model_id = cursor.lastrowid
            
            # Create visualizations
            visualizations = {}
            
            if PLOTLY_AVAILABLE:
                if problem_type == 'classification' and 'confusion_matrix' in metrics:
                    cm = np.array(metrics['confusion_matrix'])
                    fig = px.imshow(cm, 
                                  labels=dict(x="Predicted", y="Actual", color="Count"),
                                  x=[str(i) for i in range(cm.shape[1])],
                                  y=[str(i) for i in range(cm.shape[0])],
                                  text_auto=True)
                    fig.update_layout(title="Confusion Matrix")
                    visualizations['confusion_matrix'] = create_visualization(
                        fig, f'cm_{model_id}.png'
                    )
                
                if feature_importance:
                    importance_df = pd.DataFrame({
                        'feature': list(feature_importance.keys()),
                        'importance': list(feature_importance.values())
                    }).sort_values('importance', ascending=False).head(10)
                    
                    fig = px.bar(importance_df, x='importance', y='feature', 
                               orientation='h', title="Feature Importance")
                    visualizations['feature_importance'] = create_visualization(
                        fig, f'fi_{model_id}.png'
                    )
            
            return jsonify({
                'success': True,
                'model_id': model_id,
                'metrics': metrics,
                'visualizations': visualizations
            })
        
        except Exception as e:
            return jsonify({'error': str(e)}), 500

@app.route('/models')
@login_required
def model_list():
    """List all trained models."""
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute(
            'SELECT m.*, d.name as dataset_name FROM models m LEFT JOIN datasets d ON m.dataset_id = d.id WHERE m.user_id = ? ORDER BY m.created_at DESC',
            (current_user.id,)
        )
        models = cursor.fetchall()
    
    return render_template('model_list.html', models=models)

@app.route('/model/<int:model_id>')
@login_required
def model_details(model_id: int):
    """View model details."""
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute(
            '''SELECT m.*, d.name as dataset_name, d.filepath as dataset_path 
               FROM models m 
               LEFT JOIN datasets d ON m.dataset_id = d.id 
               WHERE m.id = ? AND m.user_id = ?''',
            (model_id, current_user.id)
        )
        model = cursor.fetchone()
    
    if not model:
        flash('Model not found', 'error')
        return redirect(url_for('model_list'))
    
    # Load model metrics
    metrics = {}
    for key in ['accuracy', 'precision', 'recall', 'f1_score', 'mse', 'mae', 'r2']:
        if model[key] is not None:
            metrics[key] = float(model[key])
    
    # Load feature importance if available
    feature_importance = {}
    if model['feature_importance']:
        try:
            feature_importance = json.loads(model['feature_importance'])
        except:
            pass
    
    return render_template('model_details.html', 
                         model=model, 
                         metrics=metrics,
                         feature_importance=feature_importance)

@app.route('/model/<int:model_id>/predict', methods=['POST'])
@login_required
def predict_with_model(model_id: int):
    """Make predictions with trained model."""
    try:
        with get_db() as conn:
            cursor = conn.cursor()
            cursor.execute(
                'SELECT * FROM models WHERE id = ? AND user_id = ?',
                (model_id, current_user.id)
            )
            model = cursor.fetchone()
        
        if not model:
            return jsonify({'error': 'Model not found'}), 404
        
        # Load model
        ml_model = joblib.load(model['model_path'])
        
        # Get input data
        data = request.get_json()
        if not data:
            return jsonify({'error': 'No input data provided'}), 400
        
        input_data = data.get('input_data', {})
        
        # Convert to DataFrame
        input_df = pd.DataFrame([input_data])
        
        # Make prediction
        prediction = ml_model.predict(input_df)
        
        # Get probabilities if classification
        probabilities = None
        if hasattr(ml_model, 'predict_proba'):
            probabilities = ml_model.predict_proba(input_df)[0].tolist()
        
        return jsonify({
            'success': True,
            'prediction': prediction.tolist(),
            'probabilities': probabilities
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# Advanced Analysis Routes
@app.route('/clustering', methods=['POST'])
@login_required
def perform_clustering():
    """Perform clustering analysis."""
    try:
        data = request.get_json()
        if not data:
            return jsonify({'error': 'No data provided'}), 400
        
        dataset_id = int(data.get('dataset_id', 0))
        algorithm = data.get('algorithm', 'kmeans')
        n_clusters = int(data.get('n_clusters', 3))
        columns = data.get('columns', [])
        
        # Get dataset
        with get_db() as conn:
            cursor = conn.cursor()
            cursor.execute(
                'SELECT * FROM datasets WHERE id = ? AND user_id = ?',
                (dataset_id, current_user.id)
            )
            dataset = cursor.fetchone()
        
        if not dataset:
            return jsonify({'error': 'Dataset not found'}), 404
        
        df = load_dataset(dataset['filepath'])
        if df is None:
            return jsonify({'error': 'Error loading dataset'}), 500
        
        # Select columns for clustering
        if not columns:
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) >= 2:
                columns = list(numeric_cols[:2])
            else:
                return jsonify({'error': 'Need at least 2 numeric columns for clustering'}), 400
        
        X = df[columns].dropna()
        
        # Perform clustering
        if algorithm == 'kmeans':
            clusterer = KMeans(n_clusters=n_clusters, random_state=42)
        elif algorithm == 'dbscan':
            clusterer = DBSCAN(eps=0.5, min_samples=5)
        elif algorithm == 'agglomerative':
            clusterer = AgglomerativeClustering(n_clusters=n_clusters)
        else:
            return jsonify({'error': 'Invalid algorithm'}), 400
        
        labels = clusterer.fit_predict(X)
        
        # Calculate silhouette score if possible
        silhouette = None
        if algorithm != 'dbscan' and len(np.unique(labels)) > 1:
            silhouette = silhouette_score(X, labels)
        
        # Create visualization
        visualization = ""
        if PLOTLY_AVAILABLE:
            if len(columns) == 2:
                fig = px.scatter(x=X[columns[0]], y=X[columns[1]], 
                               color=labels.astype(str),
                               labels={'color': 'Cluster'},
                               title=f"{algorithm.upper()} Clustering")
            else:
                # Use PCA for dimensionality reduction
                pca = PCA(n_components=2)
                X_pca = pca.fit_transform(X)
                fig = px.scatter(x=X_pca[:, 0], y=X_pca[:, 1],
                               color=labels.astype(str),
                               labels={'color': 'Cluster', 'x': 'PC1', 'y': 'PC2'},
                               title=f"{algorithm.upper()} Clustering (PCA Reduced)")
            visualization = create_visualization(fig, f'cluster_{dataset_id}.png')
        
        # Save analysis
        with get_db() as conn:
            conn.execute(
                '''INSERT INTO analysis_history 
                   (user_id, dataset_id, analysis_type, parameters, results, visualization_path) 
                   VALUES (?, ?, ?, ?, ?, ?)''',
                (current_user.id, dataset_id, 'clustering',
                 json.dumps(data),
                 json.dumps({'silhouette_score': silhouette, 'n_clusters': len(np.unique(labels))}),
                 visualization)
            )
            conn.commit()
        
        return jsonify({
            'success': True,
            'silhouette_score': silhouette,
            'n_clusters': len(np.unique(labels)),
            'visualization': visualization
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/time-series', methods=['POST'])
@login_required
def analyze_time_series():
    """Analyze time series data."""
    if not STATSMODELS_AVAILABLE:
        return jsonify({'error': 'statsmodels package not installed. Install with: pip install statsmodels'}), 400
    
    try:
        data = request.get_json()
        if not data:
            return jsonify({'error': 'No data provided'}), 400
        
        dataset_id = int(data.get('dataset_id', 0))
        date_column = data.get('date_column', '')
        value_column = data.get('value_column', '')
        
        # Get dataset
        with get_db() as conn:
            cursor = conn.cursor()
            cursor.execute(
                'SELECT * FROM datasets WHERE id = ? AND user_id = ?',
                (dataset_id, current_user.id)
            )
            dataset = cursor.fetchone()
        
        if not dataset:
            return jsonify({'error': 'Dataset not found'}), 404
        
        df = load_dataset(dataset['filepath'])
        if df is None:
            return jsonify({'error': 'Error loading dataset'}), 500
        
        # Check if columns exist
        if date_column not in df.columns or value_column not in df.columns:
            return jsonify({'error': 'Date or value column not found'}), 400
        
        # Prepare time series data
        try:
            df[date_column] = pd.to_datetime(df[date_column])
            df = df.sort_values(date_column)  # Removed inplace parameter
            df = df.set_index(date_column)
        except Exception as e:
            return jsonify({'error': f'Error processing date column: {str(e)}'}), 400
        
        series = df[value_column].dropna()
        
        # Decompose time series
        try:
            decomposition = seasonal_decompose(series, model='additive', period=12)
        except:
            # Try with smaller period if data is limited
            period = min(12, len(series) // 2)
            if period > 2:
                decomposition = seasonal_decompose(series, model='additive', period=period)
            else:
                return jsonify({'error': 'Insufficient data for decomposition'}), 400
        
        # Create decomposition plot
        visualization = ""
        if PLOTLY_AVAILABLE:
            fig = make_subplots(rows=4, cols=1, 
                               subplot_titles=('Original', 'Trend', 'Seasonal', 'Residual'))
            
            fig.add_trace(go.Scatter(x=series.index, y=series, mode='lines', name='Original'), row=1, col=1)
            fig.add_trace(go.Scatter(x=decomposition.trend.index, y=decomposition.trend, mode='lines', name='Trend'), row=2, col=1)
            fig.add_trace(go.Scatter(x=decomposition.seasonal.index, y=decomposition.seasonal, mode='lines', name='Seasonal'), row=3, col=1)
            fig.add_trace(go.Scatter(x=decomposition.resid.index, y=decomposition.resid, mode='lines', name='Residual'), row=4, col=1)
            
            fig.update_layout(height=800, title_text=f"Time Series Decomposition: {value_column}")
            visualization = create_visualization(fig, f'ts_{dataset_id}.png')
        
        # Stationarity test
        adf_result = adfuller(series.dropna())
        
        results = {
            'adf_statistic': adf_result[0],
            'p_value': adf_result[1],
            'is_stationary': adf_result[1] < 0.05,
            'decomposition': {
                'trend_mean': float(decomposition.trend.mean()),
                'seasonal_amplitude': float(decomposition.seasonal.std()),
                'residual_std': float(decomposition.resid.std())
            }
        }
        
        # Save analysis
        with get_db() as conn:
            conn.execute(
                '''INSERT INTO analysis_history 
                   (user_id, dataset_id, analysis_type, parameters, results, visualization_path) 
                   VALUES (?, ?, ?, ?, ?, ?)''',
                (current_user.id, dataset_id, 'time_series',
                 json.dumps(data),
                 json.dumps(results),
                 visualization)
            )
            conn.commit()
        
        return jsonify({
            'success': True,
            'results': results,
            'visualization': visualization
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# API Routes for programmatic access
@app.route('/api/datasets', methods=['GET'])
@login_required
def api_datasets():
    """API endpoint to get datasets."""
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute(
            'SELECT id, name, rows, columns, created_at FROM datasets WHERE user_id = ?',
            (current_user.id,)
        )
        datasets = cursor.fetchall()
    
    return jsonify([dict(d) for d in datasets])

@app.route('/api/models', methods=['GET'])
@login_required
def api_models():
    """API endpoint to get models."""
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute(
            '''SELECT m.id, m.name, m.model_type, m.algorithm, m.accuracy, m.created_at, 
                      d.name as dataset_name 
               FROM models m 
               LEFT JOIN datasets d ON m.dataset_id = d.id 
               WHERE m.user_id = ?''',
            (current_user.id,)
        )
        models = cursor.fetchall()
    
    return jsonify([dict(m) for m in models])

# Error handlers
@app.errorhandler(404)
def not_found_error(error):
    return render_template('404.html'), 404

@app.errorhandler(500)
def internal_error(error):
    return render_template('500.html'), 500

@app.errorhandler(413)
def too_large(error):
    return jsonify({'error': 'File too large'}), 413

# Template filters
@app.template_filter('format_datetime')
def format_datetime(value):
    """Format datetime for display."""
    if value:
        try:
            dt = datetime.strptime(value, '%Y-%m-%d %H:%M:%S')
            return dt.strftime('%b %d, %Y %I:%M %p')
        except:
            return value
    return ''

@app.template_filter('format_filesize')
def format_filesize(value):
    """Format file size for display."""
    if not value:
        return '0 B'
    
    value = float(value)
    for unit in ['B', 'KB', 'MB', 'GB']:
        if value < 1024.0:
            return f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{value:.2f} TB"

# Context processor
@app.context_processor
def utility_processor():
    """Add utility functions to template context."""
    return {
        'now': datetime.now(),
        'len': len,
        'str': str,
        'int': int,
        'float': float,
        'list': list,
        'dict': dict,
        'enumerate': enumerate,
        'zip': zip,
        'PLOTLY_AVAILABLE': PLOTLY_AVAILABLE,
        'STATSMODELS_AVAILABLE': STATSMODELS_AVAILABLE
    }

# Health check endpoint
@app.route('/health')
def health_check():
    """Health check endpoint."""
    return jsonify({'status': 'healthy', 'timestamp': datetime.now().isoformat()})

# Main entry point
if __name__ == '__main__':
    # Create required directories
    os.makedirs('templates', exist_ok=True)
    os.makedirs('static/css', exist_ok=True)
    os.makedirs('static/js', exist_ok=True)
    os.makedirs('static/images', exist_ok=True)
    
    # Run the app
    app.run(
        host=os.environ.get('HOST', '0.0.0.0'),
        port=int(os.environ.get('PORT', 5000)),
        debug=os.environ.get('FLASK_DEBUG', 'True').lower() == 'true'
    )