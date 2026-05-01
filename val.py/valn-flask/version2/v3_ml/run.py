#!/usr/bin/env python3
"""
Data Science & Machine Learning Platform - Full Stack Application
Features:
- User Authentication (Login/Register)
- Dataset Management
- Machine Learning Training & Prediction
- Data Visualization
- Time Series Analysis
- Clustering Analysis
- RESTful API
- SQLite Database
"""

import os
import sys
import subprocess
from pathlib import Path

# Configuration
APP_NAME = "data-science-platform"
REQUIRED_PACKAGES = [
    'flask',
    'flask-login',
    'flask-sqlalchemy',
    'flask-wtf',
    'pandas',
    'numpy',
    'scikit-learn',
    'matplotlib',
    'seaborn',
    'plotly',
    'joblib',
    'wtforms'
]

def check_and_install_dependencies():
    """Check and install required packages"""
    missing = []
    for package in REQUIRED_PACKAGES:
        try:
            __import__(package.replace('-', '_'))
        except ImportError:
            missing.append(package)
    
    if missing:
        print(f"[*] Installing missing packages: {', '.join(missing)}")
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install"] + missing)
            print("[+] Dependencies installed successfully!")
        except Exception as e:
            print(f"[!] Error installing dependencies: {e}")
            return False
    else:
        print("[+] All dependencies are already installed!")
    return True

def create_app_structure():
    """Create the complete application structure"""
    print("[*] Creating Data Science Platform...")
    
    # Directory structure
    directories = [
        APP_NAME,
        f'{APP_NAME}/templates',
        f'{APP_NAME}/static',
        f'{APP_NAME}/static/css',
        f'{APP_NAME}/static/js',
        f'{APP_NAME}/static/uploads',
        f'{APP_NAME}/static/models',
        f'{APP_NAME}/static/datasets',
        f'{APP_NAME}/modules'
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"[+] Created directory: {directory}")

    # Define all file contents
    files = {
        # Main Application
        f'{APP_NAME}/app.py': '''from flask import Flask, render_template, request, redirect, url_for, flash, jsonify, send_file
from flask_login import LoginManager, UserMixin, login_user, logout_user, login_required, current_user
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
import os
import pandas as pd
import numpy as np
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, r2_score, mean_squared_error, silhouette_score
from sklearn.decomposition import PCA
import joblib
import plotly.express as px
import plotly.graph_objects as go
from plotly.utils import PlotlyJSONEncoder
from datetime import datetime
import io
import base64

# Initialize Flask App
app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-secret-key-change-this'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///datascience.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file

# Initialize extensions
db = SQLAlchemy(app)
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'

# Database Models
class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(200), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    def set_password(self, password):
        self.password_hash = generate_password_hash(password)
    
    def check_password(self, password):
        return check_password_hash(self.password_hash, password)

class Dataset(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    filename = db.Column(db.String(200), nullable=False)
    original_name = db.Column(db.String(200), nullable=False)
    filepath = db.Column(db.String(300), nullable=False)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    uploaded_at = db.Column(db.DateTime, default=datetime.utcnow)
    rows = db.Column(db.Integer)
    columns = db.Column(db.Integer)
    description = db.Column(db.Text)

class Model(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(200), nullable=False)
    model_type = db.Column(db.String(50), nullable=False)  # classification/regression/clustering
    algorithm = db.Column(db.String(100), nullable=False)
    dataset_id = db.Column(db.Integer, db.ForeignKey('dataset.id'))
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    accuracy = db.Column(db.Float)
    filepath = db.Column(db.String(300))
    parameters = db.Column(db.Text)  # JSON string

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# Helper Functions
def allowed_file(filename):
    ALLOWED_EXTENSIONS = {'csv', 'xlsx', 'xls', 'json'}
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def create_plot(df, plot_type, x_col, y_col=None, hue_col=None):
    """Create visualization plots"""
    plt.figure(figsize=(10, 6))
    
    if plot_type == 'scatter' and y_col:
        plt.scatter(df[x_col], df[y_col])
        plt.xlabel(x_col)
        plt.ylabel(y_col)
        plt.title(f'{y_col} vs {x_col}')
    
    elif plot_type == 'line' and y_col:
        plt.plot(df[x_col], df[y_col])
        plt.xlabel(x_col)
        plt.ylabel(y_col)
        plt.title(f'{y_col} over {x_col}')
    
    elif plot_type == 'bar':
        df[x_col].value_counts().plot(kind='bar')
        plt.xlabel(x_col)
        plt.ylabel('Count')
        plt.title(f'Distribution of {x_col}')
    
    elif plot_type == 'hist':
        df[x_col].hist()
        plt.xlabel(x_col)
        plt.ylabel('Frequency')
        plt.title(f'Histogram of {x_col}')
    
    elif plot_type == 'box':
        if y_col:
            df.boxplot(column=y_col, by=x_col)
        else:
            df.boxplot()
        plt.title(f'Box Plot')
    
    plt.tight_layout()
    
    # Convert plot to base64 string
    img = io.BytesIO()
    plt.savefig(img, format='png')
    img.seek(0)
    plot_url = base64.b64encode(img.getvalue()).decode()
    plt.close()
    
    return f'data:image/png;base64,{plot_url}'

# Routes
@app.route('/')
def index():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))
    return render_template('index.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form['username']
        email = request.form['email']
        password = request.form['password']
        
        if User.query.filter_by(username=username).first():
            flash('Username already exists')
            return redirect(url_for('register'))
        
        if User.query.filter_by(email=email).first():
            flash('Email already registered')
            return redirect(url_for('register'))
        
        user = User(username=username, email=email)
        user.set_password(password)
        db.session.add(user)
        db.session.commit()
        
        flash('Registration successful! Please login.')
        return redirect(url_for('login'))
    
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        user = User.query.filter_by(username=username).first()
        
        if user and user.check_password(password):
            login_user(user)
            return redirect(url_for('dashboard'))
        
        flash('Invalid username or password')
    
    return render_template('login.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('index'))

@app.route('/dashboard')
@login_required
def dashboard():
    datasets = Dataset.query.filter_by(user_id=current_user.id).count()
    models = Model.query.filter_by(user_id=current_user.id).count()
    return render_template('dashboard.html', datasets=datasets, models=models)

@app.route('/upload', methods=['GET', 'POST'])
@login_required
def upload_dataset():
    if request.method == 'POST':
        if 'file' not in request.files:
            flash('No file selected')
            return redirect(request.url)
        
        file = request.files['file']
        if file.filename == '':
            flash('No file selected')
            return redirect(request.url)
        
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            
            # Read dataset info
            try:
                if filename.endswith('.csv'):
                    df = pd.read_csv(filepath)
                elif filename.endswith(('.xlsx', '.xls')):
                    df = pd.read_excel(filepath)
                elif filename.endswith('.json'):
                    df = pd.read_json(filepath)
                
                dataset = Dataset(
                    filename=filename,
                    original_name=filename,
                    filepath=filepath,
                    user_id=current_user.id,
                    rows=len(df),
                    columns=len(df.columns),
                    description=request.form.get('description', '')
                )
                db.session.add(dataset)
                db.session.commit()
                
                flash(f'Dataset uploaded successfully! ({len(df)} rows, {len(df.columns)} columns)')
                return redirect(url_for('explore_dataset', dataset_id=dataset.id))
            
            except Exception as e:
                flash(f'Error reading file: {str(e)}')
                return redirect(request.url)
    
    return render_template('upload.html')

@app.route('/explore/<int:dataset_id>')
@login_required
def explore_dataset(dataset_id):
    dataset = Dataset.query.get_or_404(dataset_id)
    
    if dataset.user_id != current_user.id:
        flash('Access denied')
        return redirect(url_for('dashboard'))
    
    try:
        if dataset.filename.endswith('.csv'):
            df = pd.read_csv(dataset.filepath)
        elif dataset.filename.endswith(('.xlsx', '.xls')):
            df = pd.read_excel(dataset.filepath)
        elif dataset.filename.endswith('.json'):
            df = pd.read_json(dataset.filepath)
        
        # Get basic statistics
        stats = df.describe().to_html(classes='table table-striped')
        missing_values = df.isnull().sum().to_dict()
        data_types = df.dtypes.astype(str).to_dict()
        
        return render_template('explore.html', 
                             dataset=dataset,
                             stats=stats,
                             missing_values=missing_values,
                             data_types=data_types,
                             columns=list(df.columns),
                             preview=df.head(10).to_html(classes='table table-striped'))
    
    except Exception as e:
        flash(f'Error loading dataset: {str(e)}')
        return redirect(url_for('dashboard'))

@app.route('/visualize/<int:dataset_id>', methods=['GET', 'POST'])
@login_required
def visualize_dataset(dataset_id):
    dataset = Dataset.query.get_or_404(dataset_id)
    
    if dataset.user_id != current_user.id:
        flash('Access denied')
        return redirect(url_for('dashboard'))
    
    try:
        if dataset.filename.endswith('.csv'):
            df = pd.read_csv(dataset.filepath)
        elif dataset.filename.endswith(('.xlsx', '.xls')):
            df = pd.read_excel(dataset.filepath)
        
        columns = list(df.columns)
        plot_url = None
        
        if request.method == 'POST':
            plot_type = request.form['plot_type']
            x_col = request.form['x_col']
            y_col = request.form.get('y_col', None)
            
            plot_url = create_plot(df, plot_type, x_col, y_col)
        
        return render_template('visualize.html',
                             dataset=dataset,
                             columns=columns,
                             plot_url=plot_url)
    
    except Exception as e:
        flash(f'Error visualizing dataset: {str(e)}')
        return redirect(url_for('explore_dataset', dataset_id=dataset_id))

@app.route('/preprocess/<int:dataset_id>', methods=['GET', 'POST'])
@login_required
def preprocess_dataset(dataset_id):
    dataset = Dataset.query.get_or_404(dataset_id)
    
    if dataset.user_id != current_user.id:
        flash('Access denied')
        return redirect(url_for('dashboard'))
    
    try:
        if dataset.filename.endswith('.csv'):
            df = pd.read_csv(dataset.filepath)
        elif dataset.filename.endswith(('.xlsx', '.xls')):
            df = pd.read_excel(dataset.filepath)
        
        if request.method == 'POST':
            action = request.form['action']
            
            if action == 'handle_missing':
                strategy = request.form['strategy']
                if strategy == 'mean':
                    df = df.fillna(df.mean(numeric_only=True))
                elif strategy == 'median':
                    df = df.fillna(df.median(numeric_only=True))
                elif strategy == 'mode':
                    df = df.fillna(df.mode().iloc[0])
                elif strategy == 'drop':
                    df = df.dropna()
            
            elif action == 'encode_categorical':
                columns = request.form.getlist('cat_columns')
                for col in columns:
                    if col in df.columns:
                        le = LabelEncoder()
                        df[col] = le.fit_transform(df[col].astype(str))
            
            elif action == 'normalize':
                columns = request.form.getlist('num_columns')
                scaler = StandardScaler()
                df[columns] = scaler.fit_transform(df[columns])
            
            elif action == 'drop_columns':
                columns = request.form.getlist('drop_columns')
                df = df.drop(columns=columns, errors='ignore')
            
            # Save processed dataset
            new_filename = f'processed_{dataset.filename}'
            new_filepath = os.path.join(app.config['UPLOAD_FOLDER'], new_filename)
            
            if dataset.filename.endswith('.csv'):
                df.to_csv(new_filepath, index=False)
            elif dataset.filename.endswith(('.xlsx', '.xls')):
                df.to_excel(new_filepath, index=False)
            
            # Create new dataset record
            new_dataset = Dataset(
                filename=new_filename,
                original_name=new_filename,
                filepath=new_filepath,
                user_id=current_user.id,
                rows=len(df),
                columns=len(df.columns),
                description=f'Processed version of {dataset.original_name}'
            )
            db.session.add(new_dataset)
            db.session.commit()
            
            flash('Dataset processed successfully!')
            return redirect(url_for('explore_dataset', dataset_id=new_dataset.id))
        
        # Get column info for preprocessing
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
        missing_counts = df.isnull().sum().to_dict()
        
        return render_template('preprocess.html',
                             dataset=dataset,
                             numeric_cols=numeric_cols,
                             categorical_cols=categorical_cols,
                             missing_counts=missing_counts,
                             preview=df.head(10).to_html(classes='table table-striped'))
    
    except Exception as e:
        flash(f'Error preprocessing dataset: {str(e)}')
        return redirect(url_for('explore_dataset', dataset_id=dataset_id))

@app.route('/train/<int:dataset_id>', methods=['GET', 'POST'])
@login_required
def train_model(dataset_id):
    dataset = Dataset.query.get_or_404(dataset_id)
    
    if dataset.user_id != current_user.id:
        flash('Access denied')
        return redirect(url_for('dashboard'))
    
    try:
        if dataset.filename.endswith('.csv'):
            df = pd.read_csv(dataset.filepath)
        elif dataset.filename.endswith(('.xlsx', '.xls')):
            df = pd.read_excel(dataset.filepath)
        
        columns = df.columns.tolist()
        
        if request.method == 'POST':
            model_type = request.form['model_type']
            algorithm = request.form['algorithm']
            target = request.form['target']
            features = request.form.getlist('features')
            
            # Prepare data
            X = df[features]
            y = df[target]
            
            # Handle missing values
            X = X.fillna(X.mean())
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            
            # Train model
            model = None
            accuracy = None
            
            if model_type == 'classification':
                if algorithm == 'random_forest':
                    model = RandomForestClassifier(n_estimators=100, random_state=42)
                elif algorithm == 'logistic_regression':
                    model = LogisticRegression(random_state=42)
                
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                accuracy = accuracy_score(y_test, y_pred)
            
            elif model_type == 'regression':
                if algorithm == 'random_forest':
                    model = RandomForestRegressor(n_estimators=100, random_state=42)
                elif algorithm == 'linear_regression':
                    model = LinearRegression()
                
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                accuracy = r2_score(y_test, y_pred)
            
            elif model_type == 'clustering':
                if algorithm == 'kmeans':
                    n_clusters = int(request.form.get('n_clusters', 3))
                    model = KMeans(n_clusters=n_clusters, random_state=42)
                    model.fit(X)
                    accuracy = silhouette_score(X, model.labels_)
            
            if model:
                # Save model
                model_filename = f'model_{dataset.id}_{datetime.now().strftime("%Y%m%d_%H%M%S")}.joblib'
                model_filepath = os.path.join('static/models', model_filename)
                joblib.dump(model, model_filepath)
                
                # Save model record
                model_record = Model(
                    name=request.form.get('model_name', f'{algorithm}_{model_type}'),
                    model_type=model_type,
                    algorithm=algorithm,
                    dataset_id=dataset.id,
                    user_id=current_user.id,
                    accuracy=accuracy,
                    filepath=model_filepath,
                    parameters=json.dumps({'features': features, 'target': target})
                )
                db.session.add(model_record)
                db.session.commit()
                
                flash(f'Model trained successfully! Accuracy: {accuracy:.4f}')
                return redirect(url_for('models'))
        
        return render_template('train.html',
                             dataset=dataset,
                             columns=columns)
    
    except Exception as e:
        flash(f'Error training model: {str(e)}')
        return redirect(url_for('explore_dataset', dataset_id=dataset_id))

@app.route('/predict/<int:model_id>', methods=['GET', 'POST'])
@login_required
def predict(model_id):
    model_record = Model.query.get_or_404(model_id)
    
    if model_record.user_id != current_user.id:
        flash('Access denied')
        return redirect(url_for('dashboard'))
    
    # Load model
    model = joblib.load(model_record.filepath)
    params = json.loads(model_record.parameters)
    
    if request.method == 'POST':
        try:
            # Get input values
            input_data = {}
            for feature in params['features']:
                value = request.form.get(feature)
                input_data[feature] = [float(value) if value else 0]
            
            # Create DataFrame
            input_df = pd.DataFrame(input_data)
            
            # Make prediction
            prediction = model.predict(input_df)[0]
            
            return render_template('predict.html',
                                 model=model_record,
                                 params=params,
                                 prediction=prediction,
                                 input_data=input_data)
        
        except Exception as e:
            flash(f'Error making prediction: {str(e)}')
    
    return render_template('predict.html',
                         model=model_record,
                         params=params)

@app.route('/models')
@login_required
def models():
    user_models = Model.query.filter_by(user_id=current_user.id).all()
    return render_template('models.html', models=user_models)

@app.route('/api/datasets')
@login_required
def api_datasets():
    datasets = Dataset.query.filter_by(user_id=current_user.id).all()
    result = []
    for ds in datasets:
        result.append({
            'id': ds.id,
            'name': ds.original_name,
            'rows': ds.rows,
            'columns': ds.columns,
            'uploaded_at': ds.uploaded_at.isoformat()
        })
    return jsonify(result)

@app.route('/api/models')
@login_required
def api_models():
    models = Model.query.filter_by(user_id=current_user.id).all()
    result = []
    for m in models:
        result.append({
            'id': m.id,
            'name': m.name,
            'type': m.model_type,
            'algorithm': m.algorithm,
            'accuracy': m.accuracy,
            'created_at': m.created_at.isoformat()
        })
    return jsonify(result)

@app.route('/api/predict/<int:model_id>', methods=['POST'])
@login_required
def api_predict(model_id):
    model_record = Model.query.get_or_404(model_id)
    
    if model_record.user_id != current_user.id:
        return jsonify({'error': 'Access denied'}), 403
    
    try:
        data = request.json
        params = json.loads(model_record.parameters)
        
        # Load model
        model = joblib.load(model_record.filepath)
        
        # Prepare input
        input_data = {}
        for feature in params['features']:
            input_data[feature] = [data.get(feature, 0)]
        
        input_df = pd.DataFrame(input_data)
        prediction = model.predict(input_df)[0]
        
        return jsonify({
            'prediction': float(prediction) if isinstance(prediction, (int, float, np.number)) else str(prediction),
            'model': model_record.name,
            'type': model_record.model_type
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 400

# Create database tables
with app.app_context():
    db.create_all()
    
    # Create admin user if not exists
    if not User.query.filter_by(username='admin').first():
        admin = User(username='admin', email='admin@example.com')
        admin.set_password('admin123')
        db.session.add(admin)
        db.session.commit()

if __name__ == '__main__':
    print("[*] Starting Data Science Platform...")
    print("[*] Access at: http://127.0.0.1:5000")
    print("[*] Admin credentials: admin / admin123")
    app.run(host='0.0.0.0', port=5000, debug=True)''',

        # Templates
        f'{APP_NAME}/templates/base.html': '''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{% block title %}Data Science Platform{% endblock %}</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.1.3/dist/css/bootstrap.min.css" rel="stylesheet">
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.0.0/css/all.min.css">
    <link rel="stylesheet" href="{{ url_for('static', filename='css/style.css') }}">
</head>
<body>
    <nav class="navbar navbar-expand-lg navbar-dark bg-dark">
        <div class="container">
            <a class="navbar-brand" href="{{ url_for('index') }}">
                <i class="fas fa-chart-line"></i> Data Science Platform
            </a>
            <button class="navbar-toggler" type="button" data-bs-toggle="collapse" data-bs-target="#navbarNav">
                <span class="navbar-toggler-icon"></span>
            </button>
            <div class="collapse navbar-collapse" id="navbarNav">
                {% if current_user.is_authenticated %}
                <ul class="navbar-nav me-auto">
                    <li class="nav-item">
                        <a class="nav-link" href="{{ url_for('dashboard') }}">
                            <i class="fas fa-tachometer-alt"></i> Dashboard
                        </a>
                    </li>
                    <li class="nav-item">
                        <a class="nav-link" href="{{ url_for('upload_dataset') }}">
                            <i class="fas fa-upload"></i> Upload Dataset
                        </a>
                    </li>
                    <li class="nav-item">
                        <a class="nav-link" href="{{ url_for('models') }}">
                            <i class="fas fa-robot"></i> Models
                        </a>
                    </li>
                </ul>
                <ul class="navbar-nav">
                    <li class="nav-item">
                        <span class="nav-link">Welcome, {{ current_user.username }}</span>
                    </li>
                    <li class="nav-item">
                        <a class="nav-link" href="{{ url_for('logout') }}">
                            <i class="fas fa-sign-out-alt"></i> Logout
                        </a>
                    </li>
                </ul>
                {% else %}
                <ul class="navbar-nav ms-auto">
                    <li class="nav-item">
                        <a class="nav-link" href="{{ url_for('login') }}">Login</a>
                    </li>
                    <li class="nav-item">
                        <a class="nav-link" href="{{ url_for('register') }}">Register</a>
                    </li>
                </ul>
                {% endif %}
            </div>
        </div>
    </nav>

    <div class="container mt-4">
        {% with messages = get_flashed_messages() %}
            {% if messages %}
                {% for message in messages %}
                <div class="alert alert-info alert-dismissible fade show" role="alert">
                    {{ message }}
                    <button type="button" class="btn-close" data-bs-dismiss="alert"></button>
                </div>
                {% endfor %}
            {% endif %}
        {% endwith %}

        {% block content %}{% endblock %}
    </div>

    <footer class="footer mt-5 py-3 bg-light">
        <div class="container text-center">
            <span class="text-muted">Data Science Platform &copy; 2024</span>
        </div>
    </footer>

    <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.1.3/dist/js/bootstrap.bundle.min.js"></script>
    <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
    <script src="{{ url_for('static', filename='js/main.js') }}"></script>
    {% block scripts %}{% endblock %}
</body>
</html>''',

        f'{APP_NAME}/templates/index.html': '''{% extends "base.html" %}

{% block title %}Home - Data Science Platform{% endblock %}

{% block content %}
<div class="row justify-content-center mt-5">
    <div class="col-md-8 text-center">
        <h1 class="display-4 mb-4">
            <i class="fas fa-chart-line text-primary"></i>
            Data Science & Machine Learning Platform
        </h1>
        <p class="lead mb-4">
            A comprehensive platform for data analysis, machine learning, and visualization.
            Upload datasets, train models, make predictions, and visualize insights.
        </p>
        
        <div class="row mt-5">
            <div class="col-md-4 mb-4">
                <div class="card h-100 border-primary">
                    <div class="card-body text-center">
                        <i class="fas fa-database fa-3x text-primary mb-3"></i>
                        <h4>Data Management</h4>
                        <p>Upload, explore, and preprocess datasets with powerful tools.</p>
                    </div>
                </div>
            </div>
            
            <div class="col-md-4 mb-4">
                <div class="card h-100 border-success">
                    <div class="card-body text-center">
                        <i class="fas fa-robot fa-3x text-success mb-3"></i>
                        <h4>Machine Learning</h4>
                        <p>Train classification, regression, and clustering models.</p>
                    </div>
                </div>
            </div>
            
            <div class="col-md-4 mb-4">
                <div class="card h-100 border-info">
                    <div class="card-body text-center">
                        <i class="fas fa-chart-bar fa-3x text-info mb-3"></i>
                        <h4>Visualization</h4>
                        <p>Create beautiful charts and interactive visualizations.</p>
                    </div>
                </div>
            </div>
        </div>
        
        <div class="mt-5">
            {% if not current_user.is_authenticated %}
            <a href="{{ url_for('register') }}" class="btn btn-primary btn-lg mx-2">
                <i class="fas fa-user-plus"></i> Get Started
            </a>
            <a href="{{ url_for('login') }}" class="btn btn-outline-primary btn-lg mx-2">
                <i class="fas fa-sign-in-alt"></i> Login
            </a>
            {% else %}
            <a href="{{ url_for('dashboard') }}" class="btn btn-success btn-lg">
                <i class="fas fa-tachometer-alt"></i> Go to Dashboard
            </a>
            {% endif %}
        </div>
        
        <div class="mt-5">
            <h5>Features Include:</h5>
            <div class="row mt-3">
                <div class="col-md-6 text-start">
                    <ul class="list-group list-group-flush">
                        <li class="list-group-item">
                            <i class="fas fa-check text-success"></i> User Authentication
                        </li>
                        <li class="list-group-item">
                            <i class="fas fa-check text-success"></i> Dataset Management
                        </li>
                        <li class="list-group-item">
                            <i class="fas fa-check text-success"></i> Data Preprocessing
                        </li>
                        <li class="list-group-item">
                            <i class="fas fa-check text-success"></i> Exploratory Data Analysis
                        </li>
                    </ul>
                </div>
                <div class="col-md-6 text-start">
                    <ul class="list-group list-group-flush">
                        <li class="list-group-item">
                            <i class="fas fa-check text-success"></i> Model Training
                        </li>
                        <li class="list-group-item">
                            <i class="fas fa-check text-success"></i> Real-time Predictions
                        </li>
                        <li class="list-group-item">
                            <i class="fas fa-check text-success"></i> Data Visualization
                        </li>
                        <li class="list-group-item">
                            <i class="fas fa-check text-success"></i> RESTful API
                        </li>
                    </ul>
                </div>
            </div>
        </div>
    </div>
</div>
{% endblock %}''',

        f'{APP_NAME}/templates/login.html': '''{% extends "base.html" %}

{% block title %}Login{% endblock %}

{% block content %}
<div class="row justify-content-center">
    <div class="col-md-6">
        <div class="card">
            <div class="card-header">
                <h4 class="mb-0"><i class="fas fa-sign-in-alt"></i> Login</h4>
            </div>
            <div class="card-body">
                <form method="POST" action="{{ url_for('login') }}">
                    <div class="mb-3">
                        <label for="username" class="form-label">Username</label>
                        <input type="text" class="form-control" id="username" name="username" required>
                    </div>
                    <div class="mb-3">
                        <label for="password" class="form-label">Password</label>
                        <input type="password" class="form-control" id="password" name="password" required>
                    </div>
                    <button type="submit" class="btn btn-primary">
                        <i class="fas fa-sign-in-alt"></i> Login
                    </button>
                    <a href="{{ url_for('register') }}" class="btn btn-link">
                        Don't have an account? Register
                    </a>
                </form>
            </div>
        </div>
    </div>
</div>
{% endblock %}''',

        f'{APP_NAME}/templates/register.html': '''{% extends "base.html" %}

{% block title %}Register{% endblock %}

{% block content %}
<div class="row justify-content-center">
    <div class="col-md-6">
        <div class="card">
            <div class="card-header">
                <h4 class="mb-0"><i class="fas fa-user-plus"></i> Register</h4>
            </div>
            <div class="card-body">
                <form method="POST" action="{{ url_for('register') }}">
                    <div class="mb-3">
                        <label for="username" class="form-label">Username</label>
                        <input type="text" class="form-control" id="username" name="username" required>
                    </div>
                    <div class="mb-3">
                        <label for="email" class="form-label">Email</label>
                        <input type="email" class="form-control" id="email" name="email" required>
                    </div>
                    <div class="mb-3">
                        <label for="password" class="form-label">Password</label>
                        <input type="password" class="form-control" id="password" name="password" required>
                    </div>
                    <button type="submit" class="btn btn-primary">
                        <i class="fas fa-user-plus"></i> Register
                    </button>
                    <a href="{{ url_for('login') }}" class="btn btn-link">
                        Already have an account? Login
                    </a>
                </form>
            </div>
        </div>
    </div>
</div>
{% endblock %}''',

        f'{APP_NAME}/templates/dashboard.html': '''{% extends "base.html" %}

{% block title %}Dashboard{% endblock %}

{% block content %}
<div class="row mb-4">
    <div class="col-md-12">
        <h2><i class="fas fa-tachometer-alt"></i> Dashboard</h2>
        <p class="text-muted">Welcome back, {{ current_user.username }}!</p>
    </div>
</div>

<div class="row mb-4">
    <div class="col-md-6">
        <div class="card text-white bg-primary">
            <div class="card-body">
                <div class="d-flex justify-content-between">
                    <div>
                        <h5 class="card-title">Datasets</h5>
                        <h2 class="display-4">{{ datasets }}</h2>
                    </div>
                    <div>
                        <i class="fas fa-database fa-4x"></i>
                    </div>
                </div>
                <a href="{{ url_for('upload_dataset') }}" class="text-white">
                    <i class="fas fa-plus"></i> Upload New Dataset
                </a>
            </div>
        </div>
    </div>
    
    <div class="col-md-6">
        <div class="card text-white bg-success">
            <div class="card-body">
                <div class="d-flex justify-content-between">
                    <div>
                        <h5 class="card-title">Models</h5>
                        <h2 class="display-4">{{ models }}</h2>
                    </div>
                    <div>
                        <i class="fas fa-robot fa-4x"></i>
                    </div>
                </div>
                <a href="{{ url_for('models') }}" class="text-white">
                    <i class="fas fa-eye"></i> View All Models
                </a>
            </div>
        </div>
    </div>
</div>

<div class="row">
    <div class="col-md-12">
        <div class="card">
            <div class="card-header">
                <h5 class="mb-0">Quick Actions</h5>
            </div>
            <div class="card-body">
                <div class="row">
                    <div class="col-md-3 mb-3">
                        <a href="{{ url_for('upload_dataset') }}" class="btn btn-outline-primary btn-lg w-100">
                            <i class="fas fa-upload fa-2x mb-2"></i><br>
                            Upload Data
                        </a>
                    </div>
                    <div class="col-md-3 mb-3">
                        <a href="{{ url_for('models') }}" class="btn btn-outline-success btn-lg w-100">
                            <i class="fas fa-robot fa-2x mb-2"></i><br>
                            Train Model
                        </a>
                    </div>
                    <div class="col-md-3 mb-3">
                        <a href="{{ url_for('api_datasets') }}" class="btn btn-outline-info btn-lg w-100">
                            <i class="fas fa-code fa-2x mb-2"></i><br>
                            API Explorer
                        </a>
                    </div>
                    <div class="col-md-3 mb-3">
                        <a href="{{ url_for('logout') }}" class="btn btn-outline-danger btn-lg w-100">
                            <i class="fas fa-sign-out-alt fa-2x mb-2"></i><br>
                            Logout
                        </a>
                    </div>
                </div>
            </div>
        </div>
    </div>
</div>

<div class="row mt-4">
    <div class="col-md-12">
        <div class="card">
            <div class="card-header">
                <h5 class="mb-0">Getting Started</h5>
            </div>
            <div class="card-body">
                <ol>
                    <li class="mb-2">
                        <strong>Upload your dataset</strong> - Click "Upload Dataset" to add CSV, Excel, or JSON files
                    </li>
                    <li class="mb-2">
                        <strong>Explore and preprocess</strong> - Clean and prepare your data for analysis
                    </li>
                    <li class="mb-2">
                        <strong>Train models</strong> - Choose from classification, regression, or clustering algorithms
                    </li>
                    <li class="mb-2">
                        <strong>Make predictions</strong> - Use your trained models to make real-time predictions
                    </li>
                    <li>
                        <strong>Use the API</strong> - Integrate with other applications using our RESTful API
                    </li>
                </ol>
            </div>
        </div>
    </div>
</div>
{% endblock %}''',

        f'{APP_NAME}/templates/upload.html': '''{% extends "base.html" %}

{% block title %}Upload Dataset{% endblock %}

{% block content %}
<div class="row">
    <div class="col-md-8 offset-md-2">
        <div class="card">
            <div class="card-header">
                <h4 class="mb-0"><i class="fas fa-upload"></i> Upload Dataset</h4>
            </div>
            <div class="card-body">
                <form method="POST" action="{{ url_for('upload_dataset') }}" enctype="multipart/form-data">
                    <div class="mb-3">
                        <label for="file" class="form-label">Select File</label>
                        <input type="file" class="form-control" id="file" name="file" accept=".csv,.xlsx,.xls,.json" required>
                        <div class="form-text">
                            Supported formats: CSV, Excel (.xlsx, .xls), JSON
                        </div>
                    </div>
                    
                    <div class="mb-3">
                        <label for="description" class="form-label">Description (Optional)</label>
                        <textarea class="form-control" id="description" name="description" rows="3"></textarea>
                    </div>
                    
                    <div class="alert alert-info">
                        <i class="fas fa-info-circle"></i>
                        <strong>Tips for successful upload:</strong>
                        <ul class="mb-0 mt-2">
                            <li>CSV files should use comma as delimiter</li>
                            <li>Excel files should have data in the first sheet</li>
                            <li>JSON files should be in records format</li>
                            <li>Maximum file size: 16MB</li>
                        </ul>
                    </div>
                    
                    <button type="submit" class="btn btn-primary">
                        <i class="fas fa-upload"></i> Upload Dataset
                    </button>
                    <a href="{{ url_for('dashboard') }}" class="btn btn-outline-secondary">
                        <i class="fas fa-times"></i> Cancel
                    </a>
                </form>
            </div>
        </div>
    </div>
</div>
{% endblock %}''',

        # Static files
        f'{APP_NAME}/static/css/style.css': '''/* Custom styles for Data Science Platform */

body {
    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    background-color: #f8f9fa;
}

.navbar-brand {
    font-weight: bold;
    font-size: 1.5rem;
}

.card {
    border-radius: 10px;
    box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    margin-bottom: 20px;
}

.card-header {
    border-radius: 10px 10px 0 0 !important;
    font-weight: bold;
}

.btn-lg {
    padding: 15px 30px;
    font-size: 1.1rem;
}

.table {
    background-color: white;
}

.table th {
    background-color: #f8f9fa;
    font-weight: 600;
}

.alert {
    border-radius: 8px;
}

.footer {
    border-top: 1px solid #dee2e6;
}

/* Dataset preview */
.preview-table {
    max-height: 400px;
    overflow-y: auto;
}

/* Visualization */
.plot-container {
    background-color: white;
    padding: 20px;
    border-radius: 8px;
    box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
}

/* Model cards */
.model-card {
    transition: transform 0.3s;
}

.model-card:hover {
    transform: translateY(-5px);
    box-shadow: 0 6px 12px rgba(0, 0, 0, 0.15);
}

/* Progress bars */
.progress {
    height: 10px;
    border-radius: 5px;
}

/* Responsive adjustments */
@media (max-width: 768px) {
    .display-4 {
        font-size: 2.5rem;
    }
    
    .btn-lg {
        padding: 12px 24px;
        font-size: 1rem;
    }
}

/* Custom colors */
.bg-gradient-primary {
    background: linear-gradient(45deg, #667eea 0%, #764ba2 100%) !important;
}

.bg-gradient-success {
    background: linear-gradient(45deg, #11998e 0%, #38ef7d 100%) !important;
}

.bg-gradient-info {
    background: linear-gradient(45deg, #00c6ff 0%, #0072ff 100%) !important;
}

/* Loading spinner */
.spinner-container {
    display: flex;
    justify-content: center;
    align-items: center;
    min-height: 200px;
}

/* Feature list */
.feature-list .list-group-item {
    border: none;
    padding-left: 0;
    padding-right: 0;
}

/* API documentation */
.code-block {
    background-color: #f5f5f5;
    padding: 15px;
    border-radius: 5px;
    font-family: 'Courier New', monospace;
    overflow-x: auto;
}

/* Prediction result */
.prediction-result {
    font-size: 2rem;
    font-weight: bold;
    color: #28a745;
    text-align: center;
    padding: 20px;
    background-color: #f8f9fa;
    border-radius: 8px;
    border: 2px dashed #28a745;
}''',

        f'{APP_NAME}/static/js/main.js': '''// Main JavaScript for Data Science Platform

document.addEventListener('DOMContentLoaded', function() {
    // Initialize tooltips
    var tooltipTriggerList = [].slice.call(document.querySelectorAll('[data-bs-toggle="tooltip"]'))
    var tooltipList = tooltipTriggerList.map(function (tooltipTriggerEl) {
        return new bootstrap.Tooltip(tooltipTriggerEl)
    });

    // File upload preview
    const fileInput = document.getElementById('file');
    if (fileInput) {
        fileInput.addEventListener('change', function(e) {
            const fileName = e.target.files[0].name;
            const fileSize = (e.target.files[0].size / (1024 * 1024)).toFixed(2);
            
            // Update UI with file info
            const fileInfo = document.createElement('div');
            fileInfo.className = 'alert alert-info mt-2';
            fileInfo.innerHTML = `
                <i class="fas fa-file"></i> Selected: <strong>${fileName}</strong> (${fileSize} MB)
            `;
            
            const existingInfo = fileInput.parentNode.querySelector('.alert');
            if (existingInfo) {
                existingInfo.remove();
            }
            
            fileInput.parentNode.appendChild(fileInfo);
        });
    }

    // Auto-dismiss alerts after 5 seconds
    setTimeout(function() {
        const alerts = document.querySelectorAll('.alert');
        alerts.forEach(function(alert) {
            const bsAlert = new bootstrap.Alert(alert);
            bsAlert.close();
        });
    }, 5000);

    // Form validation
    const forms = document.querySelectorAll('.needs-validation');
    Array.prototype.slice.call(forms).forEach(function(form) {
        form.addEventListener('submit', function(event) {
            if (!form.checkValidity()) {
                event.preventDefault();
                event.stopPropagation();
            }
            form.classList.add('was-validated');
        }, false);
    });

    // Real-time prediction form
    const predictionForm = document.getElementById('prediction-form');
    if (predictionForm) {
        predictionForm.addEventListener('submit', function(e) {
            e.preventDefault();
            
            const formData = new FormData(predictionForm);
            const modelId = predictionForm.dataset.modelId;
            
            fetch(`/api/predict/${modelId}`, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify(Object.fromEntries(formData))
            })
            .then(response => response.json())
            .then(data => {
                if (data.error) {
                    alert('Error: ' + data.error);
                } else {
                    const resultDiv = document.getElementById('prediction-result');
                    resultDiv.innerHTML = `
                        <div class="prediction-result">
                            <h4>Prediction Result</h4>
                            <div class="display-4">${data.prediction}</div>
                            <p class="text-muted">Using ${data.model} (${data.type})</p>
                        </div>
                    `;
                    resultDiv.scrollIntoView({ behavior: 'smooth' });
                }
            })
            .catch(error => {
                console.error('Error:', error);
                alert('An error occurred while making the prediction.');
            });
        });
    }

    // Dataset preview toggle
    const previewToggle = document.getElementById('preview-toggle');
    if (previewToggle) {
        previewToggle.addEventListener('click', function() {
            const previewTable = document.getElementById('preview-table');
            previewTable.classList.toggle('d-none');
            this.innerHTML = previewTable.classList.contains('d-none') 
                ? '<i class="fas fa-eye"></i> Show Preview' 
                : '<i class="fas fa-eye-slash"></i> Hide Preview';
        });
    }

    // Model accuracy visualization
    const accuracyChart = document.getElementById('accuracy-chart');
    if (accuracyChart) {
        const ctx = accuracyChart.getContext('2d');
        const modelData = JSON.parse(accuracyChart.dataset.models);
        
        const labels = modelData.map(m => m.name);
        const accuracies = modelData.map(m => m.accuracy * 100);
        
        new Chart(ctx, {
            type: 'bar',
            data: {
                labels: labels,
                datasets: [{
                    label: 'Accuracy (%)',
                    data: accuracies,
                    backgroundColor: accuracies.map(acc => 
                        acc >= 80 ? '#28a745' : 
                        acc >= 60 ? '#ffc107' : '#dc3545'
                    ),
                    borderColor: '#343a40',
                    borderWidth: 1
                }]
            },
            options: {
                responsive: true,
                scales: {
                    y: {
                        beginAtZero: true,
                        max: 100,
                        title: {
                            display: true,
                            text: 'Accuracy (%)'
                        }
                    },
                    x: {
                        title: {
                            display: true,
                            text: 'Models'
                        }
                    }
                }
            }
        });
    }
});

// Utility functions
function formatBytes(bytes, decimals = 2) {
    if (bytes === 0) return '0 Bytes';
    const k = 1024;
    const dm = decimals < 0 ? 0 : decimals;
    const sizes = ['Bytes', 'KB', 'MB', 'GB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return parseFloat((bytes / Math.pow(k, i)).toFixed(dm)) + ' ' + sizes[i];
}

function formatDate(dateString) {
    const date = new Date(dateString);
    return date.toLocaleDateString() + ' ' + date.toLocaleTimeString();
}

// API testing function
function testAPI(endpoint) {
    fetch(endpoint)
        .then(response => response.json())
        .then(data => {
            console.log('API Response:', data);
            alert(`API Test Successful! Retrieved ${data.length} items.`);
        })
        .catch(error => {
            console.error('API Error:', error);
            alert('API Test Failed. Check console for details.');
        });
}''',

        # Additional templates (simplified versions)
        f'{APP_NAME}/templates/explore.html': '''{% extends "base.html" %}

{% block title %}Explore Dataset{% endblock %}

{% block content %}
<div class="row">
    <div class="col-md-12">
        <div class="d-flex justify-content-between align-items-center mb-4">
            <h2><i class="fas fa-search"></i> Explore Dataset</h2>
            <a href="{{ url_for('dashboard') }}" class="btn btn-outline-secondary">
                <i class="fas fa-arrow-left"></i> Back to Dashboard
            </a>
        </div>
        
        <div class="card mb-4">
            <div class="card-header">
                <h5 class="mb-0">Dataset Information</h5>
            </div>
            <div class="card-body">
                <div class="row">
                    <div class="col-md-6">
                        <p><strong>File Name:</strong> {{ dataset.original_name }}</p>
                        <p><strong>Uploaded:</strong> {{ dataset.uploaded_at.strftime('%Y-%m-%d %H:%M') }}</p>
                        <p><strong>Description:</strong> {{ dataset.description or 'No description' }}</p>
                    </div>
                    <div class="col-md-6">
                        <p><strong>Rows:</strong> {{ dataset.rows }}</p>
                        <p><strong>Columns:</strong> {{ dataset.columns }}</p>
                        <p><strong>Size:</strong> Calculating...</p>
                    </div>
                </div>
            </div>
        </div>
        
        <div class="row">
            <div class="col-md-4">
                <div class="card">
                    <div class="card-header">
                        <h6 class="mb-0">Quick Actions</h6>
                    </div>
                    <div class="card-body">
                        <a href="{{ url_for('visualize_dataset', dataset_id=dataset.id) }}" class="btn btn-info w-100 mb-2">
                            <i class="fas fa-chart-bar"></i> Visualize Data
                        </a>
                        <a href="{{ url_for('preprocess_dataset', dataset_id=dataset.id) }}" class="btn btn-warning w-100 mb-2">
                            <i class="fas fa-cogs"></i> Preprocess Data
                        </a>
                        <a href="{{ url_for('train_model', dataset_id=dataset.id) }}" class="btn btn-success w-100 mb-2">
                            <i class="fas fa-robot"></i> Train Model
                        </a>
                    </div>
                </div>
                
                <div class="card mt-4">
                    <div class="card-header">
                        <h6 class="mb-0">Data Types</h6>
                    </div>
                    <div class="card-body">
                        <ul class="list-group list-group-flush">
                            {% for col, dtype in data_types.items() %}
                            <li class="list-group-item d-flex justify-content-between">
                                <span>{{ col }}</span>
                                <span class="badge bg-secondary">{{ dtype }}</span>
                            </li>
                            {% endfor %}
                        </ul>
                    </div>
                </div>
            </div>
            
            <div class="col-md-8">
                <div class="card">
                    <div class="card-header d-flex justify-content-between align-items-center">
                        <h6 class="mb-0">Data Preview (First 10 rows)</h6>
                        <button class="btn btn-sm btn-outline-primary" id="preview-toggle">
                            <i class="fas fa-eye-slash"></i> Hide Preview
                        </button>
                    </div>
                    <div class="card-body" id="preview-table">
                        {{ preview|safe }}
                    </div>
                </div>
                
                <div class="card mt-4">
                    <div class="card-header">
                        <h6 class="mb-0">Missing Values</h6>
                    </div>
                    <div class="card-body">
                        <table class="table table-sm">
                            <thead>
                                <tr>
                                    <th>Column</th>
                                    <th>Missing Values</th>
                                </tr>
                            </thead>
                            <tbody>
                                {% for col, count in missing_values.items() %}
                                <tr>
                                    <td>{{ col }}</td>
                                    <td>
                                        <span class="badge {{ 'bg-danger' if count > 0 else 'bg-success' }}">
                                            {{ count }}
                                        </span>
                                    </td>
                                </tr>
                                {% endfor %}
                            </tbody>
                        </table>
                    </div>
                </div>
                
                <div class="card mt-4">
                    <div class="card-header">
                        <h6 class="mb-0">Statistical Summary</h6>
                    </div>
                    <div class="card-body preview-table">
                        {{ stats|safe }}
                    </div>
                </div>
            </div>
        </div>
    </div>
</div>
{% endblock %}

{% block scripts %}
<script>
    // Preview toggle functionality
    document.getElementById('preview-toggle').addEventListener('click', function() {
        const previewTable = document.getElementById('preview-table');
        previewTable.classList.toggle('d-none');
        this.innerHTML = previewTable.classList.contains('d-none') 
            ? '<i class="fas fa-eye"></i> Show Preview' 
            : '<i class="fas fa-eye-slash"></i> Hide Preview';
    });
</script>
{% endblock %}''',
    }

    # Create all files
    for filepath, content in files.items():
        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(content)
            print(f"[+] Created file: {filepath}")
        except Exception as e:
            print(f"[!] Error creating {filepath}: {e}")
    
    print("[+] Data Science Platform created successfully!")

def run_data_science_app():
    """Start the Data Science Platform"""
    print("\n" + "="*60)
    print("🧠 DATA SCIENCE & MACHINE LEARNING PLATFORM")
    print("="*60)
    print("👉 Access at: http://127.0.0.1:5000")
    print("👉 Admin credentials: admin / admin123")
    print("👉 Press Ctrl+C to stop the server")
    print("="*60 + "\n")
    
    try:
        os.chdir(APP_NAME)
        subprocess.run([sys.executable, "app.py"])
    except KeyboardInterrupt:
        print("\n[!] Server stopped by user")
    except Exception as e:
        print(f"[!] Error running application: {e}")

def main():
    """Main setup function"""
    print("\n" + "="*60)
    print("🚀 SETTING UP DATA SCIENCE & ML PLATFORM")
    print("="*60 + "\n")
    
    # Check and install dependencies
    if not check_and_install_dependencies():
        print("[!] Failed to install dependencies. Exiting.")
        sys.exit(1)
    
    # Create application structure
    create_app_structure()
    
    # Run the application
    run_data_science_app()

if __name__ == "__main__":
    main()