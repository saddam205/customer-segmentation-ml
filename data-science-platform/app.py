from flask import Flask, render_template, request, redirect, url_for, flash, jsonify, send_file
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
    app.run(host='0.0.0.0', port=5000, debug=True)