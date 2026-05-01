import sqlite3
from contextlib import contextmanager
from werkzeug.security import generate_password_hash, check_password_hash
from flask import Flask, render_template, request, jsonify, send_from_directory, redirect, url_for, session, flash
import joblib, json, os, numpy as np, pandas as pd
import warnings
from functools import lru_cache, wraps
import hashlib
from datetime import datetime
from werkzeug.utils import secure_filename
import secrets
import time
import socket
from flask_dance.contrib.google import make_google_blueprint
from flask_dance.contrib.google import google
import wsgi

# Flask-Login imports only (removed OAuth for now)
from flask_login import LoginManager, UserMixin, login_user, logout_user, login_required, current_user

warnings.filterwarnings("ignore", category=UserWarning)
import os
import logging

# Suppress Flask development server bad request logs
logging.getLogger('werkzeug').setLevel(logging.ERROR)

# Allow insecure transport for local testing (HTTP instead of HTTPS)
os.environ['OAUTHLIB_INSECURE_TRANSPORT'] = '1'

# Import sklearn modules
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold, cross_val_score, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, label_binarize, PowerTransformer, FunctionTransformer
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_curve, auc, ConfusionMatrixDisplay, classification_report, accuracy_score, confusion_matrix, roc_auc_score, f1_score, balanced_accuracy_score
from sklearn.calibration import CalibratedClassifierCV
from sklearn.multiclass import OneVsRestClassifier
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

# ✅ Flask app - SINGLE INSTANCE
app = Flask(__name__)
app.secret_key = secrets.token_hex(32)

# ================== NEW: Consistent Evaluation Storage ==================
CONSISTENT_METRICS_FILE = os.path.join("artifacts", "consistent_metrics.json")

# ================== NEW: Evaluation Metrics Storage ==================
def save_consistent_metrics(metrics):
    """Save evaluation metrics for consistent display"""
    try:
        os.makedirs("artifacts", exist_ok=True)
        with open(CONSISTENT_METRICS_FILE, 'w') as f:
            json.dump(metrics, f, indent=4)
        print(f"✅ Consistent metrics saved: {metrics}")
        return True
    except Exception as e:
        print(f"❌ Error saving consistent metrics: {e}")
        return False

def load_consistent_metrics():
    """Load evaluation metrics for consistent display"""
    try:
        if os.path.exists(CONSISTENT_METRICS_FILE):
            with open(CONSISTENT_METRICS_FILE, 'r') as f:
                metrics = json.load(f)
            print(f"✅ Consistent metrics loaded: {metrics.get('accuracy', 'N/A')}")
            return metrics
        else:
            print("⚠️ No consistent metrics found")
            return None
    except Exception as e:
        print(f"❌ Error loading consistent metrics: {e}")
        return None

def calculate_consistent_metrics():
    """Calculate and save consistent evaluation metrics"""
    try:
        if rfm.empty or 'Segment' not in rfm.columns or model_pipe is None:
            print("❌ Cannot calculate metrics: missing data or model")
            return None
        
        # Use fixed random state for reproducibility
        X = rfm[['Recency', 'Frequency', 'Monetary']].values
        y = rfm['Segment'].values
        
        # ALWAYS use the same split for consistency
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Make predictions
        y_pred = model_pipe.predict(X_test)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='weighted')
        recall = recall_score(y_test, y_pred, average='weighted')
        f1 = f1_score(y_test, y_pred, average='weighted')
        
        # Calculate AUC if possible
        auc_score = None
        if hasattr(model_pipe, "predict_proba"):
            try:
                y_score = model_pipe.predict_proba(X_test)
                y_test_bin = label_binarize(y_test, classes=sorted(np.unique(y_test)))
                auc_score = roc_auc_score(y_test_bin, y_score, average='weighted', multi_class='ovr')
            except:
                auc_score = None
        
        # Calculate confusion matrix values
        from sklearn.metrics import confusion_matrix
        cm = confusion_matrix(y_test, y_pred)
        
        metrics = {
            "accuracy": float(accuracy),
            "precision": float(precision),
            "recall": float(recall),
            "f1_score": float(f1),
            "auc_score": float(auc_score) if auc_score is not None else None,
            "total_customers": int(len(rfm)),
            "segments_count": int(len(np.unique(y))),
            "imbalance_ratio": class_imbalance_metrics.get("imbalance_ratio", 4.02),
            "confusion_matrix": cm.tolist() if cm is not None else [],
            "calculated_at": datetime.now().isoformat(),
            "model_version": "1.0"
        }
        
        # Save for consistency
        save_consistent_metrics(metrics)
        
        print(f"✅ Consistent metrics calculated: Accuracy={accuracy:.4f}")
        return metrics
        
    except Exception as e:
        print(f"❌ Error calculating consistent metrics: {e}")
        import traceback
        traceback.print_exc()
        return None

# Import precision_score and recall_score
from sklearn.metrics import precision_score, recall_score

#---------------------


#----------------------------
# ✅ Flask-Login setup - ONLY ONCE
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = "admin_login"



# ✅ User class
class User(UserMixin):
    def __init__(self, id, name, email, is_admin=False):
        self.id = id
        self.name = name
        self.email = email
        self.is_admin = is_admin

    def is_authenticated(self):
        return True

    def is_active(self):
        return True

    def is_anonymous(self):
        return False

    def get_id(self):
        return str(self.id)

# ✅ User loader - FIXED
@login_manager.user_loader
def load_user(user_id):
    try:
        with get_db_connection() as conn:
            c = conn.cursor()
            c.execute('SELECT * FROM users WHERE id = ?', (user_id,))
            user_data = c.fetchone()
            
            if user_data:
                return User(
                    id=user_data['id'],
                    name=user_data['username'],
                    email=user_data['email'],
                    is_admin=bool(user_data['is_admin'])
                )
    except Exception as e:
        print(f"Error loading user: {e}")
    return None

# ================== Business Cluster Interpretation ==================
CLUSTER_INTERPRETATIONS = {
    "0": {
        "name": "High-Value Customers",
        "description": "High-spending, frequent, recent customers with excellent CLV",
        "business_meaning": "Premium segment - top revenue contributors",
        "rfm_pattern": "Low Recency, High Frequency, High Monetary",
        "recommended_actions": [
            "Premium loyalty programs",
            "Exclusive offers",
            "VIP customer service",
            "Early access to new products"
        ],
        "kpis": {
            "clv": "Very High (>$10k)",
            "retention_rate": ">90%",
            "churn_risk": "Low (<5%)",
            "reactivation_rate": "N/A (already active)",
            "marketing_roi": "Very High"
        },
        "color": "#27ae60",
        "icon": "⭐"
    },
    "1": {
        "name": "Loyal Customers",
        "description": "Regular customers with moderate spending",
        "business_meaning": "Core customer base with good retention",
        "rfm_pattern": "Low Recency, High Frequency, Medium Monetary",
        "recommended_actions": [
            "Loyalty rewards",
            "Cross-selling opportunities",
            "Moderate discounts",
            "Feedback collection"
        ],
        "kpis": {
            "clv": "Medium ($3k-$10k)",
            "retention_rate": "75-90%",
            "churn_risk": "Medium (10-20%)",
            "reactivation_rate": "N/A",
            "marketing_roi": "High"
        },
        "color": "#3498db",
        "icon": "🤝"
    },
    "2": {
        "name": "At-Risk Customers",
        "description": "Customers showing signs of disengagement",
        "business_meaning": "Potential churn candidates needing intervention",
        "rfm_pattern": "High Recency, Low Frequency, Low Monetary",
        "recommended_actions": [
            "Re-engagement campaigns",
            "Special discounts",
            "Win-back offers",
            "Personalized outreach"
        ],
        "kpis": {
            "clv": "Low (<$3k)",
            "retention_rate": "<60%",
            "churn_risk": "High (>30%)",
            "reactivation_rate": "40-60%",
            "marketing_roi": "Medium"
        },
        "color": "#f39c12",
        "icon": "⚠️"
    },
    "3": {
        "name": "Lost/Churned Customers",
        "description": "Inactive customers for extended period",
        "business_meaning": "Churned customers - focus on reactivation",
        "rfm_pattern": "Very High Recency, Very Low Frequency, Very Low Monetary",
        "recommended_actions": [
            "Win-back campaigns",
            "Reactivation surveys",
            "Significant incentives",
            "Last-chance offers"
        ],
        "kpis": {
            "clv": "Very Low (near zero)",
            "retention_rate": "<20%",
            "churn_risk": "Very High (>80%)",
            "reactivation_rate": "15-25%",
            "marketing_roi": "Low"
        },
        "color": "#e74c3c",
        "icon": "💔"
    }
}

# ================== Module Imports ==================
plt = None
sns = None
imblearn_available = False
xgboost_available = False
lightgbm_available = False
catboost_available = False

# Try to import matplotlib and related modules
try:
    import matplotlib
    matplotlib.use('Agg')  # Use non-interactive backend
    import matplotlib.pyplot as plt
    import seaborn as sns
    print("Matplotlib and seaborn are available. Evaluation plots enabled.")
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    print("Matplotlib/seaborn not available. Evaluation plots disabled.")
    MATPLOTLIB_AVAILABLE = False

# Try to import imbalanced-learn for handling class imbalance
try:
    from imblearn.over_sampling import SMOTE, ADASYN, RandomOverSampler
    from imblearn.under_sampling import RandomUnderSampler
    from imblearn.pipeline import Pipeline as ImbPipeline
    imblearn_available = True
    print("Imbalanced-learn available. Class imbalance handling enabled.")
except ImportError:
    print("Imbalanced-learn not available. Using basic class imbalance handling.")
    imblearn_available = False

# Try to import advanced classifiers
try:
    from xgboost import XGBClassifier
    xgboost_available = True
    print("XGBoost available.")
except ImportError:
    print("XGBoost not available.")
    xgboost_available = False

try:
    from lightgbm import LGBMClassifier
    lightgbm_available = True
    print("LightGBM available.")
except ImportError:
    print("LightGBM not available.")
    lightgbm_available = False

try:
    from catboost import CatBoostClassifier
    catboost_available = True
    print("CatBoost available.")
except ImportError:
    print("CatBoost not available.")
    catboost_available = False

# ================== Config ==================
BASE_DIR = os.path.dirname(__file__)
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'uploads')
ART_DIR = os.path.join(BASE_DIR, "artifacts")
PLOT_FOLDER = os.path.join(BASE_DIR, "static")
ALLOWED_EXTENSIONS = {'csv'}
MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16MB

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(ART_DIR, exist_ok=True)
os.makedirs(PLOT_FOLDER, exist_ok=True)

app.config.update(
    UPLOAD_FOLDER=UPLOAD_FOLDER,
    MAX_CONTENT_LENGTH=MAX_CONTENT_LENGTH,
    JSON_SORT_KEYS=False
)

# ================== Globals ==================
model_pipe = None
kmeans = None
rfm = pd.DataFrame()
segment_names = {}
class_distribution = {}
class_imbalance_metrics = {}
pca_model = None
pca_features = None
churn_model = None
churn_scaler = None

def load_models():
    """Load all required models and data with error handling"""
    global model_pipe, kmeans, rfm, segment_names, class_distribution, class_imbalance_metrics, pca_model, pca_features, churn_model, churn_scaler
    
    try:
        # Try multiple possible model filenames
        model_files = ["hybrid_pipeline.pkl", "svm_hybrid_pipeline.pkl", "model_pipeline.pkl", "enhanced_pipeline.pkl", "simple_model.pkl"]
        model_loaded = False
        
        for model_file in model_files:
            try:
                model_pipe = joblib.load(os.path.join(ART_DIR, model_file))
                print(f"{model_file} loaded successfully")
                model_loaded = True
                break
            except FileNotFoundError:
                continue
        
        if not model_loaded:
            print("Warning: No model pipeline found in artifacts folder")
            model_pipe = None
    
    except Exception as e:
        print(f"Error loading model pipeline: {e}")
        model_pipe = None
    
    try:
        kmeans = joblib.load(os.path.join(ART_DIR, "kmeans_model.pkl"))
        print("KMeans model loaded successfully")
    except FileNotFoundError:
        print("Warning: KMeans model not found")
        kmeans = None
    except Exception as e:
        print(f"Error loading KMeans model: {e}")
        kmeans = None
    
    try:
        pca_model = joblib.load(os.path.join(ART_DIR, "pca_model.pkl"))
        print("PCA model loaded successfully")
    except FileNotFoundError:
        print("Warning: PCA model not found")
        pca_model = None
    except Exception as e:
        print(f"Error loading PCA model: {e}")
        pca_model = None
    
    # Load churn model
    try:
        churn_model = joblib.load(os.path.join(ART_DIR, "churn_model.pkl"))
        churn_scaler = joblib.load(os.path.join(ART_DIR, "churn_scaler.pkl"))
        print("Churn model loaded successfully")
    except FileNotFoundError:
        print("Warning: Churn model not found")
        churn_model = None
        churn_scaler = None
    except Exception as e:
        print(f"Error loading churn model (will recreate): {e}")
        churn_model = None
        churn_scaler = None
    
    try:
        rfm = pd.read_csv(os.path.join(ART_DIR, "rfm_features.csv"))
        # --- NEW: Winsorize extreme RFM values to cap at 95th percentile ---
        cols_to_cap = ['Recency', 'Frequency', 'Monetary']
        for col in cols_to_cap:
            if col in rfm.columns:
                upper_limit = rfm[col].quantile(0.95)
                rfm[col] = np.where(rfm[col] > upper_limit, upper_limit, rfm[col])
        # Convert CustomerID to string for consistent comparison
        rfm['CustomerID'] = rfm['CustomerID'].astype(str)
        print(f"RFM data loaded successfully with {len(rfm)} records")
        
        # Calculate class distribution if Segment column exists
        if 'Segment' in rfm.columns:
            class_distribution = rfm['Segment'].value_counts().to_dict()
            total = sum(class_distribution.values())
            class_distribution = {str(k): {"count": v, "percentage": round(v/total*100, 2)} 
                                 for k, v in class_distribution.items()}
            
            # Calculate class imbalance metrics
            counts = list(rfm['Segment'].value_counts().values)
            if counts:
                imbalance_ratio = max(counts) / min(counts) if min(counts) > 0 else float('inf')
                class_imbalance_metrics = {
                    "imbalance_ratio": round(imbalance_ratio, 2),
                    "majority_class_count": max(counts),
                    "minority_class_count": min(counts),
                    "total_classes": len(counts),
                    "imbalance_severity": "Severe" if imbalance_ratio > 10 else 
                                         "Moderate" if imbalance_ratio > 5 else 
                                         "Mild" if imbalance_ratio > 2 else "Balanced"
                }
                
    except FileNotFoundError:
        print("Warning: RFM features file not found")
        rfm = pd.DataFrame()
    except Exception as e:
        print(f"Error loading RFM data: {e}")
        rfm = pd.DataFrame()
    
    try:
        with open(os.path.join(ART_DIR, "segment_names.json"), "r", encoding="utf-8") as f:
            segment_names = json.load(f)
        print("Segment names loaded successfully")
    except FileNotFoundError:
        print("Warning: Segment names file not found")
        segment_names = {}
    except Exception as e:
        print(f"Error loading segment names: {e}")
        segment_names = {}
    
    # Apply PCA transformation if PCA model is available
    if pca_model is not None and not rfm.empty and 'Segment' in rfm.columns:
        try:
            X = rfm[['Recency', 'Frequency', 'Monetary']].values
            X_scaled = StandardScaler().fit_transform(X)
            pca_features = pca_model.transform(X_scaled)
            print(f"PCA transformation applied successfully. Shape: {pca_features.shape}")
            
            # Calculate explained variance
            explained_variance = np.sum(pca_model.explained_variance_ratio_)
            print(f"PCA explained variance: {explained_variance:.4f}")
        except Exception as e:
            print(f"Error applying PCA transformation: {e}")
            pca_features = None
    
    # Create churn model if it doesn't exist but we have data
    if churn_model is None and not rfm.empty and 'Segment' in rfm.columns:
        create_churn_model_from_rfm()
    
    # ================== NEW: Calculate consistent metrics on load ==================
    if not rfm.empty and 'Segment' in rfm.columns and model_pipe is not None:
        # Try to load existing metrics first
        existing_metrics = load_consistent_metrics()
        if existing_metrics is None:
            # Calculate new metrics if none exist
            calculate_consistent_metrics()

def add_churn_feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """Create derived features relevant for churn modelling."""
    if df.empty:
        return df

    df = df.copy()
    df['recency_score'] = 1 / (df['Recency'] + 1)
    df['frequency_score'] = df['Frequency'] / (df['Frequency'].mean() + 1e-9)
    df['monetary_score'] = df['Monetary'] / (df['Monetary'].mean() + 1e-9)
    df['engagement_index'] = df['Frequency'] * df['Monetary']
    df['monetary_per_purchase'] = df['Monetary'] / (df['Frequency'] + 1e-9)
    df['value_trend'] = df['monetary_score'] - df['frequency_score']
    df['recency_gap'] = df['Recency'] - df['Recency'].rolling(window=5, min_periods=1).mean().fillna(df['Recency'].mean())
    df['recency_gap'] = df['recency_gap'].fillna(df['recency_gap'].mean())
    return df

def add_advanced_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add spending velocity and ticket metrics to the dataset."""
    if df.empty:
        return df

    df = df.copy()
    df['Daily_Spend'] = df['Monetary'] / (df['Recency'] + 1)
    df['Purchase_Density'] = df['Frequency'] / (df['Recency'] + 1)
    df['Avg_Order_Value'] = df['Monetary'] / (df['Frequency'] + 1e-9)
    return df

def prepare_cleaned_data(df: pd.DataFrame) -> pd.DataFrame:
    """Cap extreme values for the base RFM columns before feature engineering."""
    if df.empty:
        return df

    df = df.copy()
    cols_to_fix = ['Recency', 'Frequency', 'Monetary']

    for col in cols_to_fix:
        if col in df.columns:
            upper_limit = df[col].quantile(0.95)
            df[col] = np.where(df[col] > upper_limit, upper_limit, df[col])

    return df


def add_advanced_feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """Generate log, interaction, and ratio features to enrich the RFM space."""
    if df.empty:
        return df

    df = df.copy()
    df[['Recency', 'Frequency', 'Monetary']] = df[['Recency', 'Frequency', 'Monetary']].clip(lower=0)
    df['Log_Monetary'] = np.log1p(df['Monetary'])
    df['Log_Frequency'] = np.log1p(df['Frequency'])
    df['Spending_Velocity'] = df['Monetary'] / (df['Recency'] + 1)
    df['Avg_Ticket_Size'] = df['Monetary'] / (df['Frequency'] + 1e-9)
    df['M_per_F'] = df['Monetary'] * df['Frequency']
    return df


ENHANCED_FEATURE_COLUMNS = [
    'Recency', 'Frequency', 'Monetary',
    'Log_Monetary', 'Log_Frequency',
    'Spending_Velocity', 'Avg_Ticket_Size', 'M_per_F',
    'Daily_Spend', 'Purchase_Density', 'Avg_Order_Value'
]


def transform_enhanced_features(X: np.ndarray) -> np.ndarray:
    """Create the engineered matrix used across pipelines."""
    if X is None:
        return np.empty((0, len(ENHANCED_FEATURE_COLUMNS)))

    arr = np.asarray(X)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)

    base = pd.DataFrame(arr, columns=['Recency', 'Frequency', 'Monetary'])
    base = prepare_cleaned_data(base)
    base = add_advanced_features(base)
    engineered = add_advanced_feature_engineering(base)

    missing = [col for col in ENHANCED_FEATURE_COLUMNS if col not in engineered.columns]
    if missing:
        for col in missing:
            engineered[col] = 0.0

    return engineered[ENHANCED_FEATURE_COLUMNS].fillna(0).values


def build_enhanced_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Build the feature matrix used by the enhanced pipelines."""
    if df.empty:
        return pd.DataFrame(columns=ENHANCED_FEATURE_COLUMNS)

    base = df[['Recency', 'Frequency', 'Monetary']].values
    transformed = transform_enhanced_features(base)
    return pd.DataFrame(transformed, columns=ENHANCED_FEATURE_COLUMNS)


def align_features_with_pipeline(features: pd.DataFrame, pipeline: Pipeline) -> np.ndarray:
    """Trim the feature matrix to match what the current pipeline expects."""
    if features.empty:
        return np.empty((0, 0))

    expected = None
    scaler = getattr(getattr(pipeline, 'named_steps', {}), 'scaler', None)
    if scaler is not None:
        expected = getattr(scaler, 'n_features_in_', None)
    if expected is None:
        expected = getattr(pipeline, 'n_features_in_', None)

    if expected is None or expected == features.shape[1]:
        return features.values

    if expected < features.shape[1]:
        return features.iloc[:, :expected].values

    # expected > columns available - pad with zeros
    padding = expected - features.shape[1]
    padding_arr = np.zeros((features.shape[0], padding))
    return np.hstack([features.values, padding_arr])


def enhance_model_v2() -> bool:
    """Advanced enhancement pipeline that combines engineered features with PCA + XGBoost."""
    global model_pipe, rfm, pca_model

    if rfm.empty or 'Segment' not in rfm.columns:
        print("⚠️ Cannot run enhanced pipeline: insufficient RFM data")
        return False

    try:
        print("🚀 Running enhancement version 2 with cleaned + engineered features...")

        features = build_enhanced_feature_matrix(rfm)

        if features.empty:
            print("⚠️ No feature columns available for enhanced pipeline")
            return False

        X = features.fillna(0).values
        y = rfm['Segment'].values

        n_components = max(2, min(3, X.shape[1]))
        classifier = None
        if xgboost_available:
            classifier = XGBClassifier(
                n_estimators=200,
                max_depth=5,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                objective='multi:softprob',
                use_label_encoder=False,
                eval_metric='mlogloss'
            )
        else:
            classifier = RandomForestClassifier(
                n_estimators=200,
                max_depth=6,
                class_weight='balanced',
                random_state=42
            )

        enhanced_pipeline = Pipeline([
            ('scaler', RobustScaler()),
            ('pca', PCA(n_components=n_components, random_state=42)),
            ('classifier', classifier)
        ])

        enhanced_pipeline.fit(X, y)
        model_pipe = enhanced_pipeline
        pca_model = enhanced_pipeline.named_steps['pca']

        os.makedirs(ART_DIR, exist_ok=True)
        joblib.dump(model_pipe, os.path.join(ART_DIR, "enhanced_pipeline.pkl"))
        joblib.dump(pca_model, os.path.join(ART_DIR, "pca_model.pkl"))

        calculate_consistent_metrics()
        print("✅ Enhancement v2 trained and saved successfully")
        return True

    except Exception as e:
        print(f"❌ Enhancement v2 failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def create_churn_model_from_rfm():
    """Create churn prediction model from RFM data"""
    global churn_model, churn_scaler, rfm
    
    try:
        print("Creating churn prediction model from RFM data...")
        
        # Define churn based on business rules: Recency > 90 days AND low engagement
        rfm['Churn_Risk'] = np.where(
            (rfm['Recency'] > 90) & (rfm['Frequency'] < 3), 
            1,  # High churn risk
            0   # Low churn risk
        )
        
        # Alternative: Use segment-based churn
        segment_churn_mapping = {
            0: 0.05,  # High-Value: 5% churn risk
            1: 0.15,  # Loyal: 15% churn risk
            2: 0.65,  # At-Risk: 65% churn risk
            3: 0.95   # Lost: 95% churn risk
        }
        
        if 'Segment' in rfm.columns:
            rfm['Segment_Churn_Probability'] = rfm['Segment'].map(segment_churn_mapping)
            rfm['Churn_Label'] = np.random.binomial(1, rfm['Segment_Churn_Probability'])
        
        # Prepare features for churn prediction
        X = rfm[['Recency', 'Frequency', 'Monetary']].values
        y = rfm['Churn_Label'] if 'Churn_Label' in rfm.columns else rfm['Churn_Risk']
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Create and train churn model
        churn_scaler = StandardScaler()
        X_train_scaled = churn_scaler.fit_transform(X_train)
        X_test_scaled = churn_scaler.transform(X_test)
        
        churn_model = RandomForestClassifier(
            n_estimators=100,
            max_depth=5,
            random_state=42,
            class_weight='balanced'
        )
        
        churn_model.fit(X_train_scaled, y_train)
        
        # Evaluate churn model
        y_pred = churn_model.predict(X_test_scaled)
        churn_accuracy = accuracy_score(y_test, y_pred)
        churn_f1 = f1_score(y_test, y_pred)
        
        print(f"Churn model created - Accuracy: {churn_accuracy:.4f}, F1: {churn_f1:.4f}")
        
        # Save churn model
        os.makedirs(ART_DIR, exist_ok=True)
        joblib.dump(churn_model, os.path.join(ART_DIR, "churn_model.pkl"))
        joblib.dump(churn_scaler, os.path.join(ART_DIR, "churn_scaler.pkl"))
        
        # Save churn data
        rfm.to_csv(os.path.join(ART_DIR, "rfm_features_with_churn.csv"), index=False)
        
        return True
        
    except Exception as e:
        print(f"Error creating churn model: {e}")
        import traceback
        traceback.print_exc()
        return False

# Load models on startup
load_models()

# Debug: Print available customer IDs
if not rfm.empty:
    print(f"Total customers: {len(rfm)}")
    if class_distribution:
        print("Class distribution:", class_distribution)
    if class_imbalance_metrics:
        print("Class imbalance metrics:", class_imbalance_metrics)

def predict_segment(r, f, m):
    """Predict customer segment from RFM values with business insights"""
    global model_pipe, churn_model, churn_scaler

    if model_pipe is None:
        # Create an enhanced model with PCA if no model is loaded
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.preprocessing import RobustScaler
        from sklearn.decomposition import PCA
        from sklearn.pipeline import Pipeline
        
        # Check if we have training data to create a model
        if not rfm.empty and 'Segment' in rfm.columns:
            print("Creating enhanced model with PCA...")
            X = rfm[['Recency', 'Frequency', 'Monetary']].values
            y = rfm['Segment'].values
            
            # Create an enhanced model with PCA
            enhanced_model = Pipeline([
                ('scaler', RobustScaler()),
                ('pca', PCA(n_components=2, random_state=42)),
                ('classifier', RandomForestClassifier(n_estimators=100, random_state=42))
            ])
            
            try:
                enhanced_model.fit(X, y)
                model_pipe = enhanced_model
                print("Enhanced model with PCA created successfully")
                
                # Save the model for future use
                os.makedirs(ART_DIR, exist_ok=True)
                joblib.dump(model_pipe, os.path.join(ART_DIR, "enhanced_pipeline.pkl"))
                print("Enhanced model saved to artifacts")
            except Exception as e:
                print(f"Error creating enhanced model: {e}")
                raise ValueError("No model loaded and cannot create enhanced model")
        else:
            raise ValueError("No model loaded and no training data available")
    
    # Prepare input for prediction
    X = np.array([[r, f, m]])
    
    try:
        # Try direct prediction first
        seg = int(model_pipe.predict(X)[0])
        
        # Try to get probabilities if available
        if hasattr(model_pipe, "predict_proba"):
            proba = model_pipe.predict_proba(X)[0].tolist()
        else:
            proba = None
            
    except Exception as e:
        print(f"Direct prediction failed: {e}, trying pipeline steps...")
        
        # If direct prediction fails, try to manually go through pipeline steps
        try:
            # Check if model has named steps (it's a pipeline)
            if hasattr(model_pipe, 'named_steps'):
                # Apply scaler if exists
                if 'scaler' in model_pipe.named_steps:
                    X_scaled = model_pipe.named_steps['scaler'].transform(X)
                else:
                    X_scaled = X
                
                # Apply PCA if exists
                if 'pca' in model_pipe.named_steps:
                    X_transformed = model_pipe.named_steps['pca'].transform(X_scaled)
                else:
                    X_transformed = X_scaled
                
                # Get the final estimator (could be named 'classifier' or something else)
                estimator = None
                for step_name, step in model_pipe.named_steps.items():
                    if hasattr(step, 'predict'):
                        estimator = step
                        break
                
                if estimator is None:
                    raise ValueError("No estimator found in pipeline")
                
                seg = int(estimator.predict(X_transformed)[0])
                
                if hasattr(estimator, "predict_proba"):
                    proba = estimator.predict_proba(X_transformed)[0].tolist()
                else:
                    proba = None
            else:
                # If it's not a pipeline, re-raise the original error
                raise e
                
        except Exception as inner_e:
            print(f"Pipeline step prediction also failed: {inner_e}")
            raise ValueError(f"Prediction failed: {inner_e}")
    
    # Get churn prediction if model exists
    churn_prediction = None
    churn_probability = None
    business_insights = {}
    
    if churn_model is not None and churn_scaler is not None:
        try:
            X_scaled = churn_scaler.transform(X)
            churn_prediction = int(churn_model.predict(X_scaled)[0])
            churn_probability = float(churn_model.predict_proba(X_scaled)[0][1])
        except Exception as e:
            print(f"Error in churn prediction: {e}")
    
    # Get business insights for the segment
    segment_str = str(seg)
    if segment_str in CLUSTER_INTERPRETATIONS:
        segment_info = CLUSTER_INTERPRETATIONS[segment_str]
        business_insights = {
            "segment_name": segment_info["name"],
            "description": segment_info["description"],
            "business_meaning": segment_info["business_meaning"],
            "recommended_actions": segment_info["recommended_actions"],
            "kpis": segment_info["kpis"],
            "churn_risk_percentage": segment_info["kpis"]["churn_risk"],
            "color": segment_info["color"],
            "icon": segment_info["icon"]
        }
    else:
        business_insights = {
            "segment_name": f"Segment-{seg}",
            "description": "Undefined customer segment",
            "business_meaning": "Requires further analysis",
            "recommended_actions": ["Conduct customer survey", "Analyze purchase patterns"],
            "kpis": {"clv": "Unknown", "retention_rate": "Unknown", "churn_risk": "Unknown"},
            "churn_risk_percentage": "Unknown",
            "color": "#95a5a6",
            "icon": "❓"
        }
    
    return seg, business_insights, proba, churn_prediction, churn_probability

def validate_rfm_values(r, f, m):
    errors = []
    if r < 0: errors.append("Recency cannot be negative")
    if f < 0: errors.append("Frequency cannot be negative")
    if m < 0: errors.append("Monetary cannot be negative")
    if r > 365: errors.append("Recency too high (outlier)")
    if f > 1000: errors.append("Frequency too high (outlier)")
    if m > 100000: errors.append("Monetary too high (outlier)")
    return errors

@lru_cache(maxsize=1)
def generate_evaluation_plots_cached():
    """Generate evaluation plots with caching"""
    return generate_evaluation_plots()

def plot_multiclass_roc(y_test, y_score, classes, save_path="static/roc_curve.png"):
    """Plot ROC curve for multi-class classification with AUC scores"""
    n_classes = len(classes)
    fpr = dict()
    tpr = dict()
    roc_auc = dict()
    
    # Calculate ROC curve and ROC area for each class
    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_test[:, i], y_score[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])
    
    # Compute macro-average ROC curve and ROC area
    all_fpr = np.unique(np.concatenate([fpr[i] for i in range(n_classes)]))
    mean_tpr = np.zeros_like(all_fpr)
    for i in range(n_classes):
        mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])
    mean_tpr /= n_classes
    
    fpr["macro"] = all_fpr
    tpr["macro"] = mean_tpr
    roc_auc["macro"] = auc(fpr["macro"], tpr["macro"])
    
    # Plot all ROC curves
    plt.figure(figsize=(10, 8))
    
    # Plot individual classes
    for i in range(n_classes):
        plt.plot(fpr[i], tpr[i], lw=2, 
                label=f'Class {classes[i]} (AUC = {roc_auc[i]:.2f})')
    
    # Plot macro-average
    plt.plot(fpr["macro"], tpr["macro"],
             label=f'Macro-average (AUC = {roc_auc["macro"]:.2f})',
             color='navy', linestyle=':', linewidth=4)
    
    plt.plot([0, 1], [0, 1], 'k--', lw=2)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve - Multi-class Classification')
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.savefig(save_path)
    plt.close()
    
    return roc_auc["macro"]

def enhance_model_with_pca():
    """Enhance the model using PCA for dimensionality reduction"""
    global model_pipe, rfm, pca_model
    
    if rfm.empty or 'Segment' not in rfm.columns:
        print("No data available for model enhancement")
        return False
    
    if enhance_model_v2():
        return True

    try:
        print("Enhancing model with PCA and advanced algorithms...")
        
        # Prepare data
        X = rfm[['Recency', 'Frequency', 'Monetary']].values
        y = rfm['Segment'].values
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Create enhanced pipeline with PCA
        enhanced_pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('pca', PCA(n_components=2, random_state=42)),
            ('classifier', XGBClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                random_state=42,
                use_label_encoder=False,
                eval_metric='mlogloss'
            ))
        ])
        
        # Train the model
        enhanced_pipeline.fit(X_train, y_train)
        
        # Evaluate the model
        y_pred = enhanced_pipeline.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"Enhanced model accuracy: {accuracy:.4f}")
        
        if accuracy > 0.85:
            # Save the enhanced model
            model_pipe = enhanced_pipeline
            pca_model = enhanced_pipeline.named_steps['pca']
            
            os.makedirs(ART_DIR, exist_ok=True)
            joblib.dump(model_pipe, os.path.join(ART_DIR, "enhanced_pipeline.pkl"))
            joblib.dump(pca_model, os.path.join(ART_DIR, "pca_model.pkl"))
            
            print("Enhanced model with PCA saved successfully")
            
            # ================== NEW: Save consistent metrics after enhancement ==================
            calculate_consistent_metrics()
            
            return True
        else:
            print("Enhanced model accuracy is below 85%, trying alternative approach...")
            
            # Try a different approach with feature engineering
            from sklearn.ensemble import StackingClassifier
            
            # Create base models
            base_models = [
                ('rf', RandomForestClassifier(n_estimators=100, random_state=42)),
                ('xgb', XGBClassifier(random_state=42, use_label_encoder=False, eval_metric='mlogloss')),
                ('svm', SVC(probability=True, random_state=42))
            ]
            
            # Create stacking ensemble
            stacking_pipeline = Pipeline([
                ('scaler', StandardScaler()),
                ('pca', PCA(n_components=2, random_state=42)),
                ('classifier', StackingClassifier(
                    estimators=base_models,
                    final_estimator=LogisticRegression(),
                    cv=5
                ))
            ])
            
            # Train the stacking model
            stacking_pipeline.fit(X_train, y_train)
            
            # Evaluate the stacking model
            y_pred = stacking_pipeline.predict(X_test)
            
            accuracy = accuracy_score(y_test, y_pred)
            
            print(f"Stacking model accuracy: {accuracy:.4f}")
            
            if accuracy > 0.85:
                model_pipe = stacking_pipeline
                pca_model = stacking_pipeline.named_steps['pca']
                
                joblib.dump(model_pipe, os.path.join(ART_DIR, "enhanced_pipeline.pkl"))
                joblib.dump(pca_model, os.path.join(ART_DIR, "pca_model.pkl"))
                
                print("Stacking model with PCA saved successfully")
                
                # ================== NEW: Save consistent metrics after enhancement ==================
                calculate_consistent_metrics()
                
                return True
            else:
                print("Could not achieve 85% accuracy with current data")
                return False
                
    except Exception as e:
        print(f"Error enhancing model: {e}")
        import traceback
        traceback.print_exc()
        return False

def generate_evaluation_plots():
    """Generate evaluation plots for the model with accuracy displayed"""
    try:
        os.makedirs("static", exist_ok=True)
        print("Generating evaluation plots with accuracy metrics...")

        # Use TRUE labels + proper split
        X = rfm[['Recency', 'Frequency', 'Monetary']].values
        y = rfm['Segment'].values
        
        # Split the data - ALWAYS use same split for consistency
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        # Make predictions
        y_pred = model_pipe.predict(X_test)
        
        # Calculate accuracy
        accuracy = accuracy_score(y_test, y_pred)
        print(f"✅ Model Accuracy: {accuracy:.4f}")

        # ================== NEW: Save consistent metrics when generating plots ==================
        metrics = calculate_consistent_metrics()
        if metrics:
            accuracy = metrics['accuracy']
            print(f"✅ Using consistent accuracy: {accuracy:.4f}")

        # If accuracy is low, try to enhance the model
        if accuracy < 0.85:
            print("⚠️ Accuracy below 85%, attempting to enhance model...")
            if enhance_model_with_pca():
                # Retry prediction with enhanced model
                y_pred = model_pipe.predict(X_test)
                accuracy = accuracy_score(y_test, y_pred)
                print(f"✅ Enhanced Model Accuracy: {accuracy:.4f}")

        # === 1. Confusion Matrix with Accuracy ===
        plt.figure(figsize=(8, 6))
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title(f'Confusion Matrix\nAccuracy: {accuracy:.4f}')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig("static/confusion_matrix.png")
        plt.close()

        # === 2. ROC Curve ===
        if hasattr(model_pipe, "predict_proba"):
            y_score = model_pipe.predict_proba(X_test)
            classes = sorted(np.unique(y_test))
            
            # Binarize the output for multi-class ROC
            y_test_bin = label_binarize(y_test, classes=classes)
            
            # Plot ROC curve
            macro_auc = plot_multiclass_roc(y_test_bin, y_score, classes, "static/roc_curve.png")
            print(f"✅ Macro-average AUC: {macro_auc:.4f}")
        else:
            # Create placeholder if predict_proba not available
            plt.figure(figsize=(8, 6))
            plt.text(0.5, 0.5, "ROC Curve not available\n(predict_proba method missing)", 
                    ha='center', va='center', fontsize=12)
            plt.title("ROC Curve - Not Available")
            plt.axis('off')
            plt.savefig("static/roc_curve.png")
            plt.close()

        # === 3. Feature Distributions ===
        plt.figure(figsize=(12, 8))
        for i, feature in enumerate(['Recency', 'Frequency', 'Monetary']):
            plt.subplot(3, 1, i+1)
            sns.histplot(rfm[feature], kde=True, bins=30, color=f'C{i}')
            plt.title(f"{feature} Distribution")
        plt.tight_layout()
        plt.savefig("static/feature_distributions.png")
        plt.close()

        # === 4. Actual vs Predicted ===
        plt.figure(figsize=(8, 6))
        plt.scatter(y_test, y_pred, alpha=0.6, c='orange', edgecolor='k')
        plt.plot([min(y_test), max(y_test)], [min(y_test), max(y_test)], 'r--', lw=2)
        plt.xlabel('Actual Labels')
        plt.ylabel('Predicted Labels')
        plt.title(f'Actual vs Predicted Labels\nAccuracy: {accuracy:.4f}')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig("static/actual_vs_predicted.png")
        plt.close()

        # === 5. Classification Report ===
        report = classification_report(y_test, y_pred, output_dict=True)
        report_df = pd.DataFrame(report).transpose()
        report_df.to_csv("static/classification_report.csv", index=True)
        
        # Visual classification report
        plt.figure(figsize=(12, 8))
        metrics_df = report_df.drop(['accuracy', 'macro avg', 'weighted avg'], errors='ignore')
        metrics_df[['precision', 'recall', 'f1-score']].plot(kind='bar')
        plt.title(f'Classification Report Metrics by Segment\nOverall Accuracy: {accuracy:.4f}')
        plt.xticks(rotation=45)
        plt.legend(loc='best')
        plt.tight_layout()
        plt.savefig("static/classification_report.png")
        plt.close()

        # === 6. Class Distribution ===
        if class_distribution:
            plt.figure(figsize=(12, 5))
            
            # Bar chart
            plt.subplot(1, 2, 1)
            classes = list(class_distribution.keys())
            counts = [class_distribution[cls]['count'] for cls in classes]
            plt.bar(classes, counts, color='skyblue', alpha=0.7)
            plt.xlabel('Customer Segments')
            plt.ylabel('Number of Customers')
            plt.title('Class Distribution')
            
            # Add count labels
            for i, count in enumerate(counts):
                plt.text(i, count + max(counts)*0.01, f'{count}', 
                        ha='center', va='bottom', fontweight='bold')
            
            # Pie chart
            plt.subplot(1, 2, 2)
            colors = plt.cm.Set3(np.linspace(0, 1, len(classes)))
            wedges, texts, autotexts = plt.pie(counts, labels=classes, autopct='%1.1f%%',
                                              colors=colors, startangle=90)
            plt.title('Segment Distribution')
            
            plt.tight_layout()
            plt.savefig("static/class_distribution.png")
            plt.close()

        # === 7. PCA Visualization ===
        if pca_features is not None:
            plt.figure(figsize=(10, 8))
            scatter = plt.scatter(pca_features[:, 0], pca_features[:, 1], c=y, cmap='viridis', alpha=0.7)
            plt.colorbar(scatter, label='Segment')
            plt.xlabel('First Principal Component')
            plt.ylabel('Second Principal Component')
            plt.title('PCA Visualization of Customer Segments')
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig("static/pca_visualization.png")
            plt.close()

        print("✅ All evaluation plots generated successfully with accuracy metrics")
        return True

    except Exception as e:
        print(f"❌ Error generating evaluation plots: {e}")
        import traceback
        traceback.print_exc()
        return False

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def process_uploaded_dataset(filepath):
    """Process the uploaded customer dataset with business interpretations - FIXED VERSION"""
    global rfm, kmeans, model_pipe, pca_model, pca_features

    try:
        print(f"Processing dataset: {filepath}")
        
        df = pd.read_csv(filepath)
        print(f"Dataset loaded with {len(df)} rows and {len(df.columns)} columns")
        
        # Show available columns for debugging
        print(f"Available columns: {list(df.columns)}")
        
        # Check for required columns (case-insensitive)
        required_columns_lower = ['cust_id', 'balance', 'purchases', 'payments', 'purchases_frequency', 'balance_frequency']
        
        # Create a mapping of lower case column names to actual column names
        column_map = {}
        for col in df.columns:
            column_map[col.lower()] = col
        
        missing_columns = []
        for req_col in required_columns_lower:
            if req_col not in column_map:
                missing_columns.append(req_col)
        
        if missing_columns:
            raise ValueError(f"Missing required columns: {', '.join(missing_columns)}")

        # Use the correct column names from the mapping
        df['Monetary'] = df[column_map['balance']].astype(float)
        df['Frequency'] = df[column_map['purchases_frequency']].astype(float) * 100
        df['Recency'] = (1 - df[column_map['balance_frequency']].astype(float)) * 100
        df['CustomerID'] = df[column_map['cust_id']].astype(str)

        # Handle any infinite or NaN values
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        df.dropna(subset=['Recency', 'Frequency', 'Monetary'], inplace=True)

        # Standardize RFM
        scaler = StandardScaler()
        rfm_scaled = scaler.fit_transform(df[['Recency', 'Frequency', 'Monetary']])

        # KMeans segmentation
        kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
        df['Segment'] = kmeans.fit_predict(rfm_scaled)

        # Add business interpretations
        df['Segment_Name'] = df['Segment'].map(
            lambda x: CLUSTER_INTERPRETATIONS.get(str(x), {}).get('name', f'Segment-{x}')
        )
        df['Business_Meaning'] = df['Segment'].map(
            lambda x: CLUSTER_INTERPRETATIONS.get(str(x), {}).get('business_meaning', 'Undefined')
        )

        # Create RFM dataframe
        rfm_data = df[['CustomerID', 'Recency', 'Frequency', 'Monetary', 'Segment', 'Segment_Name', 'Business_Meaning']].copy()
        
        # Save to artifacts
        os.makedirs(ART_DIR, exist_ok=True)
        rfm_data.to_csv(os.path.join(ART_DIR, "rfm_features.csv"), index=False)
        joblib.dump(kmeans, os.path.join(ART_DIR, "kmeans_model.pkl"))

        # Update global RFM
        rfm = rfm_data.copy()
        
        print(f"✅ RFM data created with {len(rfm)} customers")
        print(f"Segment distribution: {rfm['Segment'].value_counts().to_dict()}")

        # Train a simple model (without PCA for now to avoid issues)
        X = rfm[['Recency', 'Frequency', 'Monetary']].values
        y = rfm['Segment'].values
        
        # Use a simple RandomForest without PCA for demo
        model_pipe = Pipeline([
            ('scaler', StandardScaler()),
            ('classifier', RandomForestClassifier(n_estimators=100, random_state=42))
        ])
        
        # Fit the model
        model_pipe.fit(X, y)
        
        # Save model
        joblib.dump(model_pipe, os.path.join(ART_DIR, "simple_model.pkl"))
        
        # Create PCA separately if needed
        try:
            pca = PCA(n_components=2, random_state=42)
            X_scaled = StandardScaler().fit_transform(X)
            pca_features = pca.fit_transform(X_scaled)
            pca_model = pca
            joblib.dump(pca_model, os.path.join(ART_DIR, "pca_model.pkl"))
            print("✅ PCA model created successfully")
        except Exception as e:
            print(f"⚠️ PCA creation skipped: {e}")
            pca_model = None
            pca_features = None

        # Create churn model
        create_churn_model_from_rfm()

        # ================== NEW: Calculate consistent metrics after processing dataset ==================
        calculate_consistent_metrics()

        print("✅ Dataset processed successfully!")
        return True

    except Exception as e:
        print(f"❌ Error processing dataset: {e}")
        import traceback
        traceback.print_exc()
        return False

# Database setup
def init_db():
    """Initialize the SQLite database"""
    conn = sqlite3.connect('users.db')
    c = conn.cursor()
    
    # Create users table
    c.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            email TEXT,
            is_admin INTEGER DEFAULT 0,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    # Create admin user if not exists
    admin_password_hash = generate_password_hash('admin123')
    c.execute('''
        INSERT OR IGNORE INTO users (username, password_hash, email, is_admin) 
        VALUES (?, ?, ?, ?)
    ''', ('admin', admin_password_hash, 'admin@example.com', 1))
    
    conn.commit()
    conn.close()

# Initialize database
init_db()

@contextmanager
def get_db_connection():
    """Get a database connection with context manager"""
    conn = sqlite3.connect('users.db')
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()

# Admin required decorator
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

# ================== NEW: API Endpoint for Consistent Metrics ==================
@app.route("/api/consistent_metrics", methods=["GET"])
def get_consistent_metrics():
    """Get consistent evaluation metrics"""
    try:
        metrics = load_consistent_metrics()
        if metrics is None:
            # Calculate metrics if not exist
            metrics = calculate_consistent_metrics()
        
        if metrics is None:
            return jsonify({"error": "Unable to calculate metrics"}), 500
        
        return jsonify({
            "success": True,
            "metrics": metrics
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

@app.route("/api/update_metrics", methods=["POST"])
def update_metrics():
    """Force update of consistent metrics"""
    try:
        metrics = calculate_consistent_metrics()
        if metrics:
            return jsonify({
                "success": True,
                "message": "Metrics updated successfully",
                "accuracy": f"{metrics['accuracy']*100:.2f}%",
                "metrics": metrics
            })
        else:
            return jsonify({"success": False, "error": "Failed to calculate metrics"}), 500
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

# Routes
@app.route("/")
def index():
    """Main page with customer segmentation interface"""
    if rfm.empty:
        return render_template("error.html", 
                             message="Customer data not loaded. Please contact administrator.")
    
    ids = rfm['CustomerID'].tolist()[:250] if not rfm.empty else []
    return render_template("index.html", sample_ids=ids, 
                          class_imbalance=class_imbalance_metrics,
                          imblearn_available=imblearn_available,
                          xgboost_available=xgboost_available,
                          lightgbm_available=lightgbm_available,
                          catboost_available=catboost_available,
                          current_user=current_user,
                          cluster_interpretations=CLUSTER_INTERPRETATIONS)



@app.route("/predict_by_customer", methods=["POST"])
def by_customer():
    """Predict segment for a specific customer ID with business insights"""
    global model_pipe, rfm, segment_names
    
    try:
        if model_pipe is None or rfm.empty:
            return jsonify({"ok": False, "error": "Models not loaded"}), 503
            
        cid = request.form.get("customer_id", "").strip()
        print(f"🔍 Looking for customer ID: '{cid}'")

        row = rfm[rfm['CustomerID'] == cid]

        if row.empty:
            print(f"❌ Customer ID '{cid}' not found in database")
            return jsonify({"ok": False, "error": f"CustomerID '{cid}' not found"}), 404

        r, f, m = float(row['Recency'].iloc[0]), float(row['Frequency'].iloc[0]), float(row['Monetary'].iloc[0])
        seg, business_insights, proba, churn_pred, churn_prob = predict_segment(r, f, m)
        
        actual_segment = None
        actual_segment_name = None
        if 'Segment' in row.columns:
            actual_segment = int(row['Segment'].iloc[0])
            actual_segment_name = CLUSTER_INTERPRETATIONS.get(str(actual_segment), {}).get('name', f"Segment-{actual_segment}")

        response = {
            "ok": True,
            "segment": seg,
            "segment_name": business_insights["segment_name"],
            "rfm": [r, f, m],
            "proba": proba,
            "customer_id": cid,
            "actual_segment": actual_segment,
            "actual_segment_name": actual_segment_name,
            "match": actual_segment is not None and seg == actual_segment,
            "business_insights": business_insights,
            "churn_prediction": churn_pred,
            "churn_probability": churn_prob,
            "accuracy_note": "This accuracy represents how consistently the model reproduces K-Means cluster assignments, not customer behavior prediction accuracy."
        }

        return jsonify(response)

    except Exception as e:
        print(f"❌ Error in by_customer: {e}")
        return jsonify({"ok": False, "error": str(e)}), 500

@app.route("/predict_manual", methods=["POST"])
def manual():
    """Predict segment from manual RFM input with business insights"""
    global model_pipe
    
    try:
        if model_pipe is None:
            return jsonify({"ok": False, "error": "Model not loaded"}), 503
            
        r_str = request.form.get("recency")
        f_str = request.form.get("frequency")
        m_str = request.form.get("monetary")

        if r_str is None or f_str is None or m_str is None:
            return jsonify({"ok": False, "error": "Missing input values"}), 400

        try:
            r = float(r_str) if r_str is not None else 0.0
            f = float(f_str) if f_str is not None else 0.0
            m = float(m_str) if m_str is not None else 0.0
        except (ValueError, TypeError) as e:
            return jsonify({"ok": False, "error": f"Invalid numeric inputs: {e}"}), 400
            
        validation_errors = validate_rfm_values(r, f, m)
        if validation_errors:
            return jsonify({"ok": False, "error": "; ".join(validation_errors)}), 400

        seg, business_insights, proba, churn_pred, churn_prob = predict_segment(r, f, m)
        return jsonify({
            "ok": True,
            "segment": seg,
            "segment_name": business_insights["segment_name"],
            "rfm": [r, f, m],
            "proba": proba,
            "business_insights": business_insights,
            "churn_prediction": churn_pred,
            "churn_probability": churn_prob
        })

    except Exception as e:
        print(f"❌ Error in manual prediction: {e}")
        return jsonify({"ok": False, "error": str(e)}), 500

@app.route("/evaluation")
def evaluation():
    """Model evaluation page with performance metrics"""
    if model_pipe is None or kmeans is None or rfm.empty:
        return render_template("error.html", 
                             message="Models not loaded. Evaluation unavailable.")
    
    plots_generated = generate_evaluation_plots_cached() if MATPLOTLIB_AVAILABLE else False

    # ================== UPDATED: Use consistent metrics ==================
    # Load pre-calculated consistent metrics
    metrics = load_consistent_metrics()
    
    if metrics:
        # Use saved metrics for consistency
        accuracy = metrics.get('accuracy')
        precision = metrics.get('precision')
        recall = metrics.get('recall')
        f1_score_val = metrics.get('f1_score')
        auc_score = metrics.get('auc_score')
        total_customers = metrics.get('total_customers', len(rfm) if not rfm.empty else 0)
    else:
        # Fallback to calculation if no saved metrics
        accuracy = None
        if not rfm.empty and 'Segment' in rfm.columns:
            X = rfm[['Recency', 'Frequency', 'Monetary']].values
            y = rfm['Segment'].values
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
            y_pred = model_pipe.predict(X_test)
            accuracy = accuracy_score(y_test, y_pred)
        
        precision = None
        recall = None
        f1_score_val = None
        auc_score = None
        total_customers = len(rfm) if not rfm.empty else 0

    plots_exist = {
        "confusion_matrix": os.path.exists("static/confusion_matrix.png"),
        "roc_curve": os.path.exists("static/roc_curve.png"),
        "feature_distributions": os.path.exists("static/feature_distributions.png"),
        "actual_vs_predicted": os.path.exists("static/actual_vs_predicted.png"),
        "classification_report": os.path.exists("static/classification_report.png"),
        "class_distribution": os.path.exists("static/class_distribution.png"),
        "pca_visualization": os.path.exists("static/pca_visualization.png")
    }

    # Add rfm_count to template context
    rfm_count = len(rfm) if not rfm.empty else 0
    
    # Calculate PCA explained variance if available
    pca_explained_variance = None
    if pca_model is not None:
        pca_explained_variance = np.sum(pca_model.explained_variance_ratio_)

    return render_template("evaluation.html",
                         plots_exist=plots_exist,
                         matplotlib_available=MATPLOTLIB_AVAILABLE,
                         plots_generated=plots_generated,
                         class_distribution=class_distribution,
                         class_imbalance_metrics=class_imbalance_metrics,
                         accuracy=accuracy,
                         precision=precision,
                         recall=recall,
                         f1_score=f1_score_val,
                         auc_score=auc_score,
                         rfm_count=rfm_count,
                         total_customers=total_customers,
                         pca_explained_variance=pca_explained_variance,
                         imblearn_available=imblearn_available,
                         xgboost_available=xgboost_available,
                         lightgbm_available=lightgbm_available,
                         catboost_available=catboost_available,
                         cluster_interpretations=CLUSTER_INTERPRETATIONS,
                         current_user=current_user)

@app.route("/health")
def health_check():
    """Health check endpoint for monitoring"""
    models_loaded = model_pipe is not None and kmeans is not None and not rfm.empty
    
    # ================== UPDATED: Use consistent metrics ==================
    metrics = load_consistent_metrics()
    
    return jsonify({
        "status": "healthy" if models_loaded else "degraded",
        "models_loaded": models_loaded,
        "accuracy": metrics.get('accuracy') if metrics else None,
        "precision": metrics.get('precision') if metrics else None,
        "recall": metrics.get('recall') if metrics else None,
        "f1_score": metrics.get('f1_score') if metrics else None,
        "customers_loaded": metrics.get('total_customers') if metrics else len(rfm),
        "class_imbalance_ratio": class_imbalance_metrics.get("imbalance_ratio", "N/A"),
        "imbalance_severity": class_imbalance_metrics.get("imbalance_severity", "Unknown"),
        "churn_model_loaded": churn_model is not None,
        "timestamp": datetime.now().isoformat()
    })

@app.route("/reload", methods=["POST"])
def reload_models():
    """Reload models from disk"""
    try:
        load_models()
        models_loaded = model_pipe is not None and kmeans is not None and not rfm.empty
        
        # ================== UPDATED: Use consistent metrics ==================
        metrics = load_consistent_metrics()
        
        return jsonify({
            "success": True,
            "message": "Models reloaded successfully",
            "models_loaded": models_loaded,
            "accuracy": metrics.get('accuracy') if metrics else None,
            "precision": metrics.get('precision') if metrics else None,
            "recall": metrics.get('recall') if metrics else None,
            "class_distribution": class_distribution,
            "class_imbalance_ratio": class_imbalance_metrics.get("imbalance_ratio", "N/A"),
            "churn_model_loaded": churn_model is not None
        })
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

@app.route("/enhance_model", methods=["POST"])
def enhance_model():
    """Endpoint to manually trigger model enhancement"""
    try:
        success = enhance_model_with_pca()
        if success:
            # ================== NEW: Load updated metrics ==================
            metrics = load_consistent_metrics()
            
            return jsonify({
                "success": True,
                "message": "Model enhanced successfully with PCA",
                "accuracy": f"{metrics.get('accuracy', 0)*100:.2f}%" if metrics else "Unknown"
            })
        else:
            return jsonify({
                "success": False,
                "message": "Could not enhance model to achieve 85% accuracy"
            }), 400
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

@app.route("/upload-dataset", methods=['GET', 'POST'])
def upload_dataset():
    """Route for uploading customer datasets or importing from databases"""
    if request.method == 'POST':
        # Check if this is a database import request
        db_type = request.form.get('db_type')
        
        if db_type:  # Database import
            return handle_database_import()
        
        # Original CSV file upload logic
        if 'dataset' not in request.files:
            return render_template('upload.html', error="No file selected")
        
        file = request.files['dataset']
        
        if file.filename == '':
            return render_template('upload.html', error="No file selected")
        
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            
            try:
                process_uploaded_dataset(filepath)
                load_models()
                return redirect(url_for('index'))
                
            except Exception as e:
                return render_template('upload.html', error=f"Error processing file: {str(e)}")
        else:
            return render_template('upload.html', error="Invalid file type. Only CSV files are allowed.")
    
    return render_template('upload.html', current_user=current_user)

@app.route("/upload-sql", methods=['POST'])
def upload_sql():
    """AJAX route for database import that returns JSON responses"""
    try:
        db_type = request.form.get('db_type')
        table_name = request.form.get('table_name', '').strip()
        
        if not db_type:
            return jsonify({"success": False, "error": "Database type not specified"}), 400
        
        if not table_name:
            return jsonify({"success": False, "error": "Table name not specified"}), 400
        
        if db_type == 'sqlite':
            return handle_sqlite_import_ajax(table_name)
        else:
            return jsonify({"success": False, "error": f"Database type '{db_type}' not supported yet"}), 400
            
    except Exception as e:
        print(f"Database import error: {e}")
        return jsonify({"success": False, "error": f"Database import failed: {str(e)}"}), 500

def handle_database_import():
    """Handle database import requests"""
    try:
        db_type = request.form.get('db_type')
        table_name = request.form.get('table_name', '').strip()
        
        if not db_type:
            return render_template('upload.html', error="Database type not specified")
        
        if not table_name:
            return render_template('upload.html', error="Table name not specified")
        
        if db_type == 'sqlite':
            if 'sqlite_file' not in request.files:
                return render_template('upload.html', error="No SQLite file provided")
            
            sqlite_file = request.files['sqlite_file']
            if sqlite_file.filename == '':
                return render_template('upload.html', error="No SQLite file selected")
            
            # Save the uploaded SQLite file temporarily
            temp_db_path = os.path.join(app.config['UPLOAD_FOLDER'], 'temp_import_' + sqlite_file.filename)
            sqlite_file.save(temp_db_path)
            
            try:
                # Connect to the SQLite database
                conn = sqlite3.connect(temp_db_path)
                cursor = conn.cursor()
                
                # Check if table exists
                cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name=?", (table_name,))
                if not cursor.fetchone():
                    conn.close()
                    os.remove(temp_db_path)
                    return render_template('upload.html', error=f"Table '{table_name}' not found in database")
                
                # Read the table data
                df = pd.read_sql_query(f"SELECT * FROM {table_name}", conn)
                conn.close()
                
                # Clean up temp file
                os.remove(temp_db_path)
                
                if df.empty:
                    return render_template('upload.html', error=f"Table '{table_name}' is empty")
                
                print(f"✅ Imported {len(df)} rows from SQLite table '{table_name}'")
                
                # Convert to CSV format and process
                csv_filename = f"sqlite_import_{table_name}_{int(time.time())}.csv"
                csv_path = os.path.join(app.config['UPLOAD_FOLDER'], csv_filename)
                df.to_csv(csv_path, index=False)
                
                # Process the CSV file
                process_uploaded_dataset(csv_path)
                load_models()
                
                return redirect(url_for('index'))
                
            except Exception as e:
                if os.path.exists(temp_db_path):
                    os.remove(temp_db_path)
                return render_template('upload.html', error=f"Failed to import from SQLite: {str(e)}")
        else:
            return render_template('upload.html', error=f"Database type '{db_type}' not supported yet")
            
    except Exception as e:
        print(f"Database import error: {e}")
        return render_template('upload.html', error=f"Database import failed: {str(e)}")

def handle_sqlite_import_ajax(table_name):
    """Handle SQLite database import for AJAX requests (returns JSON)"""
    try:
        if 'sqlite_file' not in request.files:
            return jsonify({"success": False, "error": "No SQLite file provided"}), 400
        
        sqlite_file = request.files['sqlite_file']
        if sqlite_file.filename == '':
            return jsonify({"success": False, "error": "No SQLite file selected"}), 400
        
        # Validate file extension
        valid_extensions = ['.db', '.sqlite', '.sqlite3']
        file_name = sqlite_file.filename.lower()
        if not any(file_name.endswith(ext) for ext in valid_extensions):
            return jsonify({"success": False, "error": "Invalid file type. Please upload a SQLite database file (.db, .sqlite, .sqlite3)"}), 400
        
        # Save the uploaded SQLite file temporarily
        temp_db_path = os.path.join(app.config['UPLOAD_FOLDER'], 'temp_import_' + sqlite_file.filename)
        sqlite_file.save(temp_db_path)
        
        try:
            # Connect to the SQLite database
            conn = sqlite3.connect(temp_db_path)
            cursor = conn.cursor()
            
            # Check if table exists
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name=?", (table_name,))
            if not cursor.fetchone():
                conn.close()
                os.remove(temp_db_path)
                return jsonify({"success": False, "error": f"Table '{table_name}' not found in database"}), 400
            
            # Read the table data
            df = pd.read_sql_query(f"SELECT * FROM {table_name}", conn)
            conn.close()
            
            # Clean up temp file
            os.remove(temp_db_path)
            
            if df.empty:
                return jsonify({"success": False, "error": f"Table '{table_name}' is empty"}), 400
            
            print(f"✅ Imported {len(df)} rows from SQLite table '{table_name}'")
            print(f"Columns: {list(df.columns)}")
            
            # Validate required columns for RFM analysis (case-insensitive)
            required_columns_lower = ['cust_id', 'balance', 'purchases', 'payments', 'purchases_frequency', 'balance_frequency']
            
            # Create a mapping of lower case column names to actual column names
            column_map = {}
            for col in df.columns:
                column_map[col.lower()] = col
            
            missing_columns = []
            for req_col in required_columns_lower:
                if req_col not in column_map:
                    missing_columns.append(req_col)
            
            if missing_columns:
                return jsonify({
                    "success": False, 
                    "error": f"Table '{table_name}' is missing required columns for RFM analysis: {', '.join(missing_columns)}. Required columns: CUST_ID, BALANCE, PURCHASES, PAYMENTS, PURCHASES_FREQUENCY, BALANCE_FREQUENCY"
                }), 400
            
            # Convert to CSV format and process like a regular upload
            csv_filename = f"sqlite_import_{table_name}_{int(time.time())}.csv"
            csv_path = os.path.join(app.config['UPLOAD_FOLDER'], csv_filename)
            df.to_csv(csv_path, index=False)
            
            # Process the CSV file
            process_uploaded_dataset(csv_path)
            load_models()
            
            return jsonify({
                "success": True, 
                "message": f"Successfully imported {len(df)} rows from table '{table_name}'",
                "note": "Data processed and models retrained"
            })
            
        except Exception as e:
            # Clean up temp file on error
            if os.path.exists(temp_db_path):
                os.remove(temp_db_path)
            raise e
            
    except Exception as e:
        print(f"SQLite import error: {e}")
        return jsonify({"success": False, "error": f"Failed to import from SQLite: {str(e)}"}), 500

@app.route("/generate_plots", methods=["POST"])
def generate_plots():
    try:
        generate_evaluation_plots()
        return jsonify({"status": "success", "message": "Plots regenerated"})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route('/distribution_plot', methods=['GET'])
def distribution_plot():
    if rfm is None:
        return jsonify({"error": "RFM data not available"}), 500
    
    plt.figure(figsize=(12, 8))
    fig, axes = plt.subplots(3, 1, figsize=(12, 8))

    for ax, col in zip(axes, ['Recency', 'Frequency', 'Monetary']):
        sns.histplot(rfm[col], kde=True, ax=ax)
        ax.set_title(f'Distribution of {col}')

    plt.tight_layout()
    plot_path = os.path.join(PLOT_FOLDER, 'distribution.png')
    plt.savefig(plot_path)
    plt.close(fig)
    return send_from_directory(PLOT_FOLDER, 'distribution.png')

@app.route('/static/<path:filename>')
def serve_static(filename):
    return send_from_directory('static', filename)

# Add the missing README.html route - support multiple endpoints
@app.route("/readme")
@app.route("/README")
@app.route("/README.html")
@app.route("/documentation")
def readme():
    """Documentation page"""
    return render_template("README.html", current_user=current_user)

@app.route("/admin_login.html")
def admin_login_page():
    """Admin login page"""
    return render_template("admin_login.html")

@app.route("/callback")
def callback():
    return "Logged in successfully!"

# Fix the favicon function
@app.route('/favicon.ico')
def favicon():
    favicon_path = os.path.join(app.root_path, 'static', 'favicon.ico')
    if os.path.exists(favicon_path):
        return send_from_directory(os.path.join(app.root_path, 'static'),
                                   'favicon.ico', mimetype='image/vnd.microsoft.icon')
    else:
        # Return a simple favicon to avoid 404 errors
        return '', 204

# Google OAuth setup
app.config["GOOGLE_OAUTH_CLIENT_ID"] = "199399390101-tk4e46bsb6jd77tdqgm03gp6mo46m6im.apps.googleusercontent.com"
app.config["GOOGLE_OAUTH_CLIENT_SECRET"] = "GOCSPX-your-actual-client-secret" # Get this from Google Console

# Re-initialize the blueprint with these credentials
google_bp = make_google_blueprint(
    client_id=app.config["GOOGLE_OAUTH_CLIENT_ID"],
    client_secret=app.config["GOOGLE_OAUTH_CLIENT_SECRET"],
    scope=["profile", "email"],
    redirect_to="callback" # Name of the function to handle login logic
)
app.register_blueprint(google_bp, url_prefix="/login")

@app.route("/google/callback")
def google_callback():
    """Handle Google OAuth callback"""
    if not google.authorized:
        return redirect(url_for("google.login"))
    
    try:
        resp = google.get("/oauth2/v2/userinfo")
        if resp.ok:
            user_info = resp.json()
            
            # Check if user exists in database
            with get_db_connection() as conn:
                c = conn.cursor()
                c.execute('SELECT * FROM users WHERE email = ?', (user_info['email'],))
                user_data = c.fetchone()
                
                if user_data:
                    # User exists, log them in
                    user = User(
                        id=user_data['id'],
                        name=user_data['username'],
                        email=user_data['email'],
                        is_admin=bool(user_data['is_admin'])
                    )
                    login_user(user)
                    flash(f"Welcome back, {user_info.get('name', 'User')}!", "success")
                else:
                    # Create new user
                    username = user_info['email'].split('@')[0]
                    password_hash = generate_password_hash(secrets.token_hex(16))
                    
                    c.execute(
                        'INSERT INTO users (username, password_hash, email, is_admin) VALUES (?, ?, ?, ?)',
                        (username, password_hash, user_info['email'], 0)
                    )
                    conn.commit()
                    
                    # Get the new user ID
                    user_id = c.lastrowid
                    
                    # Log in the new user
                    user = User(
                        id=user_id,
                        name=username,
                        email=user_info['email'],
                        is_admin=False
                    )
                    login_user(user)
                    flash("Account created successfully with Google!", "success")
            
            return redirect(url_for("index"))
        else:
            flash("Failed to fetch user info from Google", "error")
            return redirect(url_for("admin_login"))
            
    except Exception as e:
        print(f"Google OAuth error: {e}")
        flash("Error during Google login", "error")
        return redirect(url_for("admin_login"))

# Admin Routes
@app.route("/admin/login", methods=["GET", "POST"])
def admin_login():
    if request.method == "POST":
        username = request.form.get("username")
        password = request.form.get("password")
        
        if not username or not password:
            return render_template("admin_login.html", error="Username and password required")
        
        try:
            with get_db_connection() as conn:
                c = conn.cursor()
                c.execute('SELECT * FROM users WHERE username = ?', (username,))
                user_data = c.fetchone()
                
                if user_data and check_password_hash(user_data['password_hash'], password):
                    if user_data['is_admin']:
                        # Create user object for Flask-Login
                        user = User(
                            id=user_data['id'],
                            name=user_data['username'],
                            email=user_data['email'],
                            is_admin=bool(user_data['is_admin'])
                        )
                        login_user(user)
                        
                        # Also set session variables for admin
                        session['admin_logged_in'] = True
                        session['admin_username'] = user_data['username']
                        session['admin_session_start'] = time.time()
                        
                        print(f"Admin login successful: {username}")
                        return redirect(url_for("admin_dashboard"))
                    else:
                        return render_template("admin_login.html", error="Not an administrator")
                else:
                    # Special case: Create default admin if it doesn't exist
                    if username == "admin" and password == "admin123":
                        password_hash = generate_password_hash(password)
                        c.execute('INSERT INTO users (username, password_hash, email, is_admin) VALUES (?, ?, ?, ?)',
                                 (username, password_hash, 'admin@example.com', 1))
                        conn.commit()
                        
                        # Get the newly created user
                        c.execute('SELECT * FROM users WHERE username = ?', (username,))
                        user_data = c.fetchone()
                        
                        user = User(
                            id=user_data['id'],
                            name=user_data['username'],
                            email=user_data['email'],
                            is_admin=bool(user_data['is_admin'])
                        )
                        login_user(user)
                        
                        session['admin_logged_in'] = True
                        session['admin_username'] = username
                        session['admin_session_start'] = time.time()
                        
                        print(f"Default admin created and login successful: {username}")
                        return redirect(url_for("admin_dashboard"))
                    else:
                        return render_template("admin_login.html", error="Invalid credentials")
                        
        except Exception as e:
            print(f"Database error during login: {str(e)}")
            return render_template("admin_login.html", error=f"Database error: {str(e)}")
    
    return render_template("admin_login.html")

@app.route("/admin/debug/login", methods=["POST"])
def admin_debug_login():
    """Debug endpoint to test login functionality"""
    username = request.form.get("username")
    password = request.form.get("password")
    
    print(f"Debug login attempt: {username}")
    
    try:
        with get_db_connection() as conn:
            c = conn.cursor()
            c.execute('SELECT * FROM users WHERE username = ?', (username,))
            user_data = c.fetchone()
            
            if user_data:
                print(f"User found: {dict(user_data)}")
                password_match = check_password_hash(user_data['password_hash'], password)
                print(f"Password match: {password_match}")
                print(f"Is admin: {user_data['is_admin']}")
                
                return jsonify({
                    "user_exists": True,
                    "password_match": password_match,
                    "is_admin": bool(user_data['is_admin']),
                    "user_data": dict(user_data)
                })
            else:
                print("User not found")
                return jsonify({"user_exists": False})
                
    except Exception as e:
        print(f"Debug error: {str(e)}")
        return jsonify({"error": str(e)})

@app.route("/admin/debug/session")
def admin_debug_session():
    """Check session status"""
    return jsonify({
        "admin_logged_in": session.get('admin_logged_in', False),
        "admin_username": session.get('admin_username'),
        "session_keys": list(session.keys())
    })

@app.route("/admin_dashboard")
@login_required
@admin_required
def admin_dashboard():
    """Admin dashboard - accessible only to authenticated admin users"""
    try:
        # Get system stats
        stats = {
            'total_customers': len(rfm) if not rfm.empty else 0,
            'models_loaded': model_pipe is not None,
            'kmeans_loaded': kmeans is not None,
            'churn_model_loaded': churn_model is not None,
            'accuracy': None,
            'total_users': 0,
            'admin_users': 0
        }
        
        # Get user statistics
        with get_db_connection() as conn:
            c = conn.cursor()
            c.execute('SELECT COUNT(*) as total FROM users')
            stats['total_users'] = c.fetchone()['total']
            
            c.execute('SELECT COUNT(*) as admins FROM users WHERE is_admin = 1')
            stats['admin_users'] = c.fetchone()['admins']
        
        # ================== UPDATED: Use consistent metrics ==================
        metrics = load_consistent_metrics()
        if metrics:
            stats['accuracy'] = round(metrics.get('accuracy', 0), 4)
        
        # Get all users for user management table
        with get_db_connection() as conn:
            c = conn.cursor()
            c.execute('SELECT * FROM users ORDER BY created_at DESC')
            users_data = [dict(row) for row in c.fetchall()]
        
        # Get segment counts
        segments_count = {}
        if not rfm.empty and 'Segment' in rfm.columns:
            segments_count = rfm['Segment'].value_counts().to_dict()
        
        return render_template("admin_dashboard.html", 
                             stats=stats, 
                             users=users_data,
                             segments_count=segments_count,
                             current_user=current_user,
                             class_distribution=class_distribution,
                             class_imbalance_metrics=class_imbalance_metrics,
                             rfm_count=len(rfm) if not rfm.empty else 0,
                             cluster_interpretations=CLUSTER_INTERPRETATIONS)
                             
    except Exception as e:
        print(f"Error in admin dashboard: {e}")
        return redirect(url_for('admin_login'))

@app.route("/google_login")
def google_login():
    if not google.authorized:
        return redirect(url_for("google.login"))
    
    # Get user info from Google
    resp = google.get("/oauth2/v1/userinfo")
    if not resp.ok:
        flash("Failed to fetch user info from Google.", "error")
        return redirect(url_for("admin_login"))

    info = resp.json()
    email = info["email"]
    name = info.get("name", email.split('@')[0])
    google_id = info["id"]

    # Check if user exists in our SQLite DB, if not, create them
    with get_db_connection() as conn:
        user_data = conn.execute('SELECT * FROM users WHERE email = ?', (email,)).fetchone()
        
        if not user_data:
            conn.execute('INSERT INTO users (username, email, is_admin) VALUES (?, ?, ?)',
                         (name, email, 0))
            conn.commit()
            user_data = conn.execute('SELECT * FROM users WHERE email = ?', (email,)).fetchone()

    # Create User object and log them in via Flask-Login
    user = User(id=user_data['id'], name=user_data['username'], email=user_data['email'])
    login_user(user)
    
    flash(f"Welcome, {user.name}!", "success")
    return redirect(url_for("index"))

# User Management Route
@app.route("/api/user/<user_id>", methods=["GET", "PUT", "DELETE"])
def user_api(user_id):
    """API endpoint for user operations"""
    if request.method == 'GET':
        # Get user details
        try:
            # Your logic to fetch specific user data
            user_data = {}  # Replace with actual data fetch
            return jsonify(user_data)
        except Exception as e:
            return jsonify({'error': str(e)}), 400
            
    elif request.method == 'PUT':
        # Update user data
        try:
            update_data = request.json
            # Your logic to update user
            return jsonify({'message': 'User updated successfully'})
        except Exception as e:
            return jsonify({'error': str(e)}), 400
            
    elif request.method == 'DELETE':
        # Delete user
        try:
            # Your logic to delete user
            return jsonify({'message': 'User deleted successfully'})
        except Exception as e:
            return jsonify({'error': str(e)}), 400

# Add new customer route
@app.route('/add_user', methods=['GET', 'POST'])
def add_customer():
    """Add new customer to the system"""
    if request.method == 'POST':
        try:
            user_data = {
                'customer_id': request.form.get('customer_id'),
                'customer_name': request.form.get('customer_name'),
                'recency': request.form.get('recency'),
                'frequency': request.form.get('frequency'),
                'monetary': request.form.get('monetary'),
                'segment': request.form.get('segment', 'Unknown')
            }
            
            # Your logic to save new customer
            # This could append to CSV, add to database, etc.
            
            flash('Customer added successfully!', 'success')
            return redirect(url_for('user_management'))
            
        except Exception as e:
            flash(f'Error adding customer: {str(e)}', 'error')
    
    return render_template('add_user.html')

# FIXED: User Management Route
@app.route("/user_management")
@login_required
@admin_required
def user_management():
    """User management page"""
    try:
        with get_db_connection() as conn:
            c = conn.cursor()
            c.execute('SELECT * FROM users ORDER BY created_at DESC')
            users_data = [dict(row) for row in c.fetchall()]
        
        return render_template("user_management.html", 
                             users=users_data,
                             current_user=current_user)
    except Exception as e:
        flash(f"Error loading user management: {str(e)}", "error")
        return redirect(url_for('admin_dashboard'))

# FIXED: Add User Route - supports both AJAX and form submissions
@app.route("/admin/add_user", methods=["POST"])
@login_required
@admin_required
def add_user():
    """Add a new user (supports both AJAX and form submissions)"""
    try:
        username = request.form.get("username")
        email = request.form.get("email")
        password = request.form.get("password")
        is_admin = int(request.form.get("is_admin", 0))
        
        if not username or not password:
            if request.headers.get('X-Requested-With') == 'XMLHttpRequest':
                return jsonify({"success": False, "error": "Username and password are required"})
            else:
                flash("Username and password are required", "error")
                return redirect(url_for('user_management'))
        
        password_hash = generate_password_hash(password)
        
        with get_db_connection() as conn:
            c = conn.cursor()
            c.execute('INSERT INTO users (username, password_hash, email, is_admin) VALUES (?, ?, ?, ?)',
                     (username, password_hash, email, is_admin))
            conn.commit()
        
        if request.headers.get('X-Requested-With') == 'XMLHttpRequest':
            return jsonify({"success": True, "message": "User created successfully"})
        else:
            flash("User created successfully", "success")
            return redirect(url_for('user_management'))
        
    except sqlite3.IntegrityError:
        error_msg = "Username already exists"
        if request.headers.get('X-Requested-With') == 'XMLHttpRequest':
            return jsonify({"success": False, "error": error_msg})
        else:
            flash(error_msg, "error")
            return redirect(url_for('user_management'))
    except Exception as e:
        if request.headers.get('X-Requested-With') == 'XMLHttpRequest':
            return jsonify({"success": False, "error": str(e)})
        else:
            flash(f"Error creating user: {str(e)}", "error")
            return redirect(url_for('user_management'))

# FIXED: Delete User Route - AJAX version
@app.route("/admin/delete_user/<int:user_id>", methods=["POST"])
@login_required
@admin_required
def delete_user(user_id):
    """Delete a user (AJAX version)"""
    try:
        # Prevent users from deleting themselves
        if user_id == current_user.id:
            return jsonify({"success": False, "error": "Cannot delete your own account"})
        
        with get_db_connection() as conn:
            c = conn.cursor()
            c.execute('DELETE FROM users WHERE id = ?', (user_id,))
            conn.commit()
        
        return jsonify({"success": True, "message": "User deleted successfully"})
        
    except Exception as e:
        return jsonify({"success": False, "error": str(e)})

# FIXED: Form-based Delete User Route
@app.route("/admin/delete_user_form/<int:user_id>", methods=["POST"])
@login_required
@admin_required
def delete_user_form(user_id):
    """Delete a user via form POST"""
    try:
        if user_id == current_user.id:
            flash("Cannot delete your own account", "error")
            return redirect(url_for('user_management'))
        
        with get_db_connection() as conn:
            c = conn.cursor()
            c.execute('DELETE FROM users WHERE id = ?', (user_id,))
            conn.commit()
        
        flash("User deleted successfully", "success")
        return redirect(url_for('user_management'))
        
    except Exception as e:
        flash(f"Error deleting user: {str(e)}", "error")
        return redirect(url_for('user_management'))

@app.route("/segments")
def segments():
    """Customer segments analysis page with all charts"""
    if model_pipe is None or kmeans is None or rfm.empty:
        return render_template("error.html", 
                             message="Models not loaded. Segment analysis unavailable.")
    
    plots_generated = generate_evaluation_plots_cached() if MATPLOTLIB_AVAILABLE else False
    
    # ================== UPDATED: Use consistent metrics ==================
    metrics = load_consistent_metrics()
    accuracy = metrics.get('accuracy') if metrics else None

    plots_exist = {
        "confusion_matrix": os.path.exists("static/confusion_matrix.png"),
        "roc_curve": os.path.exists("static/roc_curve.png"),
        "feature_distributions": os.path.exists("static/feature_distributions.png"),
        "actual_vs_predicted": os.path.exists("static/actual_vs_predicted.png"),
        "classification_report": os.path.exists("static/classification_report.png"),
        "class_distribution": os.path.exists("static/class_distribution.png"),
        "pca_visualization": os.path.exists("static/pca_visualization.png")
    }

    # Add rfm_count to template context
    rfm_count = len(rfm) if not rfm.empty else 0
    
    # Calculate PCA explained variance if available
    pca_explained_variance = None
    if pca_model is not None:
        pca_explained_variance = np.sum(pca_model.explained_variance_ratio_)

    return render_template("segments.html",
                         plots_exist=plots_exist,
                         matplotlib_available=MATPLOTLIB_AVAILABLE,
                         plots_generated=plots_generated,
                         class_distribution=class_distribution,
                         class_imbalance_metrics=class_imbalance_metrics,
                         accuracy=accuracy,
                         rfm_count=rfm_count,
                         pca_explained_variance=pca_explained_variance,
                         imblearn_available=imblearn_available,
                         xgboost_available=xgboost_available,
                         lightgbm_available=lightgbm_available,
                         catboost_available=catboost_available,
                         cluster_interpretations=CLUSTER_INTERPRETATIONS,
                         current_user=current_user)

# Logout route
@app.route("/logout")
@login_required
def logout():
    logout_user()
    session.clear()
    return redirect("/")

@app.route("/dashboard")
def dashboard():
    """Main dashboard page with all metrics and visualizations"""
    try:
        # Get system stats
        stats = {
            'total_customers': len(rfm) if not rfm.empty else 0,
            'models_loaded': model_pipe is not None,
            'kmeans_loaded': kmeans is not None,
            'churn_model_loaded': churn_model is not None,
            'accuracy': None,
            'total_users': 0,
            'admin_users': 0,
            'segments_count': {}
        }
        
        # Get user statistics
        with get_db_connection() as conn:
            c = conn.cursor()
            c.execute('SELECT COUNT(*) as total FROM users')
            stats['total_users'] = c.fetchone()['total']
            
            c.execute('SELECT COUNT(*) as admins FROM users WHERE is_admin = 1')
            stats['admin_users'] = c.fetchone()['admins']
        
        # ================== UPDATED: Use consistent metrics ==================
        metrics = load_consistent_metrics()
        if metrics:
            stats['accuracy'] = round(metrics.get('accuracy', 0), 4)
        
        # Get segment counts
        if not rfm.empty and 'Segment' in rfm.columns:
            stats['segments_count'] = rfm['Segment'].value_counts().to_dict()
        
        # Calculate PCA explained variance if available
        pca_explained_variance = None
        if pca_model is not None:
            pca_explained_variance = np.sum(pca_model.explained_variance_ratio_)
        
        # Generate evaluation plots if they don't exist
        if MATPLOTLIB_AVAILABLE and not rfm.empty:
            try:
                generate_evaluation_plots()
            except Exception as e:
                print(f"Error generating plots: {e}")
        
        return render_template("dashboard.html",
                             stats=stats,
                             class_distribution=class_distribution,
                             class_imbalance_metrics=class_imbalance_metrics,
                             segment_names=segment_names,
                             rfm=rfm,
                             pca_explained_variance=pca_explained_variance,
                             xgboost_available=xgboost_available,
                             lightgbm_available=lightgbm_available,
                             catboost_available=catboost_available,
                             cluster_interpretations=CLUSTER_INTERPRETATIONS,
                             current_time=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                             current_user=current_user)
                             
    except Exception as e:
        print(f"Error in dashboard: {e}")
        return render_template("error.html", 
                             message="Error loading dashboard",
                             error=str(e),
                             current_user=current_user)

# ================== NEW BUSINESS INSIGHTS ROUTES ==================

@app.route("/business_insights")
def business_insights_page():
    """Business insights page with actionable intelligence"""
    try:
        if rfm.empty or 'Segment' not in rfm.columns:
            return render_template("error.html", 
                                 message="No customer data available for business insights")
        
        # Calculate business metrics
        total_customers = len(rfm)
        total_revenue = rfm['Monetary'].sum()
        at_risk_count = len(rfm[rfm['Segment'].isin([2, 3])])
        revenue_at_risk = rfm[rfm['Segment'].isin([2, 3])]['Monetary'].sum()
        
        # Prepare segment data for template
        segments_data = {}
        for segment_id, segment_info in CLUSTER_INTERPRETATIONS.items():
            segment_df = rfm[rfm['Segment'] == int(segment_id)]
            segment_count = len(segment_df)
            
            if segment_count > 0:
                segments_data[segment_id] = {
                    **segment_info,
                    "count": segment_count,
                    "percentage": round(segment_count / total_customers * 100, 2),
                    "total_revenue": round(segment_df['Monetary'].sum(), 2),
                    "avg_recency": round(segment_df['Recency'].mean(), 2),
                    "avg_frequency": round(segment_df['Frequency'].mean(), 2),
                    "avg_monetary": round(segment_df['Monetary'].mean(), 2)
                }
        
        # ================== UPDATED: Use consistent metrics ==================
        metrics = load_consistent_metrics()
        accuracy = round(metrics.get('accuracy', 0), 4) if metrics else None
        
        return render_template("business_insights.html",
                             segments=segments_data,
                             accuracy=accuracy,
                             rfm_count=total_customers,
                             total_revenue=total_revenue,
                             at_risk_count=at_risk_count,
                             revenue_at_risk=revenue_at_risk,
                             current_user=current_user)
                             
    except Exception as e:
        return render_template("error.html",
                             message="Error loading business insights",
                             error=str(e),
                             current_user=current_user)

@app.route("/api/business_insights", methods=["GET"])
def get_business_insights():
    """Get comprehensive business insights from segmentation"""
    try:
        if rfm.empty or 'Segment' not in rfm.columns:
            return jsonify({"error": "No customer data available"}), 400
        
        # Calculate segment statistics
        segment_stats = {}
        total_customers = len(rfm)
        
        for segment_id, segment_info in CLUSTER_INTERPRETATIONS.items():
            segment_df = rfm[rfm['Segment'] == int(segment_id)]
            segment_count = len(segment_df)
            
            if segment_count > 0:
                avg_recency = segment_df['Recency'].mean()
                avg_frequency = segment_df['Frequency'].mean()
                avg_monetary = segment_df['Monetary'].mean()
                total_revenue = segment_df['Monetary'].sum()
                
                segment_stats[str(segment_id)] = {
                    "name": segment_info["name"],
                    "count": segment_count,
                    "percentage": round(segment_count / total_customers * 100, 2),
                    "average_rfm": {
                        "recency": round(avg_recency, 2),
                        "frequency": round(avg_frequency, 2),
                        "monetary": round(avg_monetary, 2)
                    },
                    "total_revenue": round(total_revenue, 2),
                    "revenue_share": round(total_revenue / rfm['Monetary'].sum() * 100, 2),
                    "business_meaning": segment_info["business_meaning"],
                    "recommended_actions": segment_info["recommended_actions"],
                    "kpis": segment_info["kpis"]
                }
        
        # Calculate overall business metrics
        total_revenue = rfm['Monetary'].sum()
        avg_clv = total_revenue / total_customers
        churn_risk_customers = len(rfm[rfm['Segment'].isin([2, 3])])
        
        business_metrics = {
            "total_customers": total_customers,
            "total_revenue": round(total_revenue, 2),
            "average_clv": round(avg_clv, 2),
            "at_risk_customers": churn_risk_customers,
            "at_risk_percentage": round(churn_risk_customers / total_customers * 100, 2),
            "potential_revenue_at_risk": round(
                rfm[rfm['Segment'].isin([2, 3])]['Monetary'].sum(), 2
            ),
            "retention_opportunity": f"Focus on {churn_risk_customers} at-risk customers could prevent significant revenue loss"
        }
        
        return jsonify({
            "segment_statistics": segment_stats,
            "business_metrics": business_metrics,
            "cluster_interpretations": CLUSTER_INTERPRETATIONS
        })
        
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api/churn_prediction')
def churn_prediction_page():
    return render_template('churn_prediction.html')

#-------------------------------- CHURN PREDICTION ROUTES -------------------------------

@app.route("/load-sample-data", methods=["POST"])
def load_sample_data():
    """Load sample dataset for demo purposes"""
    try:
        print("Loading sample dataset...")
        
        # Check for sample data in multiple possible locations
        sample_paths = [
            os.path.join("CSV_DATA_CUSTOMER", "Customer_Data (1).csv"),
            os.path.join(BASE_DIR, "CSV_DATA_CUSTOMER", "Customer_Data (1).csv"),
            os.path.join(UPLOAD_FOLDER, "Customer_Data (1).csv"),
            os.path.join(BASE_DIR, "sample_data.csv"),
            os.path.join(ART_DIR, "sample_data.csv"),
            os.path.join("artifacts", "sample_data.csv")
        ]
        
        sample_path = None
        for path in sample_paths:
            if os.path.exists(path):
                sample_path = path
                print(f"✅ Found sample data at: {path}")
                break
        
        if sample_path is None:
            print("⚠️ No sample data found, creating synthetic...")
            return create_synthetic_sample_data()
        
        # Process the sample dataset
        print(f"Processing sample data from {sample_path}...")
        success = process_uploaded_dataset(sample_path)
        
        if success:
            # Reload models with new data
            load_models()
            
            return jsonify({
                "success": True,
                "message": f"✅ Sample dataset loaded successfully with {len(rfm)} customers",
                "records": len(rfm),
                "segment_distribution": class_distribution if class_distribution else "Calculating...",
                "path": sample_path
            })
        else:
            print("⚠️ Process failed, trying synthetic data...")
            return create_synthetic_sample_data()
            
    except Exception as e:
        print(f"❌ Error loading sample data: {e}")
        import traceback
        traceback.print_exc()
        
        # Fallback to synthetic data
        print("🔄 Falling back to synthetic data...")
        return create_synthetic_sample_data()


def create_synthetic_sample_data():
    """Create synthetic customer data for demo purposes"""
    try:
        print("Creating synthetic customer data...")
        
        np.random.seed(42)
        n_customers = 1000
        
        # Create synthetic customer data with realistic patterns
        customer_ids = [f'CUST_{i:05d}' for i in range(1, n_customers + 1)]
        
        # Create different segments with realistic RFM patterns
        segments = {
            0: {  # High-Value Customers (10%)
                'size': int(n_customers * 0.1),
                'recency_range': (0, 30),
                'frequency_range': (15, 50),
                'monetary_range': (5000, 20000)
            },
            1: {  # Loyal Customers (40%)
                'size': int(n_customers * 0.4),
                'recency_range': (0, 60),
                'frequency_range': (5, 20),
                'monetary_range': (1000, 5000)
            },
            2: {  # At-Risk Customers (30%)
                'size': int(n_customers * 0.3),
                'recency_range': (60, 180),
                'frequency_range': (1, 10),
                'monetary_range': (100, 2000)
            },
            3: {  # Lost Customers (20%)
                'size': int(n_customers * 0.2),
                'recency_range': (180, 365),
                'frequency_range': (0, 5),
                'monetary_range': (0, 500)
            }
        }
        
        data = []
        current_id = 10000
        for segment_id, params in segments.items():
            size = params['size']
            for i in range(size):
                current_id += 1
                cust_id = f'C{current_id}'
                recency = np.random.uniform(*params['recency_range'])
                frequency = np.random.uniform(*params['frequency_range'])
                monetary = np.random.uniform(*params['monetary_range'])
                
                data.append({
                    'CUST_ID': cust_id,
                    'BALANCE': monetary,
                    'PURCHASES': frequency * np.random.uniform(50, 200),
                    'PAYMENTS': monetary * np.random.uniform(0.8, 1.2),
                    'PURCHASES_FREQUENCY': frequency / 50,
                    'BALANCE_FREQUENCY': 1 - (recency / 365),
                    'Segment': segment_id
                })
        
        # Shuffle the data
        np.random.shuffle(data)
        
        # Create DataFrame
        df = pd.DataFrame(data)
        
        # Add RFM columns
        df['Monetary'] = df['BALANCE']
        df['Frequency'] = df['PURCHASES_FREQUENCY'] * 100
        df['Recency'] = (1 - df['BALANCE_FREQUENCY']) * 100
        df['CustomerID'] = df['CUST_ID']
        
        # Save to file
        sample_path = os.path.join(UPLOAD_FOLDER, "synthetic_sample_data.csv")
        df.to_csv(sample_path, index=False)
        
        # Now process it
        success = process_uploaded_dataset(sample_path)
        
        if success:
            load_models()
            return jsonify({
                "success": True,
                "message": f"✅ Synthetic sample dataset created with {len(rfm)} customers",
                "records": len(rfm),
                "segment_distribution": class_distribution,
                "path": sample_path
            })
        else:
            return jsonify({
                "success": False,
                "message": "Failed to process synthetic dataset"
            }), 500
            
    except Exception as e:
        print(f"❌ Error creating synthetic data: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


@app.route("/quick-demo", methods=["POST"])
def quick_demo():
    """Quick demo with pre-loaded data"""
    try:
        # Create a minimal dataset instantly
        data = {
            'CustomerID': ['CUST_001', 'CUST_002', 'CUST_003', 'CUST_004', 'CUST_005'],
            'Recency': [15, 45, 120, 250, 30],
            'Frequency': [25, 12, 5, 2, 18],
            'Monetary': [15000, 3500, 800, 200, 4500],
            'Segment': [0, 1, 2, 3, 1]
        }
        
        global rfm, class_distribution
        rfm = pd.DataFrame(data)
        
        # Update class distribution
        if 'Segment' in rfm.columns:
            class_dist = rfm['Segment'].value_counts().to_dict()
            total = sum(class_dist.values())
            class_distribution = {str(k): {"count": v, "percentage": round(v/total*100, 2)} 
                                 for k, v in class_dist.items()}
        
        # Save to artifacts for persistence
        os.makedirs(ART_DIR, exist_ok=True)
        rfm.to_csv(os.path.join(ART_DIR, "rfm_features.csv"), index=False)
        
        # Train a simple model
        X = rfm[['Recency', 'Frequency', 'Monetary']].values
        y = rfm['Segment'].values
        
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        
        global model_pipe
        model_pipe = Pipeline([
            ('scaler', StandardScaler()),
            ('classifier', RandomForestClassifier(n_estimators=50, random_state=42))
        ])
        model_pipe.fit(X, y)
        
        # Save the model
        joblib.dump(model_pipe, os.path.join(ART_DIR, "demo_model.pkl"))
        
        # Create a simple KMeans model for compatibility
        global kmeans
        from sklearn.cluster import KMeans
        kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
        kmeans.fit(X)
        joblib.dump(kmeans, os.path.join(ART_DIR, "kmeans_model.pkl"))
        
        # ================== NEW: Calculate consistent metrics ==================
        calculate_consistent_metrics()
        
        return jsonify({
            "success": True,
            "message": "Quick demo loaded with 5 sample customers",
            "customers": data['CustomerID'],
            "model_trained": True,
            "accuracy": "Ready for predictions"
        })
        
    except Exception as e:
        print(f"❌ Error in quick demo: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

#--------------------------------demo sample data ROUTES -------------------------------
@app.route('/business-insights')
def business_insights():
    return render_template('business_insights.html')

@app.route("/api/churn_prediction", methods=["POST"])
def churn_prediction():
    """API endpoint for churn prediction"""
    try:
        data = request.json
        r = data.get('recency')
        f = data.get('frequency')
        m = data.get('monetary')
        
        if r is None or f is None or m is None:
            return jsonify({"error": "Missing RFM values"}), 400
        
        if churn_model is None or churn_scaler is None:
            return jsonify({"error": "Churn model not loaded"}), 503
        
        X = np.array([[r, f, m]])
        X_scaled = churn_scaler.transform(X)
        
        prediction = int(churn_model.predict(X_scaled)[0])
        probability = float(churn_model.predict_proba(X_scaled)[0][1])
        
        return jsonify({
            "churn_prediction": prediction,
            "churn_probability": probability,
            "risk_level": "High" if probability > 0.7 else "Medium" if probability > 0.3 else "Low",
            "recommendation": "Immediate intervention needed" if probability > 0.7 else "Monitor closely" if probability > 0.3 else "Low risk - maintain engagement"
        })
        
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ================== INTERVIEW EXPLANATION PAGE ==================

@app.route("/interview_explanation")
def interview_explanation():
    """Page explaining the project for interviews"""
    # ================== UPDATED: Use consistent metrics ==================
    metrics = load_consistent_metrics()
    accuracy = round(metrics.get('accuracy', 0) * 100, 2) if metrics else None
    
    return render_template("interview_explanation.html",
                         cluster_interpretations=CLUSTER_INTERPRETATIONS,
                         class_distribution=class_distribution,
                         class_imbalance_metrics=class_imbalance_metrics,
                         rfm_count=len(rfm) if not rfm.empty else 0,
                         accuracy=accuracy,
                         current_user=current_user)

# ================== ADDITIONAL HELPER ROUTES ==================

@app.route("/get_all_customers")
def get_all_customers():
    """API endpoint to get all customer data"""
    try:
        if rfm.empty:
            return jsonify({"ok": False, "error": "No customer data available"}), 404
        
        # Convert to list of dictionaries
        customers = rfm.to_dict('records')
        
        return jsonify({
            "ok": True,
            "count": len(customers),
            "data": customers[:100]  # Limit to 100 for performance
        })
        
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500
#------------------------------- DEBUGGING ROUTES -------------------------------


# Add this route to your Flask app (somewhere after your other routes)

@app.route("/enhance_model", methods=["GET", "POST"])
def enhance_model_page():
    """Model enhancement page with interactive dashboard"""
    if request.method == "GET":
        # Render the enhancement page
        try:
            # Get current metrics for display
            metrics = load_consistent_metrics()
            
            # Get system status
            stats = {
                'total_customers': len(rfm) if not rfm.empty else 0,
                'models_loaded': model_pipe is not None,
                'kmeans_loaded': kmeans is not None,
                'accuracy': metrics.get('accuracy') if metrics else None,
                'precision': metrics.get('precision') if metrics else None,
                'recall': metrics.get('recall') if metrics else None,
                'f1_score': metrics.get('f1_score') if metrics else None,
                'auc_score': metrics.get('auc_score') if metrics else None,
                'imbalance_ratio': class_imbalance_metrics.get("imbalance_ratio", "N/A"),
                'enhancement_history': []
            }
            
            # Try to load enhancement history if exists
            try:
                history_file = os.path.join(ART_DIR, "enhancement_history.json")
                if os.path.exists(history_file):
                    with open(history_file, 'r') as f:
                        stats['enhancement_history'] = json.load(f)
            except:
                stats['enhancement_history'] = []
            
            return render_template("enhance_model.html",
                                 stats=stats,
                                 metrics=metrics,
                                 current_user=current_user,
                                 cluster_interpretations=CLUSTER_INTERPRETATIONS,
                                 xgboost_available=xgboost_available,
                                 lightgbm_available=lightgbm_available,
                                 catboost_available=catboost_available)
                                 
        except Exception as e:
            print(f"Error loading enhancement page: {e}")
            import traceback
            traceback.print_exc()
            return render_template("error.html", 
                                 message="Error loading enhancement dashboard",
                                 error=str(e),
                                 current_user=current_user)
    
    elif request.method == "POST":
        """API endpoint for model enhancement"""
        try:
            # Get enhancement parameters from request
            data = request.json if request.is_json else {}
            enhancement_type = data.get('type', 'pca')
            
            print(f"Starting model enhancement with type: {enhancement_type}")
            
            # Call the enhancement function
            success = enhance_model_with_pca()
            
            if success:
                # Get updated metrics
                metrics = load_consistent_metrics()
                
                # Save enhancement history
                try:
                    history_file = os.path.join(ART_DIR, "enhancement_history.json")
                    history = []
                    
                    if os.path.exists(history_file):
                        with open(history_file, 'r') as f:
                            history = json.load(f)
                    
                    history.append({
                        "timestamp": datetime.now().isoformat(),
                        "type": enhancement_type,
                        "accuracy": metrics.get('accuracy') if metrics else None,
                        "precision": metrics.get('precision') if metrics else None,
                        "recall": metrics.get('recall') if metrics else None,
                        "status": "success"
                    })
                    
                    # Keep only last 10 entries
                    history = history[-10:]
                    
                    with open(history_file, 'w') as f:
                        json.dump(history, f, indent=4)
                        
                except Exception as e:
                    print(f"Error saving enhancement history: {e}")
                
                return jsonify({
                    "success": True,
                    "message": "Model enhanced successfully",
                    "accuracy": metrics.get('accuracy') if metrics else None,
                    "precision": metrics.get('precision') if metrics else None,
                    "recall": metrics.get('recall') if metrics else None,
                    "f1_score": metrics.get('f1_score') if metrics else None,
                    "enhancement_type": enhancement_type,
                    "timestamp": datetime.now().isoformat()
                })
            else:
                return jsonify({
                    "success": False,
                    "message": "Model enhancement failed"
                }), 400
                
        except Exception as e:
            print(f"Error in enhancement API: {e}")
            import traceback
            traceback.print_exc()
            return jsonify({
                "success": False,
                "error": str(e)
            }), 500


# Also add an API endpoint for checking enhancement status
@app.route("/api/enhancement_status", methods=["GET"])
def get_enhancement_status():
    """Get current enhancement status and history"""
    try:
        # Load current metrics
        metrics = load_consistent_metrics()
        
        # Load enhancement history
        history = []
        history_file = os.path.join(ART_DIR, "enhancement_history.json")
        if os.path.exists(history_file):
            with open(history_file, 'r') as f:
                history = json.load(f)
        
        # Get system info
        system_info = {
            "total_customers": len(rfm) if not rfm.empty else 0,
            "models_loaded": model_pipe is not None,
            "xgboost_available": xgboost_available,
            "lightgbm_available": lightgbm_available,
            "catboost_available": catboost_available,
            "imblearn_available": imblearn_available
        }
        
        return jsonify({
            "success": True,
            "metrics": metrics,
            "history": history,
            "system_info": system_info,
            "timestamp": datetime.now().isoformat()
        })
        
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


# Update the existing enhance_model function to be API-only
# Change this line in your existing code:
# From: @app.route("/enhance_model", methods=["POST"])
# To: @app.route("/api/enhance_model", methods=["POST"])
# Or just rename it to avoid conflict

@app.route("/api/enhance_model_action", methods=["POST"])
def enhance_model_action():
    """API endpoint to trigger model enhancement"""
    try:
        success = enhance_model_with_pca()
        
        if success:
            # Get updated metrics
            metrics = load_consistent_metrics()
            
            return jsonify({
                "success": True,
                "message": "Model enhanced successfully",
                "accuracy": f"{metrics.get('accuracy', 0)*100:.2f}%" if metrics else "Unknown",
                "precision": f"{metrics.get('precision', 0)*100:.2f}%" if metrics else "Unknown",
                "recall": f"{metrics.get('recall', 0)*100:.2f}%" if metrics else "Unknown",
                "f1_score": f"{metrics.get('f1_score', 0)*100:.2f}%" if metrics else "Unknown"
            })
        else:
            return jsonify({
                "success": False,
                "message": "Could not enhance model"
            }), 400
            
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500
#----- Debug route to test sample data paths -----
@app.route("/test-sample-path")
def test_sample_path():
    """Debug endpoint to test sample data paths"""
    sample_paths = [
        os.path.join("CSV_DATA_CUSTOMER", "Customer_Data (1).csv"),
        os.path.join(BASE_DIR, "CSV_DATA_CUSTOMER", "Customer_Data (1).csv"),
        os.path.join(UPLOAD_FOLDER, "Customer_Data (1).csv"),
        os.path.join(BASE_DIR, "sample_data.csv"),
        os.path.join(ART_DIR, "sample_data.csv"),
        os.path.join("artifacts", "sample_data.csv")
    ]
    
    results = []
    for path in sample_paths:
        exists = os.path.exists(path)
        results.append({
            "path": path,
            "exists": exists,
            "absolute": os.path.abspath(path) if exists else None
        })
    
    return jsonify({"results": results})

@app.route("/test-json", methods=["GET"])
def test_json():
    """Simple test route to verify JSON responses work"""
    return jsonify({
        'success': True,
        'message': 'JSON test successful',
        'timestamp': datetime.now().isoformat()
    })

@app.route("/test-sqlite", methods=["POST"], endpoint="test_sqlite_endpoint")
def test_sqlite_connection():
    """Test SQLite database connection and return table information"""
    print("🔍 test-sqlite route called")  # Debug log
    
    try:
        if 'sqlite_file' not in request.files:
            print("❌ No sqlite_file in request.files")
            return jsonify({
                'success': False,
                'error': 'No SQLite file provided'
            })
        
        sqlite_file = request.files['sqlite_file']
        print(f"📁 SQLite file: {sqlite_file.filename}")
        
        if sqlite_file.filename == '':
            print("❌ Empty filename")
            return jsonify({
                'success': False,
                'error': 'No file selected'
            })
        
        # Ensure upload folder exists
        os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
        
        # Save the uploaded file temporarily
        temp_path = os.path.join(app.config['UPLOAD_FOLDER'], 'temp_' + sqlite_file.filename)
        print(f"💾 Saving to: {temp_path}")
        
        try:
            sqlite_file.save(temp_path)
            print("✅ File saved successfully")
            
            # Verify the file is a valid SQLite database
            if not os.path.exists(temp_path) or os.path.getsize(temp_path) == 0:
                raise Exception("File was not saved properly or is empty")
            
        except Exception as save_error:
            print(f"❌ File save error: {save_error}")
            return jsonify({
                'success': False,
                'error': f'Failed to save file: {str(save_error)}'
            })
        
        try:
            # Test connection and get table info
            print("🔌 Connecting to SQLite database...")
            conn = sqlite3.connect(temp_path)
            print("✅ Database connection successful")
            
            # Test that it's a valid SQLite database
            cursor = conn.cursor()
            cursor.execute("SELECT sqlite_version()")
            version = cursor.fetchone()
            print(f"✅ SQLite version: {version[0] if version else 'Unknown'}")
            
            # Get all tables
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
            tables_result = cursor.fetchall()
            tables = [row[0] for row in tables_result if row[0] and not row[0].startswith('sqlite_')]
            print(f"📋 Found tables: {tables}")
            
            # Get column info for each table (limit to first 10 for performance)
            table_info = {}
            for table in tables[:10]:
                try:
                    cursor.execute(f"PRAGMA table_info({table})")
                    columns_result = cursor.fetchall()
                    columns = [row[1] for row in columns_result]
                    table_info[table] = columns
                    print(f"📊 Table {table}: {len(columns)} columns")
                except Exception as e:
                    print(f"❌ Error getting info for table {table}: {e}")
                    table_info[table] = []
            
            conn.close()
            
            # Clean up temp file
            try:
                os.remove(temp_path)
                print("🗑️ Temp file cleaned up")
            except:
                pass
            
            response_data = {
                'success': True,
                'tables': tables,
                'table_info': table_info,
                'message': f'Successfully connected to SQLite database with {len(tables)} tables'
            }
            print(f"✅ Returning success response with {len(tables)} tables")
            
            # Test JSON serialization
            try:
                json_test = jsonify(response_data)
                return json_test
            except Exception as json_error:
                print(f"❌ JSON serialization error: {json_error}")
                return jsonify({
                    'success': False,
                    'error': f'JSON serialization failed: {str(json_error)}'
                })
            
        except Exception as e:
            # Clean up temp file on error
            try:
                os.remove(temp_path)
            except:
                pass
            
            print(f"❌ Database connection error: {e}")
            return jsonify({
                'success': False,
                'error': f'Database connection failed: {str(e)}'
            })
            
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        return jsonify({
            'success': False,
            'error': f'Unexpected error: {str(e)}'
        })

# Fix the duplicate enhance_model route issue
@app.route("/enhance_model_action", methods=["POST"])
def enhance_model_action_route():
    """Separate route for model enhancement to avoid conflicts"""
    return enhance_model_action()

# Fix the churn_prediction route to check if churn_scaler is None
@app.route("/api/churn_prediction_fixed", methods=["POST"])
def churn_prediction_fixed():
    """API endpoint for churn prediction - fixed version"""
    try:
        data = request.json
        r = data.get('recency')
        f = data.get('frequency')
        m = data.get('monetary')
        
        if r is None or f is None or m is None:
            return jsonify({"error": "Missing RFM values"}), 400
        
        if churn_model is None or churn_scaler is None:
            return jsonify({"error": "Churn model not loaded"}), 503
        
        X = np.array([[r, f, m]])
        X_scaled = churn_scaler.transform(X)
        
        prediction = int(churn_model.predict(X_scaled)[0])
        probability = float(churn_model.predict_proba(X_scaled)[0][1])
        
        return jsonify({
            "churn_prediction": prediction,
            "churn_probability": probability,
            "risk_level": "High" if probability > 0.7 else "Medium" if probability > 0.3 else "Low",
            "recommendation": "Immediate intervention needed" if probability > 0.7 else "Monitor closely" if probability > 0.3 else "Low risk - maintain engagement"
        })
        
    except Exception as e:
        return jsonify({"error": str(e)}), 500

def get_local_ip():
    """Return a reasonable guess of the current local IP address."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.settimeout(1.0)
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except Exception:
        return "127.0.0.1"

if __name__ == "__main__":
    print("\n" + "="*60)
    print("🚀 Customer Segmentation System Starting...")
    print("="*60)
    print(f"📁 Base Directory: {BASE_DIR}")
    print(f"📁 Upload Folder: {UPLOAD_FOLDER}")
    print(f"📁 Artifacts Folder: {ART_DIR}")
    print(f"📁 Static Folder: {PLOT_FOLDER}")
    print(f"📊 Customers loaded: {len(rfm) if not rfm.empty else 0}")
    print(f"🤖 Model loaded: {model_pipe is not None}")
    print(f"🔢 KMeans loaded: {kmeans is not None}")
    print(f"📈 Churn model loaded: {churn_model is not None}")
    
    metrics = load_consistent_metrics()
    if metrics:
        print(f"📊 Consistent Accuracy: {metrics['accuracy']*100:.2f}%")
        print(f"📊 Consistent Precision: {metrics['precision']*100:.2f}%")
        print(f"📊 Consistent Recall: {metrics['recall']*100:.2f}%")
    else:
        print("⚠️ No consistent metrics found")

    print("=" * 60)
    print("🚀 Starting Flask development server...")
    print("=" * 60)

    ip = get_local_ip()
    port = 5000

    print("\n🌐 Access URLs:")
    print(f"👉 Local   : http://127.0.0.1:{port}")
    print(f"👉 Network : http://{ip}:{port}  (Wi-Fi / LAN)")
    print("⚠️  Development mode only\n")

    app.run(host="0.0.0.0", port=port, debug=True)
