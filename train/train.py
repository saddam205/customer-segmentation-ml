import pandas as pd
import numpy as np
import joblib
import json
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler, PowerTransformer
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
import matplotlib.pyplot as plt
import seaborn as sns
import os
from flask import Flask, render_template, jsonify, send_from_directory
import plotly.graph_objects as go
from plotly.subplots import make_subplots

app = Flask(__name__)
# Create artifacts directory if it doesn't exist
ART_DIR = "artifacts"
os.makedirs(ART_DIR, exist_ok=True)

# Serve static files from artifacts directory
@app.route('/artifacts/<path:filename>')
def serve_artifacts(filename):
    return send_from_directory(ART_DIR, filename)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/comparison")
def comparison():
    """Comparison page showing model performance and cluster validation"""
    try:
        # Load results
        with open(os.path.join(ART_DIR, 'training_results.json'), 'r') as f:
            results = json.load(f)

        with open(os.path.join(ART_DIR, 'cluster_metrics.json'), 'r') as f:
            cluster_metrics = json.load(f)

        # Load model info if available
        model_info_path = os.path.join(ART_DIR, 'model_info.json')
        model_info = {}
        if os.path.exists(model_info_path):
            with open(model_info_path, 'r') as f:
                model_info = json.load(f)

        return render_template("comparison.html",
                             results=results,
                             cluster_metrics=cluster_metrics,
                             model_info=model_info,
                             plot_exists=True)

    except FileNotFoundError as e:
        return render_template("comparison.html",
                             error=f"No comparison data available. Please train models first. Error: {str(e)}")

@app.route("/api/comparison-data")
def api_comparison_data():
    """API endpoint for comparison data"""
    try:
        with open(os.path.join(ART_DIR, 'training_results.json'), 'r') as f:
            results = json.load(f)

        with open(os.path.join(ART_DIR, 'cluster_metrics.json'), 'r') as f:
            cluster_metrics = json.load(f)

        return jsonify({
            'results': results,
            'cluster_metrics': cluster_metrics,
            'success': True
        })
    except FileNotFoundError as e:
        return jsonify({
            'error': 'Data not available',
            'message': str(e),
            'success': False
        })

def load_and_preprocess_data():
    """Load and preprocess the RFM data"""
    try:
        rfm = pd.read_csv(os.path.join(ART_DIR, "rfm_features.csv"))
        print(f"Original data shape: {rfm.shape}")
        return rfm
    except FileNotFoundError:
        print("RFM features file not found. Creating sample data for demonstration.")
        np.random.seed(42)
        n_samples = 1000
        data = {
            'CustomerID': range(1, n_samples + 1),
            'Recency': np.random.randint(1, 365, n_samples),
            'Frequency': np.random.randint(1, 50, n_samples),
            'Monetary': np.random.exponential(100, n_samples) + 10
        }
        rfm = pd.DataFrame(data)
        rfm.to_csv(os.path.join(ART_DIR, "rfm_features.csv"), index=False)
        return rfm

def create_enhanced_features(rfm_data):
    """Create additional features to improve model performance"""
    df = rfm_data.copy()

    # Log transformations
    df['log_Frequency'] = np.log1p(df['Frequency'])
    df['log_Monetary'] = np.log1p(df['Monetary'] + 1 - df['Monetary'].min())

    # Ratio features
    df['Monetary_per_Frequency'] = df['Monetary'] / (df['Frequency'] + 1)
    df['Recency_ratio'] = df['Recency'] / (df['Recency'].max() + 1)

    # Interaction features
    df['RF_Interaction'] = df['Recency'] * df['Frequency']
    df['RM_Interaction'] = df['Recency'] * df['Monetary']
    df['FM_Interaction'] = df['Frequency'] * df['Monetary']

    # Remove any infinite values
    df = df.replace([np.inf, -np.inf], np.nan).dropna()

    return df

def calculate_cluster_metrics(X, labels):
    """Calculate various cluster validation metrics"""
    metrics = {}

    try:
        if len(np.unique(labels)) > 1:
            metrics['silhouette_score'] = float(silhouette_score(X, labels))
        else:
            metrics['silhouette_score'] = 0.0
    except:
        metrics['silhouette_score'] = 0.0

    try:
        metrics['calinski_harabasz_score'] = float(calinski_harabasz_score(X, labels))
    except:
        metrics['calinski_harabasz_score'] = 0.0

    try:
        metrics['davies_bouldin_score'] = float(davies_bouldin_score(X, labels))
    except:
        metrics['davies_bouldin_score'] = 0.0

    return metrics

def find_optimal_clusters(rfm_features, max_clusters=8):
    """Find optimal number of clusters using multiple methods"""
    wcss = []
    silhouette_scores = []

    features_for_clustering = rfm_features[['Recency', 'Frequency', 'Monetary']].values
    features_scaled = StandardScaler().fit_transform(features_for_clustering)

    for i in range(2, max_clusters + 1):
        kmeans = KMeans(n_clusters=i, random_state=42, n_init=10)
        clusters = kmeans.fit_predict(features_scaled)

        wcss.append(kmeans.inertia_)

        # Calculate validation metrics
        if len(np.unique(clusters)) > 1:
            silhouette_scores.append(silhouette_score(features_scaled, clusters))
        else:
            silhouette_scores.append(0.0)

    # Find optimal clusters
    if silhouette_scores:
        silhouette_clusters = np.argmax(silhouette_scores) + 2
    else:
        silhouette_clusters = 3

    # Use silhouette method as primary
    optimal_clusters = max(2, min(silhouette_clusters, 6))  # Reasonable range

    print(f"Optimal clusters: {optimal_clusters}")
    return optimal_clusters

def train_improved_models():
    """Train improved models with better feature engineering and hyperparameter tuning"""
    # Load and preprocess data
    rfm_data = load_and_preprocess_data()

    # Create enhanced features
    enhanced_rfm = create_enhanced_features(rfm_data)

    # Use original features for clustering
    X_cluster = enhanced_rfm[['Recency', 'Frequency', 'Monetary']].values
    X_cluster_scaled = StandardScaler().fit_transform(X_cluster)

    # Find optimal number of clusters
    optimal_clusters = find_optimal_clusters(enhanced_rfm)

    # Perform clustering
    kmeans = KMeans(n_clusters=optimal_clusters, random_state=42, n_init=20)
    clusters = kmeans.fit_predict(X_cluster_scaled)
    enhanced_rfm['Cluster'] = clusters

    # Calculate cluster validation metrics
    cluster_metrics = calculate_cluster_metrics(X_cluster_scaled, clusters)
    print("Cluster Validation Metrics:")
    for metric, value in cluster_metrics.items():
        print(f"{metric}: {value:.4f}")

    # Save cluster metrics
    with open(os.path.join(ART_DIR, 'cluster_metrics.json'), 'w') as f:
        json.dump(cluster_metrics, f, indent=2)

    print(f"Cluster distribution: {np.bincount(clusters)}")

    # Prepare features for classification
    feature_columns = ['Recency', 'Frequency', 'Monetary', 'log_Frequency', 'log_Monetary',
                      'Monetary_per_Frequency', 'Recency_ratio', 'RF_Interaction',
                      'RM_Interaction', 'FM_Interaction']

    available_features = [col for col in feature_columns if col in enhanced_rfm.columns]
    X = enhanced_rfm[available_features]
    y = enhanced_rfm['Cluster']

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"Training shape: {X_train.shape}, Test shape: {X_test.shape}")
    print(f"Class distribution: {np.bincount(y)}")

    # Define models with convergence fixes
    models = {
        'RandomForest': RandomForestClassifier(random_state=42, class_weight='balanced'),
        'GradientBoosting': GradientBoostingClassifier(random_state=42),
        'SVM': SVC(random_state=42, probability=True, class_weight='balanced'),
        'LogisticRegression': LogisticRegression(
            random_state=42,
            class_weight='balanced',
            max_iter=1000,  # Increased iterations
            solver='liblinear'  # More stable solver
        )
    }

    # Hyperparameter grids
    param_grids = {
        'RandomForest': {
            'model__n_estimators': [100, 200],
            'model__max_depth': [None, 10],
            'model__min_samples_split': [2, 5]
        },
        'GradientBoosting': {
            'model__n_estimators': [100, 200],
            'model__learning_rate': [0.01, 0.1],
            'model__max_depth': [3, 5]
        },
        'SVM': {
            'model__C': [0.1, 1, 10],
            'model__gamma': ['scale', 'auto']
        },
        'LogisticRegression': {
            'model__C': [0.1, 1, 10],
            'model__max_iter': [1000, 2000]  # Allow more iterations
        }
    }

    best_model = None
    best_score = 0
    results = {}

    # Train and evaluate each model
    for name, model in models.items():
        print(f"\n=== Training {name} ===")

        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('model', model)
        ])

        grid_search = GridSearchCV(
            pipeline,
            param_grids[name],
            cv=3,  # Reduced for speed
            scoring='accuracy',
            n_jobs=-1,
            verbose=1
        )

        try:
            grid_search.fit(X_train, y_train)
            best_pipeline = grid_search.best_estimator_
            y_pred = best_pipeline.predict(X_test)
            y_proba = best_pipeline.predict_proba(X_test)

            accuracy = accuracy_score(y_test, y_pred)

            # Handle ROC AUC safely
            try:
                if len(np.unique(y_test)) > 1:
                    roc_auc = roc_auc_score(y_test, y_proba, multi_class='ovr')
                else:
                    roc_auc = 0.5
            except:
                roc_auc = 0.5

            print(f"Best params: {grid_search.best_params_}")
            print(f"Accuracy: {accuracy:.4f}")
            print(f"ROC AUC: {roc_auc:.4f}")

            results[name] = {
                'model': 'trained',
                'accuracy': float(accuracy),
                'roc_auc': float(roc_auc),
                'best_params': grid_search.best_params_
            }

            if accuracy > best_score:
                best_score = accuracy
                best_model = best_pipeline

        except Exception as e:
            print(f"Error training {name}: {str(e)}")
            results[name] = {
                'model': 'failed',
                'accuracy': 0.0,
                'roc_auc': 0.0,
                'error': str(e)
            }

    # Save best model if available
    if best_model is not None:
        joblib.dump(best_model, os.path.join(ART_DIR, "improved_classifier.pkl"))
        joblib.dump(kmeans, os.path.join(ART_DIR, "improved_kmeans.pkl"))

    enhanced_rfm.to_csv(os.path.join(ART_DIR, "enhanced_rfm_features.csv"), index=False)

    # Save results
    with open(os.path.join(ART_DIR, 'training_results.json'), 'w') as f:
        json.dump(results, f, indent=2, default=str)

    # Save model info
    model_info = {
        'best_accuracy': float(best_score) if best_model is not None else 0.0,
        'optimal_clusters': int(optimal_clusters),
        'cluster_metrics': cluster_metrics,
        'timestamp': pd.Timestamp.now().isoformat()
    }

    with open(os.path.join(ART_DIR, 'model_info.json'), 'w') as f:
        json.dump(model_info, f, indent=2)

    return best_model, kmeans, enhanced_rfm, results, cluster_metrics

def generate_additional_plots(enhanced_rfm):
    """Generate additional plots for visualization"""
    try:
        # Cluster distribution
        plt.figure(figsize=(10, 6))
        cluster_counts = enhanced_rfm['Cluster'].value_counts().sort_index()
        plt.bar(cluster_counts.index.astype(str), cluster_counts.values)
        plt.title('Cluster Distribution')
        plt.xlabel('Cluster')
        plt.ylabel('Count')
        plt.savefig(os.path.join(ART_DIR, 'cluster_distribution.png'))
        plt.close()

        return True
    except Exception as e:
        print(f"Error generating plots: {e}")
        return False

@app.route("/train")
def train_models():
    """Endpoint to trigger model training"""
    try:
        best_model, kmeans, enhanced_rfm, results, cluster_metrics = train_improved_models()
        generate_additional_plots(enhanced_rfm)

        return jsonify({
            'success': True,
            'message': 'Models trained successfully',
            'best_accuracy': max([r['accuracy'] for r in results.values()]) if results else 0.0
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'message': f'Training failed: {str(e)}'
        })

if __name__ == "__main__":
    print("Starting Flask server...")
    print("Available routes:")
    print("- / : Home page")
    print("- /comparison : Model comparison dashboard")
    print("- /train : Train models endpoint")
    print("- /api/comparison-data : API for comparison data")

    # Train models on startup (optional)
    # train_improved_models()

    app.run(debug=True, host="127.0.0.1", port=5000)
