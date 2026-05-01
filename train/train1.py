
# import pandas as pd
# import numpy as np
# import joblib
# import json
# from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
# from sklearn.preprocessing import StandardScaler, PowerTransformer
# from sklearn.svm import SVC
# from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
# from sklearn.linear_model import LogisticRegression
# from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, accuracy_score
# from sklearn.pipeline import Pipeline
# from sklearn.cluster import KMeans
# import matplotlib.pyplot as plt
# import seaborn as sns
# import os

# from flask import Flask, render_template
# # import your_training_module  # if you have separate training code

# app = Flask(__name__)
# # Create artifacts directory if it doesn't exist
# ART_DIR = "artifacts"
# os.makedirs(ART_DIR, exist_ok=True)

# def load_and_preprocess_data():
#     """Load and preprocess the RFM data"""
#     # Since we don't have the raw data, let's work with the existing RFM features
#     rfm = pd.read_csv(os.path.join(ART_DIR, "rfm_features.csv"))

#     print(f"Original data shape: {rfm.shape}")
#     print("Data info:")
#     print(rfm.info())

#     return rfm


# def create_enhanced_features(rfm_data):
#     """Create additional features to improve model performance"""
#     df = rfm_data.copy()

#     # Log transformations to handle skewness
#     df['log_Frequency'] = np.log1p(df['Frequency'])
#     df['log_Monetary'] = np.log1p(df['Monetary'] + 1 - df['Monetary'].min())

#     # Ratio features
#     df['Monetary_per_Frequency'] = df['Monetary'] / (df['Frequency'] + 1)
#     df['Recency_ratio'] = df['Recency'] / (df['Recency'].max() + 1)

#     # Interaction features
#     df['RF_Interaction'] = df['Recency'] * df['Frequency']
#     df['RM_Interaction'] = df['Recency'] * df['Monetary']
#     df['FM_Interaction'] = df['Frequency'] * df['Monetary']

#     # Percentile features
#     df['Recency_percentile'] = df['Recency'].rank(pct=True)
#     df['Frequency_percentile'] = df['Frequency'].rank(pct=True)
#     df['Monetary_percentile'] = df['Monetary'].rank(pct=True)

#     # Remove any infinite values
#     df = df.replace([np.inf, -np.inf], np.nan).dropna()

#     return df

# def find_optimal_clusters(rfm_features, max_clusters=10):
#     """Find optimal number of clusters using elbow method"""
#     wcss = []
#     features_for_clustering = rfm_features[['Recency', 'Frequency', 'Monetary']].values

#     for i in range(1, max_clusters + 1):
#         kmeans = KMeans(n_clusters=i, random_state=42, n_init=10)
#         kmeans.fit(features_for_clustering)
#         wcss.append(kmeans.inertia_)

#     # Plot elbow curve
#     plt.figure(figsize=(10, 6))
#     plt.plot(range(1, max_clusters + 1), wcss, marker='o')
#     plt.title('Elbow Method for Optimal Clusters')
#     plt.xlabel('Number of clusters')
#     plt.ylabel('WCSS')
#     plt.savefig(os.path.join(ART_DIR, 'elbow_method.png'))
#     plt.close()

#     # Find the elbow point
#     differences = [wcss[i-1] - wcss[i] for i in range(1, len(wcss))]
#     optimal_clusters = differences.index(max(differences)) + 2

#     print(f"Optimal number of clusters: {optimal_clusters}")
#     return optimal_clusters

# def train_improved_models():
#     """Train improved models with better feature engineering and hyperparameter tuning"""

#     # Load and preprocess data
#     rfm_data = load_and_preprocess_data()

#     # Create enhanced features
#     enhanced_rfm = create_enhanced_features(rfm_data)

#     # Use original features for clustering
#     X_cluster = enhanced_rfm[['Recency', 'Frequency', 'Monetary']].values

#     # Find optimal number of clusters but ensure at least 4 to avoid extreme imbalance
#     optimal_clusters = find_optimal_clusters(enhanced_rfm)
#     min_clusters = max(4, optimal_clusters)  # Force at least 4 clusters for better balance

#     # Perform clustering
#     kmeans = KMeans(n_clusters=min_clusters, random_state=42, n_init=20)
#     clusters = kmeans.fit_predict(X_cluster)
#     enhanced_rfm['Cluster'] = clusters

#     print(f"Cluster distribution: {np.bincount(clusters)}")

#     # Check if we have enough samples in each cluster
#     cluster_counts = np.bincount(clusters)
#     valid_clusters = [i for i, count in enumerate(cluster_counts) if count > 5]  # At least 5 samples per cluster

#     if len(valid_clusters) < 2:
#         print("Warning: Not enough clusters with sufficient samples. Using optimal_clusters instead.")
#         kmeans = KMeans(n_clusters=optimal_clusters, random_state=42, n_init=20)
#         clusters = kmeans.fit_predict(X_cluster)
#         enhanced_rfm['Cluster'] = clusters
#         min_clusters = optimal_clusters
#         print(f"New cluster distribution: {np.bincount(clusters)}")

#     # Prepare features for classification
#     feature_columns = ['Recency', 'Frequency', 'Monetary', 'log_Frequency', 'log_Monetary',
#                       'Monetary_per_Frequency', 'Recency_ratio', 'RF_Interaction',
#                       'RM_Interaction', 'FM_Interaction', 'Recency_percentile',
#                       'Frequency_percentile', 'Monetary_percentile']

#     # Use only columns that exist
#     available_features = [col for col in feature_columns if col in enhanced_rfm.columns]
#     X = enhanced_rfm[available_features]
#     y = enhanced_rfm['Cluster']

#     # Check class distribution and remove classes with too few samples
#     class_counts = np.bincount(y)
#     valid_classes = [i for i, count in enumerate(class_counts) if count >= 10]  # At least 10 samples per class

#     if len(valid_classes) < 2:
#         print("Error: Not enough classes with sufficient samples for classification.")
#         return None, None, None, None

#     # Filter data to only include valid classes
#     valid_indices = [i for i, label in enumerate(y) if label in valid_classes]
#     X = X.iloc[valid_indices]
#     y = y.iloc[valid_indices]

#     # Reindex labels to be consecutive
#     label_mapping = {old_label: new_label for new_label, old_label in enumerate(valid_classes)}
#     y = y.map(label_mapping)

#     # Split data
#     X_train, X_test, y_train, y_test = train_test_split(
#         X, y, test_size=0.2, random_state=42, stratify=y
#     )

#     print(f"Training shape: {X_train.shape}, Test shape: {X_test.shape}")
#     print(f"Final class distribution: {np.bincount(y)}")
#     print(f"Training class distribution: {np.bincount(y_train)}")

#     # Define models to try
#     models = {
#         'RandomForest': RandomForestClassifier(random_state=42, class_weight='balanced'),
#         'GradientBoosting': GradientBoostingClassifier(random_state=42),
#         'SVM': SVC(random_state=42, probability=True, class_weight='balanced'),
#         'LogisticRegression': LogisticRegression(random_state=42, class_weight='balanced', max_iter=1000)
#     }

#     # Hyperparameter grids
#     param_grids = {
#         'RandomForest': {
#             'model__n_estimators': [50, 100],
#             'model__max_depth': [None, 10],
#             'model__min_samples_split': [2, 5]
#         },
#         'GradientBoosting': {
#             'model__n_estimators': [50, 100],
#             'model__learning_rate': [0.01, 0.1],
#             'model__max_depth': [3, 5]
#         },
#         'SVM': {
#             'model__C': [0.1, 1],
#             'model__gamma': ['scale']
#         },
#         'LogisticRegression': {
#             'model__C': [0.1, 1],
#             'model__solver': ['liblinear']
#         }
#     }

#     best_model = None
#     best_score = 0
#     results = {}

#     # Train and evaluate each model
#     for name, model in models.items():
#         print(f"\n=== Training {name} ===")

#         # Create pipeline
#         pipeline = Pipeline([
#             ('scaler', StandardScaler()),
#             ('model', model)
#         ])

#         # Grid search
#         grid_search = GridSearchCV(
#             pipeline,
#             param_grids[name],
#             cv=3,  # Reduced CV folds for stability
#             scoring='accuracy',
#             n_jobs=-1,
#             verbose=1
#         )

#         grid_search.fit(X_train, y_train)

#         # Best model
#         best_pipeline = grid_search.best_estimator_
#         y_pred = best_pipeline.predict(X_test)
#         y_proba = best_pipeline.predict_proba(X_test)

#         # Calculate metrics
#         accuracy = accuracy_score(y_test, y_pred)

#         # Handle ROC AUC calculation safely
#         n_classes = len(np.unique(y_test))
#         try:
#             if n_classes == 2:
#                 if len(np.unique(y_test)) == 2 and min(np.bincount(y_test)) > 1:
#                     roc_auc = roc_auc_score(y_test, y_proba[:, 1])
#                 else:
#                     roc_auc = 0.5
#                     print("Warning: Not enough samples for reliable binary ROC AUC")
#             else:
#                 roc_auc = roc_auc_score(y_test, y_proba, multi_class='ovr')
#         except Exception as e:
#             print(f"ROC AUC calculation failed: {e}")
#             roc_auc = 0.5

#         print(f"Best params: {grid_search.best_params_}")
#         print(f"Accuracy: {accuracy:.4f}")
#         print(f"ROC AUC: {roc_auc:.4f}")
#         print("Classification Report:")
#         print(classification_report(y_test, y_pred))

#         results[name] = {
#             'model': best_pipeline,
#             'accuracy': accuracy,
#             'roc_auc': roc_auc,
#             'best_params': grid_search.best_params_
#         }

#         # Update best model
#         if accuracy > best_score:
#             best_score = accuracy
#             best_model = best_pipeline

#     # Save the best model
#     joblib.dump(best_model, os.path.join(ART_DIR, "improved_classifier.pkl"))
#     joblib.dump(kmeans, os.path.join(ART_DIR, "improved_kmeans.pkl"))

#     # Save enhanced RFM data
#     enhanced_rfm.to_csv(os.path.join(ART_DIR, "enhanced_rfm_features.csv"), index=False)

#     # Create segment names
#     segment_names = {str(i): f"Segment_{i+1}" for i in range(min_clusters)}
#     with open(os.path.join(ART_DIR, "improved_segment_names.json"), 'w') as f:
#         json.dump(segment_names, f)

#     print(f"\n=== Best Model ===")
#     best_model_name = [name for name, result in results.items()
#                       if result['accuracy'] == best_score][0]
#     print(f"Model: {best_model_name}")
#     print(f"Accuracy: {best_score:.4f}")
#     print(f"ROC AUC: {results[best_model_name]['roc_auc']:.4f}")

#     return best_model, kmeans, enhanced_rfm, results

# def analyze_feature_importance(model, X_data):
#     """Analyze and plot feature importance using the actual training data features"""
#     if hasattr(model.named_steps['model'], 'feature_importances_'):
#         # Get the actual feature names from the training data
#         feature_names = X_data.columns.tolist()
#         importances = model.named_steps['model'].feature_importances_

#         # Ensure we have the same number of features and importances
#         if len(feature_names) != len(importances):
#             print(f"Warning: Feature names ({len(feature_names)}) and importances ({len(importances)}) length mismatch")
#             # Use the minimum length to avoid errors
#             min_length = min(len(feature_names), len(importances))
#             feature_names = feature_names[:min_length]
#             importances = importances[:min_length]

#         feature_imp = pd.DataFrame({
#             'feature': feature_names,
#             'importance': importances
#         }).sort_values('importance', ascending=False)

#         plt.figure(figsize=(10, 8))
#         sns.barplot(x='importance', y='feature', data=feature_imp.head(10))
#         plt.title('Top 10 Feature Importances')
#         plt.tight_layout()
#         plt.savefig(os.path.join(ART_DIR, 'feature_importance.png'))
#         plt.close()

#         print("Top 10 Features:")
#         print(feature_imp.head(10))

#         return feature_imp
#     else:
#         print("Model does not have feature_importances_ attribute")
#         return None

# def compare_with_original_model():
#     """Compare new model performance with original"""
#     try:
#         # Load original model and data
#         original_svm = joblib.load(os.path.join(ART_DIR, "svm_hybrid_pipeline.pkl"))
#         original_rfm = pd.read_csv(os.path.join(ART_DIR, "rfm_features.csv"))
#         original_kmeans = joblib.load(os.path.join(ART_DIR, "kmeans_model.pkl"))

#         # Get original predictions
#         X_original = original_rfm[['Recency', 'Frequency', 'Monetary']].values
#         y_original_true = original_kmeans.predict(X_original)
#         y_original_pred = original_svm.predict(X_original)
#         original_accuracy = accuracy_score(y_original_true, y_original_pred)

#         print(f"\n=== Model Comparison ===")
#         print(f"Original Model Accuracy: {original_accuracy:.4f}")

#         return original_accuracy
#     except Exception as e:
#         print(f"Error loading original model: {e}")
#         return 0.0

# if __name__ == "__main__":
#     print("Starting improved model training...")

#     # Compare with original model first
#     original_accuracy = compare_with_original_model()

#     # Train improved models
#     best_model, kmeans, enhanced_rfm, results = train_improved_models()

#     if best_model is not None:
#         # Analyze feature importance if available - use the actual training data features
#         # Get the features used for training (excluding Cluster and CustomerID if present)
#         training_features = enhanced_rfm.columns.tolist()
#         training_features = [f for f in training_features if f not in ['CustomerID', 'Cluster']]

#         # Filter to only include features that were actually used in the model
#         feature_imp = analyze_feature_importance(best_model, enhanced_rfm[training_features])

#         print("\n=== Training Complete ===")
#         print("Saved files:")
#         print("- improved_classifier.pkl")
#         print("- improved_kmeans.pkl")
#         print("- enhanced_rfm_features.csv")
#         print("- improved_segment_names.json")
#         print("- feature_importance.png")
#         print("- elbow_method.png")

#         # Compare with original model
#         if original_accuracy > 0:
#             best_accuracy = max([result['accuracy'] for result in results.values()])
#             improvement = best_accuracy - original_accuracy
#             print(f"\nImprovement over original model: {improvement:.4f} ({improvement*100:.2f}%)")

#     else:
#         print("\n=== Training Failed ===")
#         print("Not enough valid classes for classification.")
# def generate_additional_plots(enhanced_rfm, results):
#     """Generate additional plots for the web dashboard"""

#     # 1. Cluster distribution plot - FIXED
#     plt.figure(figsize=(10, 6))
#     cluster_counts = enhanced_rfm['Cluster'].value_counts().sort_index()
#     sns.barplot(x=cluster_counts.index, y=cluster_counts.values,
#                 hue=cluster_counts.index, palette='viridis', legend=False)
#     plt.title('Customer Cluster Distribution')
#     plt.xlabel('Cluster')
#     plt.ylabel('Number of Customers')
#     plt.xticks(rotation=45)
#     plt.tight_layout()
#     plt.savefig(os.path.join(ART_DIR, 'cluster_distribution.png'))
#     plt.close()

#     # 2. 3D Scatter plot (if we have enough clusters)
#     if len(cluster_counts) >= 3:
#         fig = plt.figure(figsize=(12, 8))
#         ax = fig.add_subplot(111, projection='3d')

#         colors = plt.cm.viridis(np.linspace(0, 1, len(cluster_counts)))

#         for cluster, color in zip(cluster_counts.index, colors):
#             cluster_data = enhanced_rfm[enhanced_rfm['Cluster'] == cluster]
#             ax.scatter(cluster_data['Recency'],
#                       cluster_data['Frequency'],
#                       cluster_data['Monetary'],
#                       c=[color], label=f'Cluster {cluster}', alpha=0.7)

#         ax.set_xlabel('Recency')
#         ax.set_ylabel('Frequency')
#         ax.set_zlabel('Monetary')
#         ax.set_title('3D RFM Clusters Visualization')
#         ax.legend()
#         plt.savefig(os.path.join(ART_DIR, 'rfm_scatter.png'))
#         plt.close()

#     # 3. Save model information
#     best_model_name = max(results.items(), key=lambda x: x[1]['accuracy'])[0]
#     model_info = {
#         'accuracy': float(results[best_model_name]['accuracy']),  # Convert to float for JSON
#         'roc_auc': float(results[best_model_name]['roc_auc']),    # Convert to float for JSON
#         'clusters': int(len(cluster_counts)),                     # Convert to int for JSON
#         'best_model': best_model_name,
#         'timestamp': pd.Timestamp.now().isoformat()
#     }

#     with open(os.path.join(ART_DIR, 'model_info.json'), 'w') as f:
#         json.dump(model_info, f, indent=2)
# def compare_with_original_model():
#     """Compare new model performance with original"""
#     try:
#         # Load original model and data
#         original_svm = joblib.load(os.path.join(ART_DIR, "svm_hybrid_pipeline.pkl"))
#         original_rfm = pd.read_csv(os.path.join(ART_DIR, "rfm_features.csv"))
#         original_kmeans = joblib.load(os.path.join(ART_DIR, "kmeans_model.pkl"))

#         # Get original predictions - use the same features as training
#         X_original = original_rfm[['Recency', 'Frequency', 'Monetary']].values

#         # Make sure we scale the data the same way the original model was trained
#         if hasattr(original_svm, 'named_steps') and 'scaler' in original_svm.named_steps:
#             X_original_scaled = original_svm.named_steps['scaler'].transform(X_original)
#             y_original_pred = original_svm.named_steps['model'].predict(X_original_scaled)
#         else:
#             y_original_pred = original_svm.predict(X_original)

#         y_original_true = original_kmeans.predict(X_original)
#         original_accuracy = accuracy_score(y_original_true, y_original_pred)

#         print(f"\n=== Model Comparison ===")
#         print(f"Original Model Accuracy: {original_accuracy:.4f}")

#         return original_accuracy
#     except Exception as e:
#         print(f"Error loading original model: {e}")
#         return 0.0

# @app.route("/index")
# @app.route("/")
# def index():
#     return render_template("index.html")

# if __name__ == "__main__":
#     app.run(debug=True, host="127.0.0.1", port=5000)
# #---upate----------------------------------------------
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
from flask import Flask, render_template, jsonify
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

app = Flask(__name__)
# Create artifacts directory if it doesn't exist
ART_DIR = "artifacts"
os.makedirs(ART_DIR, exist_ok=True)

def load_and_preprocess_data():
    """Load and preprocess the RFM data"""
    try:
        rfm = pd.read_csv(os.path.join(ART_DIR, "rfm_features.csv"))
        print(f"Original data shape: {rfm.shape}")
        print("Data info:")
        print(rfm.info())
        return rfm
    except FileNotFoundError:
        print("RFM features file not found. Creating sample data for demonstration.")
        # Create sample data for demonstration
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

    # Log transformations to handle skewness
    df['log_Frequency'] = np.log1p(df['Frequency'])
    df['log_Monetary'] = np.log1p(df['Monetary'] + 1 - df['Monetary'].min())

    # Ratio features
    df['Monetary_per_Frequency'] = df['Monetary'] / (df['Frequency'] + 1)
    df['Recency_ratio'] = df['Recency'] / (df['Recency'].max() + 1)

    # Interaction features
    df['RF_Interaction'] = df['Recency'] * df['Frequency']
    df['RM_Interaction'] = df['Recency'] * df['Monetary']
    df['FM_Interaction'] = df['Frequency'] * df['Monetary']

    # Percentile features
    df['Recency_percentile'] = df['Recency'].rank(pct=True)
    df['Frequency_percentile'] = df['Frequency'].rank(pct=True)
    df['Monetary_percentile'] = df['Monetary'].rank(pct=True)

    # Remove any infinite values
    df = df.replace([np.inf, -np.inf], np.nan).dropna()

    return df

def calculate_cluster_metrics(X, labels):
    """Calculate various cluster validation metrics"""
    metrics = {}

    try:
        metrics['silhouette_score'] = silhouette_score(X, labels)
    except:
        metrics['silhouette_score'] = None

    try:
        metrics['calinski_harabasz_score'] = calinski_harabasz_score(X, labels)
    except:
        metrics['calinski_harabasz_score'] = None

    try:
        metrics['davies_bouldin_score'] = davies_bouldin_score(X, labels)
    except:
        metrics['davies_bouldin_score'] = None

    return metrics

def find_optimal_clusters(rfm_features, max_clusters=10):
    """Find optimal number of clusters using multiple methods"""
    wcss = []
    silhouette_scores = []
    calinski_scores = []
    davies_scores = []

    features_for_clustering = rfm_features[['Recency', 'Frequency', 'Monetary']].values
    features_scaled = StandardScaler().fit_transform(features_for_clustering)

    for i in range(2, max_clusters + 1):
        kmeans = KMeans(n_clusters=i, random_state=42, n_init=10)
        clusters = kmeans.fit_predict(features_scaled)

        wcss.append(kmeans.inertia_)

        # Calculate validation metrics
        metrics = calculate_cluster_metrics(features_scaled, clusters)
        silhouette_scores.append(metrics['silhouette_score'])
        calinski_scores.append(metrics['calinski_harabasz_score'])
        davies_scores.append(metrics['davies_bouldin_score'])

    # Find optimal clusters using different methods
    # Elbow method
    differences = [wcss[i-1] - wcss[i] for i in range(1, len(wcss))]
    elbow_clusters = differences.index(max(differences)) + 3  # +2 for starting at 2, +1 for index

    # Silhouette method
    silhouette_clusters = silhouette_scores.index(max(silhouette_scores)) + 2

    # Calinski-Harabasz method (higher is better)
    calinski_clusters = calinski_scores.index(max(calinski_scores)) + 2

    # Davies-Bouldin method (lower is better)
    davies_clusters = davies_scores.index(min(davies_scores)) + 2

    # Plot comparison
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))

    # Elbow plot
    ax1.plot(range(2, max_clusters + 1), wcss, marker='o')
    ax1.set_title('Elbow Method')
    ax1.set_xlabel('Number of clusters')
    ax1.set_ylabel('WCSS')
    ax1.axvline(x=elbow_clusters, color='r', linestyle='--', alpha=0.7)

    # Silhouette plot
    ax2.plot(range(2, max_clusters + 1), silhouette_scores, marker='o')
    ax2.set_title('Silhouette Score')
    ax2.set_xlabel('Number of clusters')
    ax2.set_ylabel('Silhouette Score')
    ax2.axvline(x=silhouette_clusters, color='r', linestyle='--', alpha=0.7)

    # Calinski-Harabasz plot
    ax3.plot(range(2, max_clusters + 1), calinski_scores, marker='o')
    ax3.set_title('Calinski-Harabasz Score')
    ax3.set_xlabel('Number of clusters')
    ax3.set_ylabel('Calinski-Harabasz Score')
    ax3.axvline(x=calinski_clusters, color='r', linestyle='--', alpha=0.7)

    # Davies-Bouldin plot
    ax4.plot(range(2, max_clusters + 1), davies_scores, marker='o')
    ax4.set_title('Davies-Bouldin Score')
    ax4.set_xlabel('Number of clusters')
    ax4.set_ylabel('Davies-Bouldin Score')
    ax4.axvline(x=davies_clusters, color='r', linestyle='--', alpha=0.7)

    plt.tight_layout()
    plt.savefig(os.path.join(ART_DIR, 'cluster_validation_metrics.png'))
    plt.close()

    print(f"Optimal clusters by different methods:")
    print(f"Elbow method: {elbow_clusters}")
    print(f"Silhouette method: {silhouette_clusters}")
    print(f"Calinski-Harabasz method: {calinski_clusters}")
    print(f"Davies-Bouldin method: {davies_clusters}")

    # Choose the most common optimal cluster count
    cluster_counts = [elbow_clusters, silhouette_clusters, calinski_clusters, davies_clusters]
    optimal_clusters = max(set(cluster_counts), key=cluster_counts.count)

    print(f"Selected optimal clusters: {optimal_clusters}")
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
    optimal_clusters = max(3, min(optimal_clusters, 8))  # Reasonable range

    # Perform clustering
    kmeans = KMeans(n_clusters=optimal_clusters, random_state=42, n_init=20)
    clusters = kmeans.fit_predict(X_cluster_scaled)
    enhanced_rfm['Cluster'] = clusters

    # Calculate cluster validation metrics
    cluster_metrics = calculate_cluster_metrics(X_cluster_scaled, clusters)
    print("Cluster Validation Metrics:")
    for metric, value in cluster_metrics.items():
        print(f"{metric}: {value}")

    # Save cluster metrics
    with open(os.path.join(ART_DIR, 'cluster_metrics.json'), 'w') as f:
        json.dump(cluster_metrics, f, indent=2)

    print(f"Cluster distribution: {np.bincount(clusters)}")

    # Prepare features for classification
    feature_columns = ['Recency', 'Frequency', 'Monetary', 'log_Frequency', 'log_Monetary',
                      'Monetary_per_Frequency', 'Recency_ratio', 'RF_Interaction',
                      'RM_Interaction', 'FM_Interaction', 'Recency_percentile',
                      'Frequency_percentile', 'Monetary_percentile']

    available_features = [col for col in feature_columns if col in enhanced_rfm.columns]
    X = enhanced_rfm[available_features]
    y = enhanced_rfm['Cluster']

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"Training shape: {X_train.shape}, Test shape: {X_test.shape}")
    print(f"Class distribution: {np.bincount(y)}")

    # Define models
    models = {
        'RandomForest': RandomForestClassifier(random_state=42, class_weight='balanced'),
        'GradientBoosting': GradientBoostingClassifier(random_state=42),
        'SVM': SVC(random_state=42, probability=True, class_weight='balanced'),
        'LogisticRegression': LogisticRegression(random_state=42, class_weight='balanced', max_iter=1000)
    }

    # Hyperparameter grids with correct pipeline naming
    param_grids = {
        'RandomForest': {
            'model__n_estimators': [100, 200],
            'model__max_depth': [None, 10, 20],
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
            'model__solver': ['liblinear', 'saga']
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
            cv=5,
            scoring='accuracy',
            n_jobs=-1,
            verbose=1
        )

        grid_search.fit(X_train, y_train)
        best_pipeline = grid_search.best_estimator_
        y_pred = best_pipeline.predict(X_test)
        y_proba = best_pipeline.predict_proba(X_test)

        accuracy = accuracy_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_proba, multi_class='ovr')

        print(f"Best params: {grid_search.best_params_}")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"ROC AUC: {roc_auc:.4f}")

        results[name] = {
            'model': best_pipeline,
            'accuracy': accuracy,
            'roc_auc': roc_auc,
            'best_params': grid_search.best_params_,
            'classification_report': classification_report(y_test, y_pred, output_dict=True)
        }

        if accuracy > best_score:
            best_score = accuracy
            best_model = best_pipeline

    # Save models and results
    joblib.dump(best_model, os.path.join(ART_DIR, "improved_classifier.pkl"))
    joblib.dump(kmeans, os.path.join(ART_DIR, "improved_kmeans.pkl"))
    enhanced_rfm.to_csv(os.path.join(ART_DIR, "enhanced_rfm_features.csv"), index=False)

    # Save results
    with open(os.path.join(ART_DIR, 'training_results.json'), 'w') as f:
        json.dump(results, f, indent=2, default=str)

    return best_model, kmeans, enhanced_rfm, results, cluster_metrics

@app.route("/comparison")
def comparison():
    """Comparison page showing model performance and cluster validation"""
    try:
        # Load results
        with open(os.path.join(ART_DIR, 'training_results.json'), 'r') as f:
            results = json.load(f)

        with open(os.path.join(ART_DIR, 'cluster_metrics.json'), 'r') as f:
            cluster_metrics = json.load(f)

        # Prepare data for visualization
        model_names = list(results.keys())
        accuracies = [results[name]['accuracy'] for name in model_names]
        roc_aucs = [results[name]['roc_auc'] for name in model_names]

        # Create comparison charts
        fig = make_subplots(rows=2, cols=2,
                           subplot_titles=('Model Accuracy Comparison',
                                         'Model ROC AUC Comparison',
                                         'Cluster Validation Metrics',
                                         'Best Model Parameters'))

        # Accuracy comparison
        fig.add_trace(go.Bar(x=model_names, y=accuracies, name='Accuracy'), row=1, col=1)

        # ROC AUC comparison
        fig.add_trace(go.Bar(x=model_names, y=roc_aucs, name='ROC AUC'), row=1, col=2)

        # Cluster metrics
        cluster_metric_names = list(cluster_metrics.keys())
        cluster_metric_values = list(cluster_metrics.values())
        fig.add_trace(go.Bar(x=cluster_metric_names, y=cluster_metric_values, name='Cluster Metrics'), row=2, col=1)

        # Find best model
        best_model_name = max(results.items(), key=lambda x: x[1]['accuracy'])[0]
        best_params = results[best_model_name]['best_params']

        # Convert parameters to string for display
        param_text = "<br>".join([f"{k}: {v}" for k, v in best_params.items()])
        fig.add_annotation(text=f"Best Model: {best_model_name}<br>{param_text}",
                          xref="paper", yref="paper",
                          x=0.5, y=0.1, showarrow=False, row=2, col=2)

        fig.update_layout(height=800, showlegend=False, title_text="Model Comparison Dashboard")

        # Save the plot
        fig.write_html(os.path.join(ART_DIR, "comparison_dashboard.html"))

        return render_template("comparison.html",
                             results=results,
                             cluster_metrics=cluster_metrics,
                             plot_exists=True)

    except FileNotFoundError:
        return render_template("comparison.html",
                             error="No comparison data available. Please train models first.")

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
            'cluster_metrics': cluster_metrics
        })
    except FileNotFoundError:
        return jsonify({'error': 'Data not available'})

if __name__ == "__main__":
    print("Starting improved model training...")

    # Train models and get results
    best_model, kmeans, enhanced_rfm, results, cluster_metrics = train_improved_models()

    # Generate comparison dashboard
    app.run(debug=True, host="127.0.0.1", port=5000)
