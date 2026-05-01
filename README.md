# Hybrid SVM Segmentation (Flask, Dark Mode)

**Accuracy on held-out test (subset build):** TBD in metrics file.

## Run

```bash
pip install -r requirements.txt
python app.py
# open http://localhost:5000
```

Artifacts live in `/mnt/data/hybrid_svm_artifacts`.

# Hybrid SVM Customer Segmentation (Flask + scikit-learn)

A **Flask web app** that demonstrates a **hybrid approach** for customer segmentation using **RFM (Recency, Frequency, Monetary) features**.

The workflow is:

1. Compute RFM metrics from the Online Retail dataset.
2. Apply **KMeans clustering** to generate pseudo-segments.
3. Train an **SVM (RBF kernel)** classifier to predict those segments.
4. Serve predictions through a **Flask web UI** and API.

The app includes a dark-mode web interface, manual RFM prediction, and an evaluation dashboard with classification metrics and plots.

---

## ✨ Features

- Predict customer segment by **Customer ID** (from dataset).
- Predict segment by **manual RFM entry**.
- Evaluation dashboard:
  - Accuracy & classification report
  - Confusion matrix
  - ROC curves
  - Covariance heatmap
- Dark-mode UI (minimal, responsive).
- REST endpoints available for integration.

---

## 📂 Project Structure

flask_app_ml/
├─ app.py # Main Flask app
├─ artifacts/ # Models and features
│ ├─ svm_hybrid_pipeline.pkl
│ ├─ kmeans_model.pkl
│ ├─ rfm_features.csv
│ └─ segment_names.json
├─ templates/
│ ├─ index.html # Main UI
│ └─ evaluation.html # Evaluation dashboard
├─ static/
│ ├─ confusion_matrix.png
│ ├─ roc_curve.png
│ ├─ covariance_matrix.png
│ └─ screenshots/
├─ requirements.txt
└─ README.md

---

## 🚀 Installation & Running

1. Clone or download the repository.
2. Create and activate a virtual environment:

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate






🔧 Usage
Web UI

Home page: Predict segment by customer ID or manual RFM entry.

Evaluation page: View accuracy, confusion matrix, ROC curves, covariance heatmap.



API Endpoints
# Predict by customer ID

curl -X POST -F "customer_id=12345" http://127.0.0.1:5000/predict_by_customer

# Predict by manual RFM
curl -X POST \
  -F "recency=30" \
  -F "frequency=12" \
  -F "monetary=520.50" \
  http://127.0.0.1:5000/predict_manual
📊 Model Explanation

RFM features:

Recency: Days since last purchase

Frequency: Number of invoices

Monetary: Total spend

Pipeline:

Standardize RFM features.

Apply KMeans clustering (e.g., k=4) → pseudo-labels.

Train SVM (RBF) on RFM vs. KMeans labels.

Persist models with joblib and load in Flask.

✅ Advantages

Works when true labels are missing (clusters provide pseudo-labels).

Combines unsupervised + supervised learning for robustness.

Simple, lightweight, easy to demo or extend.

Supports both existing dataset customers and new customers.

⚠️ Limitations

Uses only RFM features (ignores demographics, categories, sessions, etc.).

Pickled models may break on different scikit-learn versions — retraining recommended.

Class imbalance may lead to poor recall on small clusters.

Debug mode Flask is not production-ready. Use gunicorn/uwsgi behind nginx for deployment.

📷 Screenshots (placeholders)

Segmentation UI


Manual RFM Prediction


Evaluation Dashboard


🛠 Tips

Retrain the SVM with the full dataset for more stable results.

If pickle errors occur, retrain in your environment or install the same sklearn version.

Save new screenshots in static/screenshots/ to update this README.

Consider extending features beyond RFM for richer segmentation.




📜 License

Educational / Demo purposes. Modify freely for learning or internal use.
```
