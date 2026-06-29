# NetAnomaly — Network Traffic Anomaly Detector

An unsupervised anomaly detection system trained on the CICIDS2017 dataset.
Uses an Isolation Forest to classify network flows as normal or malicious,
with a Random Forest trained in parallel for performance comparison.

**Tech stack:** Python · scikit-learn · FastAPI · Chart.js · Vanilla JS

---

## Prerequisites

- Python 3.11+
- ~900MB free disk space for the dataset

## Setup

### 1. Download the dataset

Download the CICIDS2017 dataset from Kaggle:
https://www.kaggle.com/datasets/chethuhn/network-intrusion-dataset

Extract the CSVs into an `archive/` folder in the project root:

```
net-anomaly/
└── archive/
    ├── Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv
    ├── Monday-WorkingHours.pcap_ISCX.csv
    └── ...
```

### 2. Install dependencies

```bash
# Install backend deps
pip install -r backend/requirements.txt

# Install training deps (scikit-learn is shared)
pip install pandas numpy scikit-learn joblib
```

### 3. Train the model

```bash
# Train on all CSVs (best model)
python model/train.py --data archive/*.csv

# Single file (faster, good for testing)
python model/train.py --data archive/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv

# Use only 50% of data (faster on lower-end machines)
python model/train.py --data archive/*.csv --sample 0.5
```

Training outputs saved to `model/`:
- `isolationforest.pkl` — trained Isolation Forest
- `scaler.pkl` — fitted StandardScaler
- `features.json` — feature list
- `metrics.json` — accuracy, F1, precision, recall for both models

### 4. Run the backend

```bash
cd backend
uvicorn main:app --reload --port 8000
```

### 5. Open the UI

Navigate to **http://localhost:8000**

---

## Usage

### Analyze CSV
Upload any CICIDS2017-format CSV. The system will:
- Run Isolation Forest on every row
- Show a summary: total flows, anomaly count, anomaly rate
- Display a donut chart and confidence histogram
- Show a row-by-row results table with anomaly confidence scores
- If the CSV has a `Label` column, show accuracy vs ground truth

### Manual Flow
Enter individual network flow features to classify a single connection.
Use the "Load DDoS example" / "Load normal example" buttons to see
what a typical attack vs benign flow looks like.

### Model Metrics
View training performance metrics for both models:
- Isolation Forest (unsupervised — the production model)
- Random Forest (supervised — trained as a comparison baseline)
- Top 10 most important features by RF importance score

---

## Architecture

```
CICIDS2017 CSVs
      │
      ▼
train.py
  ├── clean & normalize (StandardScaler)
  ├── train Isolation Forest (unsupervised, contamination auto-set)
  ├── train Random Forest (supervised, for comparison)
  └── save .pkl artifacts + metrics.json

FastAPI backend
  ├── /api/predict/csv   → batch prediction from uploaded CSV
  ├── /api/predict/flow  → single flow prediction
  ├── /api/metrics       → training metrics
  └── /api/status        → model load status

Web UI
  ├── CSV upload + drag-and-drop
  ├── Donut chart (Chart.js) — normal vs anomaly
  ├── Histogram — anomaly confidence distribution
  ├── Results table with per-row confidence bars
  ├── Manual flow entry with example presets
  └── Metrics dashboard with feature importance bars
```

---

## Why Isolation Forest?

Isolation Forest is an **unsupervised** algorithm — it learns what "normal"
looks like from the data and flags deviations, without needing labeled attack
samples. This mirrors real-world IDS scenarios where you don't always have
labeled attack data.

The supervised Random Forest is included as a comparison to show the
performance trade-off between unsupervised and supervised approaches — a
strong talking point for technical interviews.

---

## Resume talking points

- Trained an **Isolation Forest** on 27 network flow features from CICIDS2017
- Compared **unsupervised vs supervised** anomaly detection approaches (IF vs RF)
- Built a full-stack web app: FastAPI backend + JavaScript frontend with **Chart.js** visualizations
- Demonstrated understanding of **network flow statistics** (IAT, bytes/s, packet length variance)
- Used **StandardScaler** normalization and stratified train/test splits for rigorous evaluation
- Dataset includes DDoS, brute force, web attacks, and botnet traffic types
