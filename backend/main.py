"""
Network Traffic Anomaly Detector — FastAPI backend

Endpoints:
    GET  /api/status          — model info + metrics
    POST /api/predict/csv     — upload a CSV of flow records → predictions
    POST /api/predict/flow    — predict a single flow (JSON)
    GET  /api/metrics         — training metrics
"""

import os
import io
import json
from typing import Optional

import numpy as np
import pandas as pd
import joblib

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# ── Paths ─────────────────────────────────────────────────────────────────────

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE, "..", "model")

# ── Load model artifacts ───────────────────────────────────────────────────────

def load_artifacts():
    iso_path     = os.path.join(MODEL_DIR, "isolationforest.pkl")
    scaler_path  = os.path.join(MODEL_DIR, "scaler.pkl")
    features_path= os.path.join(MODEL_DIR, "features.json")
    metrics_path = os.path.join(MODEL_DIR, "metrics.json")

    missing = [p for p in [iso_path, scaler_path, features_path] if not os.path.exists(p)]
    if missing:
        return None, None, None, None

    iso     = joblib.load(iso_path)
    scaler  = joblib.load(scaler_path)
    with open(features_path)  as f: features = json.load(f)
    metrics = {}
    if os.path.exists(metrics_path):
        with open(metrics_path) as f: metrics = json.load(f)

    return iso, scaler, features, metrics


iso, scaler, FEATURES, METRICS = load_artifacts()
MODEL_LOADED = iso is not None

# ── App ───────────────────────────────────────────────────────────────────────

app = FastAPI(title="NetAnomaly API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Prediction helpers ────────────────────────────────────────────────────────

def predict_df(df: pd.DataFrame) -> list[dict]:
    """Run Isolation Forest on a dataframe, return list of result dicts."""
    available = [f for f in FEATURES if f in df.columns]
    missing   = [f for f in FEATURES if f not in df.columns]

    if not available:
        raise HTTPException(400, f"None of the expected features found. Expected: {FEATURES[:5]}...")

    # Fill missing features with 0
    for f in missing:
        df[f] = 0.0

    X = df[FEATURES].replace([np.inf, -np.inf], np.nan).fillna(0).values
    X_scaled = scaler.transform(X)

    raw_preds  = iso.predict(X_scaled)          # -1 = anomaly, 1 = normal
    scores     = iso.score_samples(X_scaled)    # lower = more anomalous
    is_anomaly = (raw_preds == -1).astype(int)

    # Normalize score to 0-100 confidence (anomaly confidence)
    # score_samples returns negative values; more negative = more anomalous
    score_min, score_max = scores.min(), scores.max()
    if score_max != score_min:
        anomaly_confidence = ((score_min - scores) / (score_min - score_max) * 100)
    else:
        anomaly_confidence = np.zeros(len(scores))

    results = []
    for i in range(len(df)):
        results.append({
            "index": i,
            "is_anomaly": bool(is_anomaly[i]),
            "anomaly_confidence": round(float(anomaly_confidence[i]), 1),
            "raw_score": round(float(scores[i]), 4),
            "label": df["Label"].iloc[i] if "Label" in df.columns else None,
        })

    return results


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/api/status")
def status():
    return {
        "model_loaded": MODEL_LOADED,
        "features": FEATURES if MODEL_LOADED else [],
        "n_features": len(FEATURES) if MODEL_LOADED else 0,
        "metrics": METRICS if MODEL_LOADED else {},
    }


@app.get("/api/metrics")
def metrics():
    if not MODEL_LOADED:
        raise HTTPException(503, "Model not loaded. Run model/train.py first.")
    return METRICS


@app.post("/api/predict/csv")
async def predict_csv(file: UploadFile = File(...)):
    """
    Upload a CICIDS2017-format CSV (or any CSV with matching column names).
    Returns predictions for every row.
    """
    if not MODEL_LOADED:
        raise HTTPException(503, "Model not loaded. Run model/train.py first.")

    contents = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(contents), low_memory=False)
        df.columns = df.columns.str.strip()
    except Exception as e:
        raise HTTPException(400, f"Could not parse CSV: {e}")

    if len(df) == 0:
        raise HTTPException(400, "CSV is empty.")

    if len(df) > 10000:
        df = df.head(10000)   # cap at 10k rows for the demo

    results = predict_df(df)

    n_anomalies = sum(r["is_anomaly"] for r in results)
    n_normal    = len(results) - n_anomalies

    # If labels present, compute accuracy
    accuracy = None
    if "Label" in df.columns:
        y_true = (df["Label"].str.upper() != "BENIGN").astype(int).tolist()
        y_pred = [int(r["is_anomaly"]) for r in results]
        correct = sum(a == b for a, b in zip(y_true, y_pred))
        accuracy = round(correct / len(y_true) * 100, 1)

    return {
        "total": len(results),
        "anomalies": n_anomalies,
        "normal": n_normal,
        "anomaly_rate": round(n_anomalies / len(results) * 100, 1),
        "accuracy": accuracy,
        "results": results[:500],   # cap response size; full data in summary
    }


class FlowFeatures(BaseModel):
    """Single network flow for manual prediction."""
    flow_duration: float = 0
    total_fwd_packets: float = 0
    total_bwd_packets: float = 0
    total_len_fwd: float = 0
    total_len_bwd: float = 0
    fwd_pkt_len_max: float = 0
    fwd_pkt_len_mean: float = 0
    bwd_pkt_len_max: float = 0
    bwd_pkt_len_mean: float = 0
    flow_bytes_s: float = 0
    flow_packets_s: float = 0
    flow_iat_mean: float = 0
    flow_iat_std: float = 0
    fwd_iat_total: float = 0
    fwd_iat_mean: float = 0
    bwd_iat_total: float = 0
    bwd_iat_mean: float = 0
    fwd_header_len: float = 0
    bwd_header_len: float = 0
    fwd_packets_s: float = 0
    bwd_packets_s: float = 0
    pkt_len_mean: float = 0
    pkt_len_std: float = 0
    pkt_len_var: float = 0
    avg_pkt_size: float = 0
    avg_fwd_seg_size: float = 0
    avg_bwd_seg_size: float = 0


FLOW_FIELD_MAP = {
    "flow_duration":    "Flow Duration",
    "total_fwd_packets":"Total Fwd Packets",
    "total_bwd_packets":"Total Backward Packets",
    "total_len_fwd":    "Total Length of Fwd Packets",
    "total_len_bwd":    "Total Length of Bwd Packets",
    "fwd_pkt_len_max":  "Fwd Packet Length Max",
    "fwd_pkt_len_mean": "Fwd Packet Length Mean",
    "bwd_pkt_len_max":  "Bwd Packet Length Max",
    "bwd_pkt_len_mean": "Bwd Packet Length Mean",
    "flow_bytes_s":     "Flow Bytes/s",
    "flow_packets_s":   "Flow Packets/s",
    "flow_iat_mean":    "Flow IAT Mean",
    "flow_iat_std":     "Flow IAT Std",
    "fwd_iat_total":    "Fwd IAT Total",
    "fwd_iat_mean":     "Fwd IAT Mean",
    "bwd_iat_total":    "Bwd IAT Total",
    "bwd_iat_mean":     "Bwd IAT Mean",
    "fwd_header_len":   "Fwd Header Length",
    "bwd_header_len":   "Bwd Header Length",
    "fwd_packets_s":    "Fwd Packets/s",
    "bwd_packets_s":    "Bwd Packets/s",
    "pkt_len_mean":     "Packet Length Mean",
    "pkt_len_std":      "Packet Length Std",
    "pkt_len_var":      "Packet Length Variance",
    "avg_pkt_size":     "Average Packet Size",
    "avg_fwd_seg_size": "Avg Fwd Segment Size",
    "avg_bwd_seg_size": "Avg Bwd Segment Size",
}


@app.post("/api/predict/flow")
def predict_flow(flow: FlowFeatures):
    """Predict a single manually-entered flow."""
    if not MODEL_LOADED:
        raise HTTPException(503, "Model not loaded. Run model/train.py first.")

    row = {v: getattr(flow, k) for k, v in FLOW_FIELD_MAP.items()}
    df  = pd.DataFrame([row])
    results = predict_df(df)
    return results[0]


# ── Serve frontend ─────────────────────────────────────────────────────────────

frontend_path = os.path.join(BASE, "..", "frontend")
if os.path.isdir(frontend_path):
    app.mount("/", StaticFiles(directory=frontend_path, html=True), name="static")
