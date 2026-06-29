"""
Network Traffic Anomaly Detector — Training Script
Dataset: CICIDS2017 (Canadian Institute for Cybersecurity)

Usage:
    python train.py --data path/to/CICIDS2017/*.csv

Outputs:
    model/isolationforest.pkl   — trained Isolation Forest
    model/scaler.pkl            — fitted StandardScaler
    model/features.json         — feature list used during training
    model/metrics.json          — evaluation metrics
"""

import os
import sys
import json
import argparse
import glob
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, f1_score, precision_score, recall_score
)
import joblib

# ── Constants ─────────────────────────────────────────────────────────────────

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))

# Top features from CICIDS2017 that generalize well across attack types
# (selected by importance across multiple RF runs on the full dataset)
FEATURES = [
    "Flow Duration",
    "Total Fwd Packets",
    "Total Backward Packets",
    "Total Length of Fwd Packets",
    "Total Length of Bwd Packets",
    "Fwd Packet Length Max",
    "Fwd Packet Length Mean",
    "Bwd Packet Length Max",
    "Bwd Packet Length Mean",
    "Flow Bytes/s",
    "Flow Packets/s",
    "Flow IAT Mean",
    "Flow IAT Std",
    "Fwd IAT Total",
    "Fwd IAT Mean",
    "Bwd IAT Total",
    "Bwd IAT Mean",
    "Fwd Header Length",
    "Bwd Header Length",
    "Fwd Packets/s",
    "Bwd Packets/s",
    "Packet Length Mean",
    "Packet Length Std",
    "Packet Length Variance",
    "Average Packet Size",
    "Avg Fwd Segment Size",
    "Avg Bwd Segment Size",
]

LABEL_COL = " Label"   # CICIDS2017 has a leading space in the label column

# ── Load & clean ──────────────────────────────────────────────────────────────

def load_csvs(paths: list[str]) -> pd.DataFrame:
    frames = []
    for p in paths:
        print(f"  Loading {os.path.basename(p)}...")
        df = pd.read_csv(p, low_memory=False)
        df.columns = df.columns.str.strip()
        frames.append(df)
    combined = pd.concat(frames, ignore_index=True)
    print(f"  Total rows loaded: {len(combined):,}")
    return combined


def clean(df: pd.DataFrame) -> pd.DataFrame:
    # Normalize label column name (CICIDS has inconsistent spacing)
    label_candidates = [c for c in df.columns if c.strip().lower() == "label"]
    if not label_candidates:
        raise ValueError("No 'Label' column found. Is this a CICIDS2017 CSV?")
    df = df.rename(columns={label_candidates[0]: "Label"})

    # Keep only needed columns
    available = [f for f in FEATURES if f in df.columns]
    missing = set(FEATURES) - set(available)
    if missing:
        print(f"  Warning: {len(missing)} features not found, skipping: {missing}")

    df = df[available + ["Label"]].copy()

    # Replace inf with NaN, drop nulls
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    before = len(df)
    df.dropna(inplace=True)
    print(f"  Dropped {before - len(df):,} rows with NaN/inf")

    # Binary label: BENIGN=0, everything else=1
    df["is_attack"] = (df["Label"].str.upper() != "BENIGN").astype(int)

    attack_counts = df.groupby("Label")["is_attack"].count()
    print("\n  Label distribution:")
    for label, count in attack_counts.items():
        print(f"    {label}: {count:,}")

    return df, available


# ── Train ─────────────────────────────────────────────────────────────────────

def train(df: pd.DataFrame, features: list[str]):
    X = df[features].values
    y = df["is_attack"].values

    print(f"\n  Features used: {len(features)}")
    print(f"  Samples: {len(X):,} ({y.sum():,} attacks, {(y==0).sum():,} benign)")

    # Scale
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Train/test split (stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )

    # ── Isolation Forest (unsupervised anomaly detection) ──────────────────
    print("\n  Training Isolation Forest...")
    # contamination = estimated proportion of anomalies in training data
    contamination = float(y_train.mean())
    iso = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=42,
        n_jobs=-1,
    )
    iso.fit(X_train)

    # Isolation Forest returns -1 (anomaly) or 1 (normal)
    iso_preds_raw = iso.predict(X_test)
    iso_preds = (iso_preds_raw == -1).astype(int)   # convert to 0/1

    iso_acc  = accuracy_score(y_test, iso_preds)
    iso_f1   = f1_score(y_test, iso_preds, zero_division=0)
    iso_prec = precision_score(y_test, iso_preds, zero_division=0)
    iso_rec  = recall_score(y_test, iso_preds, zero_division=0)

    print(f"  Isolation Forest — Accuracy: {iso_acc:.3f} | F1: {iso_f1:.3f} | "
          f"Precision: {iso_prec:.3f} | Recall: {iso_rec:.3f}")

    # ── Random Forest (supervised, for comparison) ─────────────────────────
    print("\n  Training Random Forest (supervised comparison)...")
    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    rf_preds = rf.predict(X_test)

    rf_acc  = accuracy_score(y_test, rf_preds)
    rf_f1   = f1_score(y_test, rf_preds, zero_division=0)
    rf_prec = precision_score(y_test, rf_preds, zero_division=0)
    rf_rec  = recall_score(y_test, rf_preds, zero_division=0)

    print(f"  Random Forest     — Accuracy: {rf_acc:.3f} | F1: {rf_f1:.3f} | "
          f"Precision: {rf_prec:.3f} | Recall: {rf_rec:.3f}")

    # Feature importances from RF
    importances = dict(zip(features, rf.feature_importances_.tolist()))
    top_features = sorted(importances.items(), key=lambda x: x[1], reverse=True)[:10]
    print("\n  Top 10 features (by RF importance):")
    for feat, imp in top_features:
        print(f"    {feat}: {imp:.4f}")

    metrics = {
        "isolation_forest": {
            "accuracy": round(iso_acc, 4),
            "f1": round(iso_f1, 4),
            "precision": round(iso_prec, 4),
            "recall": round(iso_rec, 4),
        },
        "random_forest": {
            "accuracy": round(rf_acc, 4),
            "f1": round(rf_f1, 4),
            "precision": round(rf_prec, 4),
            "recall": round(rf_rec, 4),
        },
        "top_features": top_features,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "contamination": round(contamination, 4),
        "attack_types": df["Label"].unique().tolist(),
    }

    return iso, scaler, metrics


# ── Save ──────────────────────────────────────────────────────────────────────

def save(iso, scaler, features, metrics):
    joblib.dump(iso,    os.path.join(MODEL_DIR, "isolationforest.pkl"))
    joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))

    with open(os.path.join(MODEL_DIR, "features.json"), "w") as f:
        json.dump(features, f, indent=2)

    with open(os.path.join(MODEL_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print("\n  Saved:")
    print("    model/isolationforest.pkl")
    print("    model/scaler.pkl")
    print("    model/features.json")
    print("    model/metrics.json")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Train anomaly detector on CICIDS2017")
    parser.add_argument("--data", nargs="+", required=True,
                        help="Path(s) to CICIDS2017 CSV file(s). Glob patterns accepted.")
    parser.add_argument("--sample", type=float, default=1.0,
                        help="Fraction of data to use (0.0-1.0). Default: 1.0")
    args = parser.parse_args()

    # Expand globs
    paths = []
    for pattern in args.data:
        expanded = glob.glob(pattern)
        if not expanded:
            print(f"Warning: no files matched '{pattern}'")
        paths.extend(expanded)

    if not paths:
        print("ERROR: No CSV files found.")
        sys.exit(1)

    print(f"\n==> Loading {len(paths)} CSV file(s)...")
    df = load_csvs(paths)

    if args.sample < 1.0:
        df = df.sample(frac=args.sample, random_state=42)
        print(f"  Sampled {args.sample*100:.0f}%: {len(df):,} rows")

    print("\n==> Cleaning data...")
    df, features = clean(df)

    print("\n==> Training models...")
    iso, scaler, metrics = train(df, features)

    print("\n==> Saving artifacts...")
    save(iso, scaler, features, metrics)

    print("\n✓ Training complete!")


if __name__ == "__main__":
    main()
