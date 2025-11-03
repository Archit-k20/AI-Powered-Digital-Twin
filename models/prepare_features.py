# models/prepare_features.py
import pandas as pd
import numpy as np
from scipy import stats
import os

def extract_features(window):
    features = {}
    sensor_cols = ["temperature", "pressure_in", "pressure_out", "flow_rate", "vibration_x", "vibration_y", "rpm"]
    for col in sensor_cols:
        if col not in window.columns:
            raise KeyError(f"Column '{col}' not found in window. Available: {list(window.columns)}")
        raw_data = window[col].values
        data = np.asarray(raw_data, dtype=np.float64)
        # Extract values and force to numpy float64 array
        raw_data = window[col].values
        # Convert to float64 explicitly — this resolves object-dtype issues
        data = np.asarray(raw_data, dtype=np.float64)
        # Safety: replace any lingering NaN/Inf (shouldn't be needed, but safe)
        data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
        features[f"{col}_mean"] = np.mean(data)
        features[f"{col}_std"] = np.std(data)
        features[f"{col}_min"] = np.min(data)
        features[f"{col}_max"] = np.max(data)
        features[f"{col}_rms"] = np.sqrt(np.mean(data**2))
    return features

# Load data
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.join(script_dir, "..")
data_path = os.path.join(project_root, "data", "pump_twin_data.csv")

# Load CSV with explicit dtype handling
df = pd.read_csv(data_path)

# --- CRITICAL FIX: Ensure timestamp is datetime ---
# Handle both real (e.g., "2018-04-01 00:00:10") and synthetic (e.g., "2025-10-23 00:00:00") formats
try:
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
except Exception as e:
    print(f"⚠️ Warning: Timestamp parsing issue: {e}")
    df["timestamp"] = pd.to_datetime(df["timestamp"], infer_datetime_format=True, errors="coerce")

# Drop rows where timestamp is NaT (invalid)
initial_len = len(df)
df = df.dropna(subset=["timestamp"])
print(f"Removed {initial_len - len(df)} rows with invalid timestamps")

# Ensure fault_label is string (avoid mixed types)
df["fault_label"] = df["fault_label"].astype(str)

# Sort by timestamp (important for windowing)
df = df.sort_values("timestamp").reset_index(drop=True)

# Create windows
window_size = 10
X, y = [], []

for i in range(window_size, len(df)):
    window = df.iloc[i - window_size:i]
    label = window["fault_label"].iloc[-1]  # Get label of the last row in window
    feats = extract_features(window)
    X.append(list(feats.values()))
    y.append(label)

X = np.array(X)
y = np.array(y)

# Save
data_folder = os.path.join(project_root, "data")
os.makedirs(data_folder, exist_ok=True)
np.save(os.path.join(data_folder, "X_features.npy"), X)
np.save(os.path.join(data_folder, "y_labels.npy"), y)

print("✅ Features saved. Shape:", X.shape)