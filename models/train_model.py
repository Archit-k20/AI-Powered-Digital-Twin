# models/train_model.py
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.preprocessing import LabelEncoder
import joblib
import os
import sys

# Get mode: "real_only" or "augmented"
mode = sys.argv[1] if len(sys.argv) > 1 else "augmented"

# Get project root
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.join(script_dir, "..")
data_folder = os.path.join(project_root, "data")

# --- LOAD FEATURES FROM .npy (recommended) ---
try:
    X = np.load(os.path.join(data_folder, "X_features.npy"))
    y = np.load(os.path.join(data_folder, "y_labels.npy"))
    print(f"🧮 Loaded features: {X.shape}, labels: {len(y)}")
except FileNotFoundError:
    print("⚠️ Feature files not found. Run `prepare_features.py` first.")
    sys.exit(1)

# If real_only mode: we need to filter by timestamp
# So we must load the original CSV to get timestamps
if mode == "real_only":
    df_full = pd.read_csv(os.path.join(data_folder, "pump_twin_data.csv"))
    df_full["timestamp"] = pd.to_datetime(df_full["timestamp"], errors="coerce")
    
    # Features start at row 10, so label at index i corresponds to df_full.iloc[i]
    valid_indices = df_full["timestamp"] < "2020-01-01"
    # But features start at i=10, so labels[0] = df_full.iloc[10]["fault_label"]
    # So we take valid_indices[10:]
    label_indices = valid_indices.iloc[10:].values
    if len(label_indices) != len(y):
        raise ValueError("Timestamp filtering length mismatch")

    X = X[label_indices]
    y = y[label_indices]
    print(f"🔍 Using real-only data: {X.shape[0]} samples")

# Encode labels
le = LabelEncoder()
y_enc = le.fit_transform(y)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y_enc, test_size=0.2, stratify=y_enc, random_state=42
)

# Train
model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight="balanced")
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
print("\n" + "="*50)
print(f"📈 RESULTS ({mode.upper()})")
print("="*50)
print(classification_report(y_test, y_pred, target_names=le.classes_))

# Save predictions for statistical test
np.save(os.path.join(data_folder, f"y_test_{mode}.npy"), y_test)
np.save(os.path.join(data_folder, f"y_pred_{mode}.npy"), y_pred)

# Save model and encoder (only for augmented)
if mode == "augmented":
    joblib.dump(model, os.path.join(script_dir, "fault_classifier.pkl"))
    joblib.dump(le, os.path.join(script_dir, "label_encoder.pkl"))
    print("✅ Model and encoder saved to models/")
