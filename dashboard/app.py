# dashboard/app.py
import streamlit as st
import pandas as pd
import numpy as np
import time
import joblib
import os

# Get project root
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.join(script_dir, "..")

# Load model & encoder
model_path = os.path.join(project_root, "models", "fault_classifier.pkl")
label_encoder_path = os.path.join(project_root, "models", "label_encoder.pkl")

model = joblib.load(model_path)
le = joblib.load(label_encoder_path)

# Load dataset
data_path = os.path.join(project_root, "data", "pump_twin_data.csv")
df_full = pd.read_csv(data_path)

# Ensure timestamp is datetime
df_full["timestamp"] = pd.to_datetime(df_full["timestamp"], errors="coerce")
df_full = df_full.dropna(subset=["timestamp"]).reset_index(drop=True)

# Initialize session state
if "sim_time" not in st.session_state:
    st.session_state.sim_time = 0
    st.session_state.history = []

st.title("🔧 AI-Powered Digital Twin: Centrifugal Pump")
st.markdown("Real-time health monitoring with synthetic-data-augmented AI")

# Placeholders
status = st.empty()
chart = st.empty()
alert_box = st.empty()

max_time = min(500, len(df_full) - 1)

# Color map for faults
fault_colors = {
    "normal": "#2E7D32",
    "cavitation": "#FF8F00",
    "impeller_wear": "#F57C00",
    "bearing_fault": "#C62828"
}

while st.session_state.sim_time <= max_time:
    t = st.session_state.sim_time
    row = df_full.iloc[t]

    # Get last 10 rows
    start_idx = max(0, t - 9)
    window = df_full.iloc[start_idx:t+1]
    
    pred_label = "initializing"
    if len(window) == 10:
        feats = []
        for col in ["temperature", "pressure_in", "pressure_out", "flow_rate", "vibration_x", "vibration_y", "rpm"]:
            data = np.asarray(window[col].values, dtype=np.float64)
            data = np.nan_to_num(data, nan=0.0)
            feats.extend([
                np.mean(data),
                np.std(data),
                np.min(data),
                np.max(data),
                np.sqrt(np.mean(data**2))
            ])
        pred = model.predict([feats])[0]
        pred_label = le.inverse_transform([pred])[0]

    # Update history
    st.session_state.history.append(row.to_dict())
    if len(st.session_state.history) > 100:
        st.session_state.history.pop(0)
    
    hist_df = pd.DataFrame(st.session_state.history)
    hist_df["timestamp"] = pd.to_datetime(hist_df["timestamp"])

    # Display status
    status.markdown(
        f"**Time**: {t}s | **RPM**: {row['rpm']:.0f} | **Flow**: {row['flow_rate']:.1f} L/min | **AI Prediction**: `{pred_label}`"
    )
    
    # Metrics chart
    try:
        chart.line_chart(hist_df.set_index('timestamp')[['temperature', 'pressure_out', 'flow_rate']])
    except Exception as e:
        chart.warning("⚠️ Charting issue (non-critical)")

    # Alert with color
    color = fault_colors.get(pred_label, "#2E7D32")
    if pred_label != "normal":
        alert_box.error(f"⚠️ FAULT DETECTED: {pred_label.upper()} at {row['timestamp']}")
    else:
        alert_box.success("✅ Pump operating normally")

    st.session_state.sim_time += 1
    time.sleep(0.3)  # Slightly faster playback

st.balloons()
st.success("✅ Simulation completed!")