# your_project/data/prepare_augmented_dataset.py
import pandas as pd
import numpy as np
import os

# ----------------------------
# 1. LOAD AND CLEAN REAL DATA
# ----------------------------
print("📥 Loading real sensor data...")
real_df = pd.read_csv("../sensor.csv", parse_dates=["timestamp"])

# Map real sensors to your schema
df_real = pd.DataFrame()
df_real["timestamp"] = real_df["timestamp"]
df_real["temperature"] = real_df["sensor_20"]
df_real["pressure_out"] = real_df["sensor_03"]
df_real["flow_rate"] = real_df["sensor_04"] * 1000 / 60  # m³/h → L/min
df_real["vibration_x"] = real_df["sensor_01"]
df_real["vibration_y"] = real_df["sensor_02"]
df_real["rpm"] = real_df["sensor_05"].fillna(1750)
df_real["pressure_in"] = 1.5  # estimated

status_map = {"NORMAL": "normal", "BROKEN": "bearing_fault", "RECOVERING": "normal"}
df_real["fault_label"] = real_df["machine_status"].map(status_map)

# Drop rows with critical NaN
df_real = df_real.dropna(subset=["temperature", "pressure_out", "flow_rate", "vibration_x", "vibration_y"])
print(f"✅ Cleaned real data: {len(df_real)} rows")

# ----------------------------
# 2. EXTRACT REAL "NORMAL" DATA (no continuity requirement)
# ----------------------------
normal_data = df_real[df_real["fault_label"] == "normal"].reset_index(drop=True)
print(f"✅ Found {len(normal_data)} normal samples (no continuity enforced)")

if len(normal_data) < 120:
    raise ValueError("Not enough normal data to create windows!")

# ----------------------------
# 3. FAULT INJECTION FUNCTION (same as before)
# ----------------------------
def inject_fault_into_window(base_window, fault_type):
    window = base_window.copy()
    n = len(window)

    # Ensure required columns exist
    required_cols = ["temperature", "pressure_in", "pressure_out", "flow_rate", "vibration_x", "vibration_y", "rpm"]
    for col in required_cols:
        if col not in window.columns:
            raise ValueError(f"Missing column: {col}")

    fault_start = np.random.randint(10, n - 50)
    fault_end = min(fault_start + np.random.randint(30, 80), n)
    
    for i in range(fault_start, fault_end):
        if fault_type == "cavitation":
            window.iloc[i, window.columns.get_loc("pressure_in")] -= (0.8 + np.random.exponential(0.3))
            window.iloc[i, window.columns.get_loc("pressure_out")] -= (0.5 + np.random.rand() * 0.5)
            window.iloc[i, window.columns.get_loc("flow_rate")] -= (10 + np.random.rand() * 10)
            window.iloc[i, window.columns.get_loc("temperature")] += (3 + np.random.rand() * 2)
            window.iloc[i, window.columns.get_loc("vibration_x")] += np.random.normal(0, 0.05)
            window.iloc[i, window.columns.get_loc("vibration_y")] += np.random.normal(0, 0.05)
            
        elif fault_type == "impeller_wear":
            progress = (i - fault_start) / (fault_end - fault_start + 1e-6)
            window.iloc[i, window.columns.get_loc("flow_rate")] -= 20 * progress
            window.iloc[i, window.columns.get_loc("pressure_out")] -= 1.0 * progress
            window.iloc[i, window.columns.get_loc("temperature")] += 2 * progress
            
        elif fault_type == "bearing_fault":
            if i % 10 == 0:
                window.iloc[i, window.columns.get_loc("vibration_x")] += np.random.uniform(0.1, 0.3)
                window.iloc[i, window.columns.get_loc("vibration_y")] += np.random.uniform(0.1, 0.3)
            window.iloc[i, window.columns.get_loc("temperature")] += (1 + np.random.rand())
    
    # Clip
    window["flow_rate"] = np.clip(window["flow_rate"], 0, None)
    window["pressure_in"] = np.clip(window["pressure_in"], 0, None)
    window["pressure_out"] = np.clip(window["pressure_out"], 0, None)
    window["temperature"] = np.clip(window["temperature"], 20, 100)
    window["fault_label"] = fault_type
    return window

# ----------------------------
# 4. BUILD FINAL DATASET
# ----------------------------
print("🔧 Augmenting data with synthetic faults...")

# Start with all real data (normal + faults)
final_data = [df_real.copy()]

# Generate synthetic faults by sampling random normal windows
fault_types = ["cavitation", "impeller_wear", "bearing_fault"]
num_aug_per_fault = 200

for fault in fault_types:
    print(f"  Injecting {num_aug_per_fault} samples of {fault}...")
    for _ in range(num_aug_per_fault):
        # Randomly pick a 120-row window from normal_data
        if len(normal_data) < 120:
            continue
        start_idx = np.random.randint(0, len(normal_data) - 120)
        base_window = normal_data.iloc[start_idx:start_idx + 120].copy().reset_index(drop=True)
        # Inject fault into first 100 rows (to leave buffer)
        augmented = inject_fault_into_window(base_window.head(100), fault)
        final_data.append(augmented)

# Combine
augmented_df = pd.concat(final_data, ignore_index=True)
augmented_df = augmented_df.sort_values("timestamp", kind="mergesort").reset_index(drop=True)

# Save
output_path = "pump_twin_data.csv"
augmented_df.to_csv(output_path, index=False)
print(f"\n✅ Augmented dataset saved to data/{output_path}")
print("Label distribution:")
print(augmented_df["fault_label"].value_counts())