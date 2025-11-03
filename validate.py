# validate.py (enhanced)
import pandas as pd
import numpy as np

df = pd.read_csv("data/pump_twin_data.csv")

print("=== COLUMN DTYPES ===")
print(df.dtypes)
print("\n=== MISSING VALUES (NaN) IN SENSOR COLUMNS ===")

sensor_cols = ["temperature", "pressure_in", "pressure_out", "flow_rate", "vibration_x", "vibration_y", "rpm"]
for col in sensor_cols:
    nan_count = df[col].isna().sum()
    print(f"{col}: {nan_count} NaN values")

# Also check for Inf/-Inf
print("\n=== INFINITE VALUES ===")
for col in sensor_cols:
    inf_count = np.isinf(df[col]).sum()
    if inf_count > 0:
        print(f"{col}: {inf_count} Inf values")