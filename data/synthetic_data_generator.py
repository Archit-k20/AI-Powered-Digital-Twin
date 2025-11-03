# synthetic_data_generator.py
import numpy as np
import pandas as pd
import random
import os

# Constants (normal operating conditions)
N0 = 1750        # RPM
Q0 = 120.0       # L/min
P_out0 = 5.0     # bar
P_in0 = 1.5      # bar
T0 = 40.0        # °C

# Time settings
total_seconds = 10000
fault_prob = 0.001  # chance per second to start a fault

# Fault states
faults = ["normal", "cavitation", "impeller_wear", "bearing_fault"]
current_fault = "normal"
fault_end_time = -1

# Storage
data = []

for t in range(total_seconds):
    timestamp = pd.Timestamp("2025-10-23") + pd.Timedelta(seconds=t)
    
    # Decide if fault should start
    if t > fault_end_time:
        if random.random() < fault_prob and t < total_seconds - 200:
            current_fault = random.choice(faults[1:])  # pick a real fault
            fault_duration = random.randint(30, 120)   # 30-120 sec
            fault_end_time = t + fault_duration
        else:
            current_fault = "normal"

    # Base values (with small noise)
    N = N0 + np.random.normal(0, 5)
    Q = Q0 + np.random.normal(0, 2)
    P_out = P_out0 + np.random.normal(0, 0.1)
    P_in = P_in0 + np.random.normal(0, 0.05)
    T = T0 + np.random.normal(0, 0.5)
    vib_x = np.random.normal(0, 0.01)
    vib_y = np.random.normal(0, 0.01)

    # Apply fault effects
    if current_fault == "cavitation":
        P_in -= 0.8 + np.random.exponential(0.3)  # drop inlet pressure
        P_out -= 0.5 + np.random.rand() * 0.5
        Q -= 10 + np.random.rand() * 10
        T += 3 + np.random.rand() * 2
        # Add vibration noise
        vib_x += np.random.normal(0, 0.05)
        vib_y += np.random.normal(0, 0.05)

    elif current_fault == "impeller_wear":
        # Gradual degradation (worse over time in fault window)
        progress = min(1.0, (t - (fault_end_time - 120)) / 120)
        Q -= 20 * progress
        P_out -= 1.0 * progress
        T += 2 * progress

    elif current_fault == "bearing_fault":
        # Add periodic vibration spikes (simulate bearing defect frequency)
        # Simplified: every 0.1 sec → spike
        if t % 10 == 0:  # every 10 seconds (since 1 Hz sampling)
            vib_x += np.random.uniform(0.1, 0.3)
            vib_y += np.random.uniform(0.1, 0.3)
        T += 1 + np.random.rand()

    # Clip unrealistic values
    Q = max(0, Q)
    P_in = max(0, P_in)
    P_out = max(0, P_out)
    T = max(20, min(100, T))

    data.append([
        timestamp, T, P_in, P_out, Q, vib_x, vib_y, N, current_fault
    ])

# Save to CSV
df = pd.DataFrame(data, columns=[
    "timestamp", "temperature", "pressure_in", "pressure_out",
    "flow_rate", "vibration_x", "vibration_y", "rpm", "fault_label"
])

os.makedirs("data", exist_ok=True)
df.to_csv("data/pump_twin_data.csv", index=False)
print("✅ Synthetic data saved to data/pump_twin_data.csv")