# check_columns.py
import pandas as pd

df = pd.read_csv("data/pump_twin_data.csv")
print("=== COLUMN NAMES ===")
for col in df.columns:
    print(f"'{col}'")
print("\n=== FIRST ROW ===")
print(df.iloc[0])