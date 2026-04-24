import pandas as pd
import os

print("=== STEP 2: DATA PREPARATION ===")

# buat folder output
os.makedirs("data/processed", exist_ok=True)

# load data
df = pd.read_csv("data/raw/oil.csv")

print("Kolom dataset:", list(df.columns))

# cleaning lebih stabil untuk time series
df = df.ffill().bfill()

# simpan hasil clean
output_path = "data/processed/data_clean.csv"
df.to_csv(output_path, index=False)

print("✅ Data berhasil disimpan di:", output_path)
print(df.head())