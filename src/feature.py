import pandas as pd

print("=== STEP 3: FEATURE ENGINEERING ===")

# load data
df = pd.read_csv("data/processed/data_clean.csv")

print("Kolom tersedia:", list(df.columns))

# target column
price_col = "Palm Oil Price"

# safety check
if price_col not in df.columns:
    raise ValueError(f"Kolom {price_col} tidak ditemukan!")

# convert ke numeric
df[price_col] = pd.to_numeric(df[price_col], errors='coerce')

# isi missing value dulu (lebih aman)
df = df.ffill().bfill()

# feature engineering
df["rolling_mean_7"] = df[price_col].rolling(window=7, min_periods=1).mean()
df["rolling_std_7"] = df[price_col].rolling(window=7, min_periods=1).std()
df["diff"] = df[price_col].diff().fillna(0)

# jangan drop terlalu agresif
df = df.fillna(0)

# simpan hasil
output_path = "data/processed/data_feature.csv"
df.to_csv(output_path, index=False)

print("✅ Feature berhasil dibuat dan disimpan:", output_path)
print(df.head())