import pandas as pd
from sklearn.ensemble import IsolationForest

print("=== STEP 6: ANOMALY DETECTION ===")

# load FEATURE data (lebih benar untuk MLOPS)
df = pd.read_csv("data/processed/data_feature.csv")

# safety check
df = df.dropna()

# fitur anomaly (pakai engineered features)
features = ["rolling_mean_7", "rolling_std_7", "diff"]

# model
model = IsolationForest(
    contamination=0.05,
    random_state=42
)

# training anomaly model
df["anomaly"] = model.fit_predict(df[features])

# ubah label biar lebih jelas
df["anomaly"] = df["anomaly"].map({1: 0, -1: 1})

# simpan hasil
output_path = "data/processed/data_anomaly.csv"
df.to_csv(output_path, index=False)

print(df.head())
print("✅ Anomaly detection selesai:", output_path)