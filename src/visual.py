import pandas as pd
import matplotlib.pyplot as plt
import joblib

print("=== VISUALISASI ===")

# =========================
# 1. VISUALISASI PREDIKSI
# =========================
df_feature = pd.read_csv("data/processed/data_feature.csv")

print("Kolom tersedia:", df_feature.columns)

# SESUAIKAN DI SINI
X = df_feature[['rolling_mean_7', 'rolling_std_7', 'diff']]
y = df_feature['Palm Oil Price']

model = joblib.load("models/model.pkl")
pred = model.predict(X)

plt.figure()
plt.plot(y.values, label="Actual")
plt.plot(pred, label="Prediction")
plt.legend()
plt.title("Actual vs Prediction")
plt.show()


# =========================
# 2. VISUALISASI ANOMALY
# =========================
df = pd.read_csv("data/processed/data_anomaly.csv")

price_col = "Palm Oil Price"

plt.figure()
plt.plot(df[price_col], label="Harga")

anomaly = df[df['anomaly'] == -1]

plt.scatter(anomaly.index, anomaly[price_col], color='red', label="Anomaly")

plt.legend()
plt.title("Anomaly Detection")
plt.show()