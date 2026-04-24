import pandas as pd
import matplotlib.pyplot as plt

print("=== VISUALISASI ===")

df = pd.read_csv("data/processed/data_anomaly.csv")

price_col = "Palm Oil Price"

plt.plot(df[price_col], label="Harga")

anomaly = df[df['anomaly'] == -1]

plt.scatter(anomaly.index, anomaly[price_col], color='red', label="Anomaly")

plt.legend()
plt.title("Anomaly Detection")
plt.show()