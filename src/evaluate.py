import pandas as pd
import joblib
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np

print("=== STEP 5: EVALUATION ===")

# load data
df = pd.read_csv("data/processed/data_feature.csv")

# safety clean
df = df.dropna()

# fitur (HARUS SAMA DENGAN feature.py)
X = df[['rolling_mean_7', 'rolling_std_7', 'diff']]

# target
price_col = "Palm Oil Price"
y = df[price_col]

# load model
model = joblib.load("models/model.pkl")

# prediksi
pred = model.predict(X)

# evaluation metrics
mae = mean_absolute_error(y, pred)
rmse = np.sqrt(mean_squared_error(y, pred))

print("📊 EVALUATION RESULT")
print("MAE :", mae)
print("RMSE:", rmse)