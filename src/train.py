import pandas as pd
from sklearn.ensemble import RandomForestRegressor
import joblib
import os

print("=== STEP 4: TRAIN MODEL ===")

# load data
df = pd.read_csv("data/processed/data_feature.csv")

# safety check missing values
df = df.dropna()

# fitur
X = df[['rolling_mean_7', 'rolling_std_7', 'diff']]

# target
price_col = "Palm Oil Price"
y = df[price_col]

# create model folder
os.makedirs("models", exist_ok=True)

# model (lebih stabil & reproducible)
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

# training
model.fit(X, y)

# save model
model_path = "models/model.pkl"
joblib.dump(model, model_path)

print("✅ Model berhasil dibuat dan disimpan di:", model_path)