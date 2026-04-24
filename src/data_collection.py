import pandas as pd

print("=== DATA COLLECTION ===")

# load dataset
df = pd.read_csv("data/raw/oil.csv")

print("Data berhasil dimuat!")
print(df.head())
print("Jumlah data:", df.shape)