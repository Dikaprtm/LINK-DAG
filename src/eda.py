# src/eda.py
import pandas as pd

df = pd.read_csv("data/raw/oil.csv")

print(df.info())
print(df.describe())
print(df.head())
print(df.isnull().sum())