import pandas as pd
import numpy as np

INPUT_PATH  = r"C:\Users\esegb\OneDrive\Desktop\ML_PROJECT\features_raw.csv"
OUTPUT_PATH = r"C:\Users\esegb\OneDrive\Desktop\ML_PROJECT\feature_table.csv"

df = pd.read_csv(INPUT_PATH)

# ✅ Assign label directly from point_id — no x/y mapping needed
df["label"] = df["point_id"].astype(str).str.strip()
df["x"] = 0  # placeholder
df["y"] = 0  # placeholder

# Remove junk rows where point_id is literally "data" or "raw"
junk = ["data", "raw", "nan", "none", ""]
df = df[~df["label"].str.lower().isin(junk)]

print(f"Shape: {df.shape}")
print(f"\nSession breakdown:")
print(df["session"].value_counts())
print(f"\nSample labels: {df['label'].unique()[:10]}")
print(f"Label null count: {df['label'].isna().sum()}")

df.to_csv(OUTPUT_PATH, index=False)
print(f"\n💾 Saved to: {OUTPUT_PATH}")