import pandas as pd
import numpy as np

df = pd.read_csv(r"C:\Users\esegb\OneDrive\Desktop\ML_Project\dataset_clean\Scotiabank road data\0830_scoti bank road_16_30_1m\cleaned_data.csv")

# If the cleaned file already has spatial metadata, keep it.
if {"x", "y", "label"}.issubset(df.columns):
    pass
else:
    # Fallback mapping for files that do not yet contain x/y/label metadata.
    point_ids = sorted(df["point_id"].astype(str).unique())
    point_coords = {point_id: (idx, 0) for idx, point_id in enumerate(point_ids)}
    df["x"] = df["point_id"].astype(str).map(lambda p: point_coords.get(p, (np.nan, np.nan))[0])
    df["y"] = df["point_id"].astype(str).map(lambda p: point_coords.get(p, (np.nan, np.nan))[1])
    df["label"] = df["point_id"].astype(str)

# Print a preview
print("Feature table with coordinates:")
print(df[["session", "point_id", "x", "y", "label"]].head(10))
print(f"\nShape: {df.shape}")

# Drop rows where coordinates could not be mapped
df = df.dropna(subset=["x", "y"])

df.to_csv(r"C:\Users\esegb\OneDrive\Desktop\ML_Project\dataset_clean\Scotiabank road data\0830_scoti bank road_16_30_1m\features_raw.csv", index=False)
print("\nSaved: features_raw.csv")