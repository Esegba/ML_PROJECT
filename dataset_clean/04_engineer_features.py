import pandas as pd
import numpy as np

# ── Load cleaned data from project root ───────────────────────────────────
INPUT_PATH  = r"C:\Users\esegb\OneDrive\Desktop\ML_PROJECT\cleaned_data.csv"
OUTPUT_PATH = r"C:\Users\esegb\OneDrive\Desktop\ML_PROJECT\features_raw.csv"

df = pd.read_csv(INPUT_PATH)

print(f"Loaded rows: {len(df)}")
print(f"Columns: {df.columns.tolist()}")

# The columns we want to create features for
channels = ["Bx_corr", "By_corr", "Bz_corr", "Bnorm_corr"]

# This function computes all 6 features for one group of rows
def compute_features(group):
    features = {}
    for ch in channels:
        features[f"{ch}_mean"]  = group[ch].mean()
        features[f"{ch}_std"]   = group[ch].std()
        features[f"{ch}_min"]   = group[ch].min()
        features[f"{ch}_max"]   = group[ch].max()
        features[f"{ch}_range"] = group[ch].max() - group[ch].min()
        mean_val = group[ch].mean()
        features[f"{ch}_cv"]    = (group[ch].std() / mean_val * 100
                                    ) if mean_val != 0 else 0
    return pd.Series(features)

feature_df = (df.groupby(["session", "point_id"], sort=False)
                .apply(compute_features, include_groups=False)
                .reset_index())

# Keep spatial metadata if it exists
if {"session", "point_id", "x", "y", "label"}.issubset(df.columns):
    meta_df = (df[["session", "point_id", "x", "y", "label"]]
                .drop_duplicates(subset=["session", "point_id"])
                .reset_index(drop=True))
    feature_df = feature_df.merge(meta_df, on=["session", "point_id"],
                                   how="left", validate="one_to_one")
else:
    point_map = {}
    for idx, point_id in enumerate(sorted(df["point_id"].astype(str).unique())):
        point_map[str(point_id)] = (idx, 0)

    feature_df["x"]     = feature_df["point_id"].astype(str).map(lambda p: point_map.get(p, (np.nan, np.nan))[0])
    feature_df["y"]     = feature_df["point_id"].astype(str).map(lambda p: point_map.get(p, (np.nan, np.nan))[1])
    feature_df["label"] = feature_df["point_id"].astype(str)

print(f"Feature table shape: {feature_df.shape}")
print(f"Number of features per row: {feature_df.shape[1] - 2}")
print(f"\nFirst 3 rows:")
print(feature_df.head(3))

# ✅ Save to project root
feature_df.to_csv(OUTPUT_PATH, index=False)
print(f"\n💾 Saved features to: {OUTPUT_PATH}")