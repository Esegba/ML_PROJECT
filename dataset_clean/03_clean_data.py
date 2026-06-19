

import pandas as pd
import numpy as np   # numpy handles math operations on arrays

df = pd.read_csv(r"C:\Users\esegb\OneDrive\Desktop\ML_Project\dataset_clean\Scotiabank road data\0830_scoti bank road_16_30_1m\combined_raw.csv")
print(f"Rows before cleaning: {len(df)}")
print("Exact column names:", df.columns.tolist())
print("First 2 rows:")
print(df.head(2))

# --- 1. Drop rows with any missing values ---
df = df.dropna(subset=["Bx", "By", "Bz", "B norm"])
print(f"After dropping NaN rows: {len(df)}")

# --- 2. Remove duplicate rows (same timestamp + same sensor value) ---
df = df.drop_duplicates()
print(f"After removing duplicates: {len(df)}")

# --- 3. Remove physically impossible values ---
# Bnorm should be positive and realistic (e.g., 20,000–100,000 nT for Earth's field)
df = df[df["B norm"] > 0]
df = df[df["B norm"] < 1000000]    # 200 µT upper bound
print(f"After outlier filter: {len(df)}")

# --- 4. Apply offset correction (from the paper, Eq. 1) ---
# Replace these offsets with the actual calibration values from your study
Bx_offset = 0.0   # measured baseline offset for Bx
By_offset = 0.0   # measured baseline offset for By
Bz_offset = 0.0   # measured baseline offset for Bz

df["Bx_corr"]    = df["Bx"] - Bx_offset
df["By_corr"]    = df["By"] - By_offset
df["Bz_corr"]    = df["Bz"] - Bz_offset

# Recompute corrected Bnorm using Eq. 2 from the paper
df["Bnorm_corr"] = np.sqrt(df["Bx_corr"]**2 +
                          df["By_corr"]**2 +
                          df["Bz_corr"]**2)

print(f"\nRows after cleaning: {len(df)}")
print(df[["Bx_corr","By_corr","Bz_corr","Bnorm_corr"]].describe())

df.to_csv(r"C:\Users\esegb\OneDrive\Desktop\ML_Project\dataset_clean\Scotiabank road data\0830_scoti bank road_16_30_1m\cleaned_data.csv", index=False)
print("\nSaved: cleaned_data.csv")