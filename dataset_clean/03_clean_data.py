import pandas as pd
import numpy as np

# ── Load the combined file (already has all 3 sessions) ───────────────────
INPUT_PATH  = r"C:\Users\esegb\OneDrive\Desktop\ML_PROJECT\combined_raw.csv"
OUTPUT_PATH = r"C:\Users\esegb\OneDrive\Desktop\ML_PROJECT\cleaned_data.csv"

df = pd.read_csv(INPUT_PATH)
print(f"Rows before cleaning: {len(df)}")
print(f"Exact column names:   {df.columns.tolist()}")
print("First 2 rows:")
print(df.head(2))

# --- 1. Drop rows with any missing values ---
df = df.dropna(subset=["Bx", "By", "Bz", "B norm"])
print(f"After dropping NaN rows: {len(df)}")

# --- 2. Remove duplicate rows (same timestamp + same sensor value) ---
df = df.drop_duplicates()
print(f"After removing duplicates: {len(df)}")

# --- 3. Remove physically impossible values ---
df = df[df["B norm"] > 0]
df = df[df["B norm"] < 1000000]   # 200 µT upper bound
print(f"After outlier filter: {len(df)}")

# --- 4. Apply offset correction ---
Bx_offset = 0.0
By_offset = 0.0
Bz_offset = 0.0

df["Bx_corr"]   = df["Bx"] - Bx_offset
df["By_corr"]   = df["By"] - By_offset
df["Bz_corr"]   = df["Bz"] - Bz_offset

# Recompute corrected Bnorm
df["Bnorm_corr"] = np.sqrt(df["Bx_corr"]**2 +
                            df["By_corr"]**2 +
                            df["Bz_corr"]**2)

print(f"\nRows after cleaning: {len(df)}")
print(f"Session breakdown after cleaning:")
print(df["session"].value_counts())
print(df[["Bx_corr","By_corr","Bz_corr","Bnorm_corr"]].describe())

# Save
df.to_csv(OUTPUT_PATH, index=False)
print(f"\n💾 Saved cleaned data to: {OUTPUT_PATH}")