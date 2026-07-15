import pandas as pd
import os

# ── Root folder ────────────────────────────────────────────────────────────
DATA_ROOT = r"C:\Users\esegb\OneDrive\Desktop\ML_PROJECT\dataset_clean"

SESSION_FOLDERS = [
    "Scotiabank road data",
    "Smythe park data",
    "Toronto city hall data",
]

print("=" * 50)
print("EXPLORING ALL SESSION FOLDERS")
print("=" * 50)

all_sample_dfs = []

for folder_name in SESSION_FOLDERS:
    folder_path = os.path.join(DATA_ROOT, folder_name)

    if not os.path.exists(folder_path):
        print(f"\n  Folder not found: {folder_name}")
        continue

    # ✅ Walk recursively to find ALL csv files in subfolders
    all_files = []
    for root, dirs, files in os.walk(folder_path):
        for f in files:
            if f.lower().endswith(".csv"):
                all_files.append(os.path.join(root, f))

    print(f"\n {folder_name}")
    print(f"   Total CSV files found: {len(all_files)}")

    if not all_files:
        continue

    # Load just the first file to inspect structure
    df = pd.read_csv(all_files[0])
    df["session"] = folder_name

    print(f"   Sample file: {os.path.basename(all_files[0])}")
    print(f"\n   === First 5 rows ===")
    print(df.head())

    print(f"\n   === Column names ===")
    print(df.columns.tolist())

    print(f"\n   === Shape (rows, columns) ===")
    print(df.shape)

    print(f"\n   === Data types ===")
    print(df.dtypes)

    print(f"\n   === Missing values per column ===")
    print(df.isnull().sum())

    print(f"\n   === Basic statistics ===")
    print(df.describe())

    all_sample_dfs.append(df)

# Cross-session column consistency check
print("\n" + "=" * 50)
print("CROSS-SESSION COLUMN CHECK")
print("=" * 50)
for df in all_sample_dfs:
    session = df["session"].iloc[0]
    print(f"{session}: {df.columns.tolist()}")