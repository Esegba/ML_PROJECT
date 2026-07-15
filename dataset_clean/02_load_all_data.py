import pandas as pd
import os

# ── Root folder ────────────────────────────────────────────────────────────
DATA_ROOT = r"C:\Users\esegb\OneDrive\Desktop\ML_PROJECT\dataset_clean"

SESSION_FOLDERS = [
    "Scotiabank road data",
    "Smythe park data",
    "Toronto city hall data",
]

all_dataframes = []

for folder_name in SESSION_FOLDERS:
    folder_path = os.path.join(DATA_ROOT, folder_name)

    if not os.path.exists(folder_path):
        print(f"⚠️  Folder not found, skipping: {folder_name}")
        continue

    # ✅ Recursively find all CSV files in subfolders
    all_files = []
    for root, dirs, files in os.walk(folder_path):
        for f in files:
            if f.lower().endswith(".csv"):
                all_files.append(os.path.join(root, f))

    print(f"📂 {folder_name} — {len(all_files)} files found")

    for filepath in all_files:
        filename = os.path.basename(filepath)
        try:
            df = pd.read_csv(filepath)

            # Extract session and point info from filename
            parts = filename.replace(".csv", "").split("_")
            df["session"]   = folder_name   # e.g. "Scotiabank road data"
            df["point_id"]  = parts[1] if len(parts) > 1 else "unknown"
            df["filename"]  = filename

            all_dataframes.append(df)
        except Exception as e:
            print(f"  ❌ Error reading {filename}: {e}")

# Combine everything
combined_df = pd.concat(all_dataframes, ignore_index=True)

print(f"\n✅ Total rows loaded:    {len(combined_df)}")
print(f"✅ Columns:              {combined_df.columns.tolist()}")
print(f"✅ Unique sessions:      {combined_df['session'].nunique()}")
print(f"✅ Session breakdown:")
print(combined_df['session'].value_counts())
print(f"\n✅ Unique grid points:   {combined_df['point_id'].nunique()}")

# Save combined file to project root
out_path = r"C:\Users\esegb\OneDrive\Desktop\ML_PROJECT\combined_raw.csv"
combined_df.to_csv(out_path, index=False)
print(f"\n💾 Saved to: {out_path}")