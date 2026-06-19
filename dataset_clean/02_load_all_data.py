import pandas as pd
import os

data_folder = r"C:\Users\esegb\OneDrive\Desktop\ML_Project\dataset_clean\Scotiabank road data\0830_scoti bank road_16_30_1m"

all_files = [f for f in os.listdir(data_folder) if f.lower().endswith(".csv")]

# Create an empty list to store each file's DataFrame
all_dataframes = []

for filename in all_files:
    filepath = os.path.join(data_folder, filename)
    df = pd.read_csv(filepath)

    # Extract session and point info from filename
    # Example filename: "S1_P05.csv" → session=1, point=5
    # Adjust this parsing to match YOUR actual filenames!
    parts = filename.replace(".csv", "").split("_")
    df["session"]  = parts[0]   # e.g. "S1"
    df["point_id"] = parts[1]   # e.g. "P05"
    df["filename"] = filename   # keep the source filename

    all_dataframes.append(df)  # add this file's data to the list

# Stack all DataFrames vertically into one big table
combined_df = pd.concat(all_dataframes, ignore_index=True)

print(f"Total rows loaded: {len(combined_df)}")
print(f"Columns: {combined_df.columns.tolist()}")
print(f"Unique sessions: {combined_df['session'].nunique()}")
print(f"Unique grid points: {combined_df['point_id'].nunique()}")

# Save the combined table so we don't reload every time
combined_df.to_csv(r"C:\Users\esegb\OneDrive\Desktop\ML_Project\dataset_clean\Scotiabank road data\0830_scoti bank road_16_30_1m\combined_raw.csv", index=False)
print("\nSaved: combined_raw.csv")