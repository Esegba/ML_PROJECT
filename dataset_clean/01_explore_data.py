import pandas as pd   # pandas reads CSV files (like Excel for Python)
import os

data_folder = r"C:\Users\esegb\OneDrive\Desktop\ML_Project\dataset_clean\Scotiabank road data\0830_scoti bank road_16_30_1m"

# Verify
print("Folder exists:", os.path.exists(data_folder))
print("\nAll files found:")
for f in os.listdir(data_folder):
    print(f)

# Get only CSV files
all_files = [f for f in os.listdir(data_folder) if f.lower().endswith(".csv")]
print(f"\nTotal CSV files found: {len(all_files)}")
# Load just the first file to inspect it
first_file = os.path.join(data_folder, all_files[0])
df = pd.read_csv(first_file)

# --- Print basic information ---
print("\n=== First 5 rows of data ===")
print(df.head())                      # shows the first 5 rows

print("\n=== Column names ===")
print(df.columns.tolist())            # lists every column name

print("\n=== Shape (rows, columns) ===")
print(df.shape)                       # e.g. (1800, 5) means 1800 rows, 5 columns

print("\n=== Data types ===")
print(df.dtypes)                      # are columns numbers or text?

print("\n=== Missing values per column ===")
print(df.isnull().sum())              # counts NaN (empty) cells

print("\n=== Basic statistics ===")
print(df.describe())   