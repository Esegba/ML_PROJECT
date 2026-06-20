import pandas as pd
import numpy as np

# Load all result files
clf_results = pd.read_csv(r"C:\Users\esegb\OneDrive\Desktop\ML_Project\classifier_comparison.csv")
reg_results = pd.read_csv(r"C:\Users\esegb\OneDrive\Desktop\ML_Project\regression_results.csv")
features    = pd.read_csv(r"C:\Users\esegb\OneDrive\Desktop\ML_Project\dataset_clean\Scotiabank road data\0830_scoti bank road_16_30_1m\features_raw.csv")

feature_cols = ["Bx_corr", "By_corr", "Bz_corr", "Bnorm_corr"]

# === Dataset Summary ===
print("=" * 50)
print("DATASET SUMMARY")
print("=" * 50)
print(f"Total samples (rows):   {len(features)}")
print(f"Unique grid points:     {features['point_id'].nunique()}")
print(f"Unique sessions:        {features['session'].nunique()}")
print(f"Features per sample:    {len(feature_cols)}")

# === Classification Results ===
best_clf = clf_results.loc[clf_results["Mean Acc"].idxmax()]
print(f"\n{'=' * 50}")
print("CLASSIFICATION RESULTS")
print("=" * 50)
print(clf_results.to_string(index=False))
print(f"\n→ Best classifier: {best_clf['Model']} "
      f"(Acc = {best_clf['Mean Acc']:.1%})")

# === Regression Results ===
best_reg = reg_results.loc[reg_results["MAE"].idxmin()]
print(f"\n{'=' * 50}")
print("REGRESSION RESULTS")
print("=" * 50)
print(reg_results.to_string(index=False))
print(f"\n→ Best regressor: {best_reg['Model']} "
      f"(MAE = {best_reg['MAE']:.3f} m)")