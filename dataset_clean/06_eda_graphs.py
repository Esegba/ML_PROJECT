# STEP 6: EDA Graphs
# File: 06_eda_graphs.py

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv(r"C:\Users\esegb\OneDrive\Desktop\ML_Project\dataset_clean\Scotiabank road data\0830_scoti bank road_16_30_1m\features_raw.csv")
print(f"Loaded rows: {len(df)}")
print(f"Columns: {df.columns.tolist()}")

# PLOT 1: Boxplot of Bnorm per grid point
plt.figure(figsize=(10, 5))
order = sorted(df["label"].unique())
sns.boxplot(data=df, x="label", y="Bnorm_corr", order=order)
plt.title("Bnorm Distribution per Grid Point")
plt.xlabel("Grid Point ID")
plt.ylabel("Mean Bnorm (nT)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(r"C:\Users\esegb\OneDrive\Desktop\ML_Project\plot_boxplot.png", dpi=150)
plt.show()
print("Plot 1 saved.")

# PLOT 2: Correlation matrix
feature_cols = [c for c in df.columns
                if c.endswith(("_mean","_std","_range","_cv"))]
corr = df[feature_cols].corr()
plt.figure(figsize=(12, 10))
sns.heatmap(corr, cmap="coolwarm", center=0, vmin=-1, vmax=1)
plt.title("Feature Correlation Matrix")
plt.tight_layout()
plt.savefig(r"C:\Users\esegb\OneDrive\Desktop\ML_Project\plot_correlation.png", dpi=150)
plt.show()
print("Plot 2 saved.")
# PLOT 3: Spatial heatmap of mean Bnorm across the x,y grid
pivot = df.pivot_table(values="Bnorm_corr", index="y", columns="x", aggfunc="mean")
plt.figure(figsize=(8, 6))
sns.heatmap(pivot, annot=True, fmt=".1f", cmap="viridis", cbar_kws={"label": "Mean Bnorm (nT)"})
plt.title("Spatial Heatmap of Mean Bnorm Across Grid")
plt.xlabel("X position")
plt.ylabel("Y position")
plt.gca().invert_yaxis()  # keeps (0,0) at bottom-left like a real grid
plt.tight_layout()
plt.savefig(r"C:\Users\esegb\OneDrive\Desktop\ML_Project\plot_heatmap.png", dpi=150)
plt.show()
print("Plot 3 (heatmap) saved.")

print("\nAll plots saved.")