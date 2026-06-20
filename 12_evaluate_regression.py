import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.model_selection import KFold, cross_val_predict

df = pd.read_csv(r"C:\Users\esegb\OneDrive\Desktop\ML_Project\dataset_clean\Scotiabank road data\0830_scoti bank road_16_30_1m\features_raw.csv")

feature_cols = ["Bx_corr", "By_corr", "Bz_corr", "Bnorm_corr"]
X = df[feature_cols].values
y = df[["x", "y"]].values

model = MultiOutputRegressor(
    RandomForestRegressor(n_estimators=200, random_state=42))
cv = KFold(n_splits=5, shuffle=True, random_state=42)
y_pred = cross_val_predict(model, X, y, cv=cv)

# Euclidean error per sample (distance between true and predicted location)
errors = np.sqrt((y[:,0]-y_pred[:,0])**2 + (y[:,1]-y_pred[:,1])**2)
print(f"Mean position error: {errors.mean():.3f} m")
print(f"Median position error: {np.median(errors):.3f} m")
print(f"95th percentile error: {np.percentile(errors, 95):.3f} m")

# Plot 1: Predicted vs Actual X and Y
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for i, label in enumerate(["X", "Y"]):
    axes[i].scatter(y[:,i], y_pred[:,i], alpha=0.6, s=20)
    axes[i].plot([0,4], [0,4], "r--", label="Perfect")  # diagonal = perfect
    axes[i].set_xlabel(f"True {label} (m)")
    axes[i].set_ylabel(f"Predicted {label} (m)")
    axes[i].set_title(f"{label} coordinate")
    axes[i].legend()
plt.suptitle("Predicted vs Actual Coordinates (RF Regressor)")
plt.tight_layout()
plt.savefig(r"C:\Users\esegb\OneDrive\Desktop\ML_Project\plot_pred_vs_actual.png", dpi=150)
plt.show()

# Plot 2: Spatial error heatmap (mean error per grid point)
df2 = pd.DataFrame({"x": y[:,0], "y": y[:,1], "error": errors})
pivot = df2.groupby(["y","x"])["error"].mean().unstack()
plt.figure(figsize=(6,5))
sns.heatmap(pivot, annot=True, fmt=".2f", cmap="Reds")
plt.title("Mean Position Error (m) per Grid Point")
plt.tight_layout()
plt.savefig(r"C:\Users\esegb\OneDrive\Desktop\ML_Project\plot_spatial_error.png", dpi=150)
plt.show()