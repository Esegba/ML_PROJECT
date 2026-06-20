import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import joblib
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import KFold, cross_val_predict

df = pd.read_csv(r"C:\Users\esegb\OneDrive\Desktop\ML_Project\dataset_clean\Scotiabank road data\0830_scoti bank road_16_30_1m\features_raw.csv")

feature_cols = ["Bx_corr", "By_corr", "Bz_corr", "Bnorm_corr"]
X = df[feature_cols].values
y_coords = df[["x", "y"]].values
le = LabelEncoder()
y_class = le.fit_transform(df["label"].astype(str).values)

# ===== PLOT 1: Feature Importance (top 15 features) =====
rf_clf = RandomForestClassifier(n_estimators=200, random_state=42)
rf_clf.fit(X, y_class)
importances = pd.Series(rf_clf.feature_importances_, index=feature_cols)
top15 = importances.nlargest(15).sort_values()

plt.figure(figsize=(8, 5))
top15.plot(kind="barh", color="#378ADD")
plt.xlabel("Feature Importance Score")
plt.title("Top 15 Most Important Features — Random Forest Classifier")
plt.tight_layout()
plt.savefig(r"C:\Users\esegb\OneDrive\Desktop\ML_Project\plot_feature_importance.png", dpi=150)
plt.show()

# ===== PLOT 2: True vs Predicted Positions on Grid =====
rf_reg = MultiOutputRegressor(
    RandomForestRegressor(n_estimators=200, random_state=42))
cv = KFold(n_splits=5, shuffle=True, random_state=42)
y_pred = cross_val_predict(rf_reg, X, y_coords, cv=cv)

plt.figure(figsize=(6, 6))
plt.scatter(y_coords[:,0], y_coords[:,1],
            c="blue", s=60, label="True positions", zorder=3)
plt.scatter(y_pred[:,0], y_pred[:,1],
            c="red", s=30, alpha=0.5, label="Predicted", zorder=2)
for i in range(len(y_coords)):     # draw arrows from true to predicted
    plt.annotate("", xy=y_pred[i], xytext=y_coords[i],
                 arrowprops=dict(arrowstyle="->", color="gray", lw=0.5))
plt.xlim(-0.5, 4.5); plt.ylim(-0.5, 4.5)
plt.xticks(range(5)); plt.yticks(range(5))
plt.grid(True, alpha=0.3)
plt.legend(loc="upper right"); plt.xlabel("X (m)"); plt.ylabel("Y (m)")
plt.title("True vs Predicted Positions")
plt.tight_layout()
plt.savefig(r"C:\Users\esegb\OneDrive\Desktop\ML_Project\plot_position_overlay.png", dpi=150)
plt.show()
print("All visualization plots saved.")