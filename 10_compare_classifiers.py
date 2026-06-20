import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import time, joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_score
from xgboost import XGBClassifier

df = pd.read_csv(r"C:\Users\esegb\OneDrive\Desktop\ML_Project\dataset_clean\Scotiabank road data\0830_scoti bank road_16_30_1m\features_raw.csv")

feature_cols = ["Bx_corr", "By_corr", "Bz_corr", "Bnorm_corr"]
X = df[feature_cols].values
y = LabelEncoder().fit_transform(df["label"].astype(str).values)
X_sc = StandardScaler().fit_transform(X)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Dictionary of models to compare
models = {
    "Random Forest": (RandomForestClassifier(n_estimators=200, random_state=42), X),
    "XGBoost":        (XGBClassifier(n_estimators=200, random_state=42,
                                       eval_metric="mlogloss"), X),
    "SVM (RBF)":      (SVC(kernel="rbf", C=10, random_state=42), X_sc),
}

results = []
for name, (model, X_data) in models.items():
    t0 = time.time()
    scores = cross_val_score(model, X_data, y, cv=cv, scoring="accuracy")
    elapsed = time.time() - t0
    results.append({"Model": name,
                     "Mean Acc": scores.mean(),
                     "Std":      scores.std(),
                     "Time (s)": elapsed})
    print(f"{name}: {scores.mean():.3f} ± {scores.std():.3f}")

results_df = pd.DataFrame(results)
results_df.to_csv(r"C:\Users\esegb\OneDrive\Desktop\ML_Project\classifier_comparison.csv", index=False)

# Bar chart comparison
plt.figure(figsize=(7, 5))
plt.bar(results_df["Model"], results_df["Mean Acc"], yerr=results_df["Std"], capsize=5)
plt.ylabel("Accuracy")
plt.title("Classifier Comparison")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(r"C:\Users\esegb\OneDrive\Desktop\ML_Project\classifier_comparison.png", dpi=150)
plt.show()