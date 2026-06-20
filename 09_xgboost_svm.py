import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBClassifier

df = pd.read_csv(r"C:\Users\esegb\OneDrive\Desktop\ML_Project\dataset_clean\Scotiabank road data\0830_scoti bank road_16_30_1m\features_raw.csv")
feature_cols = ["Bx_corr", "By_corr", "Bz_corr", "Bnorm_corr"]
X = df[feature_cols].values
X = df[feature_cols].values
le = LabelEncoder()
y = le.fit_transform(df["label"].values)

# SVM needs features on the same scale — StandardScaler does this
scaler = StandardScaler()          # computes mean and std from training data
X_scaled = scaler.fit_transform(X) # transforms X to have mean=0, std=1

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# --- XGBoost ---
xgb = XGBClassifier(
    n_estimators=200,
    max_depth=5,
    learning_rate=0.1,
    use_label_encoder=False,
    eval_metric="mlogloss",
    random_state=42
)
xgb_scores = cross_val_score(xgb, X, y, cv=cv, scoring="accuracy")
print(f"XGBoost — Mean: {xgb_scores.mean():.3f}, Std: {xgb_scores.std():.3f}")

# --- SVM with RBF kernel ---
svm = SVC(kernel="rbf", C=10, gamma="scale", random_state=42)
svm_scores = cross_val_score(svm, X_scaled, y, cv=cv, scoring="accuracy")
print(f"SVM (RBF) — Mean: {svm_scores.mean():.3f}, Std: {svm_scores.std():.3f}")

# Save models and scaler for later use
xgb.fit(X, y)
svm.fit(X_scaled, y)
joblib.dump(xgb,    r"C:\Users\esegb\OneDrive\Desktop\ML_Project\xgb_model.pkl")
joblib.dump(svm,    r"C:\Users\esegb\OneDrive\Desktop\ML_Project\svm_model.pkl")
joblib.dump(scaler, r"C:\Users\esegb\OneDrive\Desktop\ML_Project\scaler.pkl")
joblib.dump(le,     r"C:\Users\esegb\OneDrive\Desktop\ML_Project\label_encoder_xgb_svm.pkl")
print("\nModels saved.")