import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder
import joblib    # for saving the trained model

df = pd.read_csv(r"C:\Users\esegb\OneDrive\Desktop\ML_Project\dataset_clean\Scotiabank road data\0830_scoti bank road_16_30_1m\features_raw.csv")

# --- Select feature columns ---
feature_cols = ["Bx_corr", "By_corr", "Bz_corr", "Bnorm_corr"]
X = df[feature_cols].values                  # features matrix (rows=samples, cols=features)
y_raw = df["label"].astype(str).to_numpy()    # target labels (1638, 1642, ...)

# Convert text labels to numbers (0, 1, 2...)
le = LabelEncoder()
y = le.fit_transform(y_raw)
print(f"Classes: {le.classes_}")
print(f"Feature matrix shape: {X.shape}")

# --- Create the Random Forest model ---
rf_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=None,        # trees can grow as deep as needed
    min_samples_leaf=2,    # each leaf needs at least 2 samples
    random_state=42
)

# StratifiedKFold ensures each fold has the same class proportions
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(rf_model, X, y, cv=cv, scoring="accuracy")

print(f"\n5-Fold CV Accuracies: {scores.round(3)}")
print(f"Mean accuracy: {scores.mean():.3f}")
print(f"Std deviation: {scores.std():.3f}")

# Train final model on ALL data and save it
rf_model.fit(X, y)
joblib.dump(rf_model, r"C:\Users\esegb\OneDrive\Desktop\ML_Project\rf_model.pkl")
joblib.dump(le,       r"C:\Users\esegb\OneDrive\Desktop\ML_Project\label_encoder.pkl")
print("\nModel saved: rf_model.pkl")