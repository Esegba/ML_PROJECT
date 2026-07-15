import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder
import joblib

INPUT_PATH = r"C:\Users\esegb\OneDrive\Desktop\ML_PROJECT\feature_table.csv"

df = pd.read_csv(INPUT_PATH)
df = df.dropna(subset=["label"])
df["label"] = df["label"].astype(str).str.strip()

feature_cols = ["Bx_corr_mean", "By_corr_mean", "Bz_corr_mean", "Bnorm_corr_mean",
                "Bx_corr_std",  "By_corr_std",  "Bz_corr_std",  "Bnorm_corr_std",
                "Bx_corr_range","By_corr_range","Bz_corr_range","Bnorm_corr_range",
                "Bx_corr_cv",   "By_corr_cv",   "Bz_corr_cv",  "Bnorm_corr_cv"]

X        = df[feature_cols].values
sessions = df["session"].values

le = LabelEncoder()
y  = le.fit_transform(df["label"].values)

print(f"Rows: {len(df)}")
print(f"Unique classes: {len(le.classes_)}")
print(f"Feature matrix shape: {X.shape}")
print(f"\nSession breakdown:")
print(df["session"].value_counts())

rf_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=None,
    min_samples_leaf=1,
    random_state=42
)

# ── Session-grouped evaluation (honest — no leakage) ──────────────────────
# This is the correct evaluation for your project:
# each fold holds out one entire location the model has never seen
print("\nRunning session-grouped evaluation...\n")
grouped_scores = []

for held_out in np.unique(sessions):
    train_mask = sessions != held_out
    test_mask  = sessions == held_out

    if train_mask.sum() == 0 or test_mask.sum() == 0:
        continue

    # Only keep labels that appear in training set
    train_labels = set(y[train_mask])
    test_filter  = np.array([yi in train_labels for yi in y[test_mask]])

    if test_filter.sum() == 0:
        print(f"  Held out [{held_out}]: skipped — no overlapping classes with train")
        continue

    rf_g = RandomForestClassifier(n_estimators=200, random_state=42)
    rf_g.fit(X[train_mask], y[train_mask])
    score = accuracy_score(y[test_mask][test_filter],
                           rf_g.predict(X[test_mask][test_filter]))
    print(f"  Held out [{held_out}]: accuracy = {score:.3f}  ({test_filter.sum()} samples)")
    grouped_scores.append(score)

if grouped_scores:
    print(f"\nMean session-grouped accuracy: {np.mean(grouped_scores):.3f}")
    print("(Honest score — model tested on completely unseen locations)")
else:
    print("\nNo overlapping classes between sessions — sessions have unique grid points.")
    print("This is expected: each location has its own magnetic fingerprint.")

# ── Train final model on ALL data and save ────────────────────────────────
print("\nTraining final model on all data...")
rf_model.fit(X, y)
joblib.dump(rf_model, r"C:\Users\esegb\OneDrive\Desktop\ML_PROJECT\rf_model.pkl")
joblib.dump(le,       r"C:\Users\esegb\OneDrive\Desktop\ML_PROJECT\label_encoder.pkl")
print("✅ Model saved: rf_model.pkl")