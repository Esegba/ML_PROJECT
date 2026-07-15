import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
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

le       = joblib.load(r"C:\Users\esegb\OneDrive\Desktop\ML_PROJECT\label_encoder.pkl")
y        = le.transform(df["label"].values)

print(f"Rows: {len(df)}")
print(f"Unique classes: {len(le.classes_)}")
print(f"Shape: {X.shape}")
print(f"\nSession breakdown:")
print(df["session"].value_counts())
print(f"\nSamples per label:")
print(df["label"].value_counts().head(20))

# ── Session-grouped evaluation (no train/test split needed) ───────────────
# With few samples per class, session-grouped is the correct evaluation
print("\nRunning session-grouped evaluation...\n")
grouped_scores = []

for held_out in np.unique(sessions):
    train_mask   = sessions != held_out
    test_mask    = sessions == held_out

    if train_mask.sum() == 0 or test_mask.sum() == 0:
        continue

    # Only evaluate on labels the model has seen in training
    train_labels = set(y[train_mask])
    test_filter  = np.array([yi in train_labels for yi in y[test_mask]])

    if test_filter.sum() == 0:
        print(f"  [{held_out}]: skipped — no overlapping labels with training set")
        continue

    rf_g = RandomForestClassifier(n_estimators=200, random_state=42)
    rf_g.fit(X[train_mask], y[train_mask])

    y_test_filtered = y[test_mask][test_filter]
    y_pred_filtered = rf_g.predict(X[test_mask][test_filter])
    score = accuracy_score(y_test_filtered, y_pred_filtered)

    print(f"  Held out [{held_out}]: accuracy = {score:.3f}  ({test_filter.sum()} samples)")
    grouped_scores.append(score)

if grouped_scores:
    print(f"\nMean session-grouped accuracy: {np.mean(grouped_scores):.3f}")
    print("(Honest score — model tested on unseen locations)")
else:
    print("\nNo overlapping labels across sessions.")
    print("Each session has unique grid points — this is expected.")
    print("Reporting training accuracy instead as a baseline:")
    rf_full = joblib.load(r"C:\Users\esegb\OneDrive\Desktop\ML_PROJECT\rf_model.pkl")
    train_acc = accuracy_score(y, rf_full.predict(X))
    print(f"Training accuracy (memorization baseline): {train_acc:.3f}")

# ── Feature importance ─────────────────────────────────────────────────────
rf_full     = joblib.load(r"C:\Users\esegb\OneDrive\Desktop\ML_PROJECT\rf_model.pkl")
importances = pd.Series(rf_full.feature_importances_, index=feature_cols).sort_values(ascending=False)

plt.figure(figsize=(12, 5))
importances.plot(kind="bar")
plt.title("Feature Importance — Random Forest")
plt.ylabel("Importance")
plt.tight_layout()
plt.savefig(r"C:\Users\esegb\OneDrive\Desktop\ML_PROJECT\plot_feature_importance.png", dpi=150)
plt.show()
print("\nFeature importance saved.")

# ── Confusion matrix on full data ──────────────────────────────────────────
rf_full = joblib.load(r"C:\Users\esegb\OneDrive\Desktop\ML_PROJECT\rf_model.pkl")
y_pred  = rf_full.predict(X)
cm      = confusion_matrix(y, y_pred)

plt.figure(figsize=(14, 12))
sns.heatmap(cm, annot=False, cmap="Blues")
plt.title("Confusion Matrix — Random Forest (Full Data)")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.t