# STEP 6: EDA Graphs
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ── Load from project root ─────────────────────────────────────────────────
INPUT_PATH = r"C:\Users\esegb\OneDrive\Desktop\ML_PROJECT\feature_table.csv"

df = pd.read_csv(INPUT_PATH)
print(f"Loaded rows: {len(df)}")
print(f"Columns: {df.columns.tolist()}")

# ── PLOT 1: Boxplot of mean Bnorm per session ──────────────────────────────
plt.figure(figsize=(10, 5))
sns.boxplot(data=df, x="session", y="Bnorm_corr_mean")
plt.title("Bnorm Distribution per Session")
plt.xlabel("Session")
plt.ylabel("Mean Bnorm (nT)")
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig(r"C:\Users\esegb\OneDrive\Desktop\ML_PROJECT\plot_boxplot.png", dpi=150)
plt.show()
print("Plot 1 saved.")

# ── PLOT 2: Correlation matrix of engineered features ─────────────────────
feature_cols = [c for c in df.columns
                if c.endswith(("_mean", "_std", "_range", "_cv"))]
corr = df[feature_cols].corr()
plt.figure(figsize=(12, 10))
sns.heatmap(corr, cmap="coolwarm", center=0, vmin=-1, vmax=1)
plt.title("Feature Correlation Matrix")
plt.tight_layout()
plt.savefig(r"C:\Users\esegb\OneDrive\Desktop\ML_PROJECT\plot_correlation.png", dpi=150)
plt.show()
print("Plot 2 saved.")

# ── PLOT 3: Mean Bnorm per point_id coloured by session ───────────────────
# (replaces spatial heatmap since real x/y coords not yet assigned)
plt.figure(figsize=(14, 5))
plot_df = df.sort_values("Bnorm_corr_mean")
sns.barplot(data=plot_df, x="point_id", y="Bnorm_corr_mean", hue="session")
plt.title("Mean Bnorm per Grid Point (by Session)")
plt.xlabel("Point ID")
plt.ylabel("Mean Bnorm (nT)")
plt.xticks(rotation=90)
plt.legend(loc="upper left")
plt.tight_layout()
plt.savefig(r"C:\Users\esegb\OneDrive\Desktop\ML_PROJECT\plot_heatmap.png", dpi=150)
plt.show()
print("Plot 3 saved.")

# ── PLOT 4: Feature distributions per session (Bx, By, Bz, Bnorm means) ──
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
for ax, col in zip(axes.flatten(),
                   ["Bx_corr_mean", "By_corr_mean",
                    "Bz_corr_mean", "Bnorm_corr_mean"]):
    sns.histplot(data=df, x=col, hue="session", kde=True, ax=ax)
    ax.set_title(f"Distribution of {col}")
    ax.set_xlabel(col)
plt.suptitle("Feature Distributions by Session", y=1.02)
plt.tight_layout()
plt.savefig(r"C:\Users\esegb\OneDrive\Desktop\ML_PROJECT\plot_distributions.png", dpi=150)
plt.show()
print("Plot 4 saved.")

print("\nAll plots saved.")