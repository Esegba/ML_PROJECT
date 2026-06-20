import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.multioutput import MultiOutputRegressor
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

df = pd.read_csv(r"C:\Users\esegb\OneDrive\Desktop\ML_Project\dataset_clean\Scotiabank road data\0830_scoti bank road_16_30_1m\features_raw.csv")

feature_cols = ["Bx_corr", "By_corr", "Bz_corr", "Bnorm_corr"]
X  = df[feature_cols].values
y  = df[["x", "y"]].values   # target = [x, y] coordinate pairs
X_sc = StandardScaler().fit_transform(X)

cv = KFold(n_splits=5, shuffle=True, random_state=42)

def evaluate_regressor(name, model, X_data):
    # cross_val_predict gets predictions for every sample
    y_pred = cross_val_predict(model, X_data, y, cv=cv)
    mae  = mean_absolute_error(y, y_pred)
    rmse = np.sqrt(mean_squared_error(y, y_pred))
    r2   = r2_score(y, y_pred)
    print(f"{name}: MAE={mae:.3f}m  RMSE={rmse:.3f}m  R²={r2:.3f}")
    return {"Model": name, "MAE": mae, "RMSE": rmse, "R2": r2}

# MultiOutputRegressor wraps a single-output model to predict x AND y
models = {
    "RF Regressor": (MultiOutputRegressor(
        RandomForestRegressor(n_estimators=200, random_state=42)), X),
    "XGB Regressor": (MultiOutputRegressor(
        XGBRegressor(n_estimators=200, random_state=42)), X),
    "SVR (RBF)": (MultiOutputRegressor(
        SVR(kernel="rbf", C=10)), X_sc),
}

results = []
for name, (model, X_data) in models.items():
    results.append(evaluate_regressor(name, model, X_data))

pd.DataFrame(results).to_csv(
    r"C:\Users\esegb\OneDrive\Desktop\ML_Project\regression_results.csv", index=False)
print("\nSaved: regression_results.csv")