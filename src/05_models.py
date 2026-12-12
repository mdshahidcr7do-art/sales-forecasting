from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

ROOT = Path(__file__).resolve().parent.parent
df = pd.read_csv(ROOT / "data" / "cleaned.csv", parse_dates=["Date"])

# 1. Last 12 weeks = validation (decided before anything else)
val_start = sorted(df["Date"].unique())[-12]

# 2. New feature: sales in the same week last year (52 weeks earlier)
last_year = df[["Store", "Dept", "Date", "Weekly_Sales"]].copy()
last_year["Date"] = last_year["Date"] + pd.Timedelta(weeks=52)
last_year = last_year.rename(columns={"Weekly_Sales": "last_year"})
df = df.merge(last_year, on=["Store", "Dept", "Date"], how="left")

# 3. Date features
df["week"] = df["Date"].dt.isocalendar().week.astype(int)
df["month"] = df["Date"].dt.month
df["IsHoliday"] = df["IsHoliday"].astype(int)

# 4. Keep only rows that have a last-year value
df = df.dropna(subset=["last_year"])

# 5. Inputs (X) and target (y)
features = ["Store", "Dept", "Type", "Size", "IsHoliday", "week", "month", "last_year"]
X = pd.get_dummies(df[features], columns=["Store", "Dept", "Type"], dtype=int)
y = df["Weekly_Sales"]

# 6. Split by time, never randomly
is_val = df["Date"] >= val_start
X_train, y_train = X[~is_val], y[~is_val]
X_val, y_val = X[is_val], y[is_val]
holiday_val = df.loc[is_val, "IsHoliday"]

# 7. Scoring: MAE, RMSE and WMAE (holiday weeks count 5x)
def scores(pred):
    err = y_val - pred
    w = np.where(holiday_val == 1, 5, 1)
    return {"MAE": err.abs().mean(),
            "RMSE": np.sqrt((err ** 2).mean()),
            "WMAE": (w * err.abs()).sum() / w.sum()}

# 8. Models
results = {}
results["seasonal_naive (baseline)"] = scores(df.loc[is_val, "last_year"].values)

models = {
    "linear_regression": LinearRegression(),
    "decision_tree": DecisionTreeRegressor(max_depth=12, random_state=42),
    "random_forest": RandomForestRegressor(n_estimators=100, max_depth=12,
                                           random_state=42, n_jobs=-1),
}
for name, model in models.items():
    model.fit(X_train, y_train)
    results[name] = scores(model.predict(X_val))

out = pd.DataFrame(results).T.round(2)
print("Rows scored:", len(X_val))
print(out)
out.to_csv(ROOT / "data" / "model_results.csv")

import matplotlib.pyplot as plt

rf = models["random_forest"]
pred = rf.predict(X_val)

# 1. Which inputs did the Random Forest use most?
importance = pd.Series(rf.feature_importances_, index=X.columns)
print("\nTop 10 important features:")
print(importance.sort_values(ascending=False).head(10).round(3))

# 2. Which departments cause the most error?
check = df.loc[is_val, ["Date", "Store", "Dept", "Weekly_Sales", "last_year"]].copy()
check["pred"] = pred
check["abs_err"] = (check["Weekly_Sales"] - check["pred"]).abs()
by_dept = check.groupby("Dept")["abs_err"].sum().sort_values(ascending=False)
print("\nShare of total error, top 10 departments:")
print((by_dept.head(10) / by_dept.sum()).round(3))

# 3. Actual vs predicted total sales over the 12 validation weeks
weekly = check.groupby("Date")[["Weekly_Sales", "pred"]].sum()
weekly.columns = ["Actual", "Predicted"]
weekly.plot(figsize=(10, 4), marker="o")
plt.title("Actual vs predicted weekly sales (Random Forest, validation weeks)")
plt.ylabel("Total sales ($)")
plt.tight_layout()
(ROOT / "images").mkdir(exist_ok=True)
plt.savefig(ROOT / "images" / "09_actual_vs_predicted.png", dpi=120)
plt.close()
print("\nChart saved to images/09_actual_vs_predicted.png")

(ROOT / "app").mkdir(exist_ok=True)
check[["Date", "Store", "Dept", "Weekly_Sales", "pred", "last_year"]].to_csv(
    ROOT / "app" / "predictions.csv", index=False)
print("Saved app/predictions.csv")