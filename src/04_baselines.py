from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
df = pd.read_csv(ROOT / "data" / "cleaned.csv", parse_dates=["Date"])
df = df.sort_values(["Store", "Dept", "Date"])

# Time-based split: last 12 weeks = validation
dates = sorted(df["Date"].unique())
val_start = dates[-12]
train = df[df["Date"] < val_start].copy()
val = df[df["Date"] >= val_start].copy()
print("Train:", train["Date"].min().date(), "to", train["Date"].max().date())
print("Val:  ", val["Date"].min().date(), "to", val["Date"].max().date())
print("Holiday weeks in validation:", val.loc[val["IsHoliday"], "Date"].nunique())

keys = ["Store", "Dept"]

# Baseline 1: naive = last observed training value, held flat
naive = train.groupby(keys)["Weekly_Sales"].last().rename("naive")
val = val.merge(naive, on=keys, how="left")

# Baseline 2: seasonal naive = same week last year (52 weeks earlier)
lookup = train[keys + ["Date", "Weekly_Sales"]].copy()
lookup["Date"] = lookup["Date"] + pd.Timedelta(weeks=52)
lookup = lookup.rename(columns={"Weekly_Sales": "seasonal_naive"})
val = val.merge(lookup, on=keys + ["Date"], how="left")

# Baseline 3: moving average of the last 4 training weeks, held flat
ma = (train.groupby(keys).tail(4)
      .groupby(keys)["Weekly_Sales"].mean().rename("moving_avg_4"))
val = val.merge(ma, on=keys, how="left")

# Fair comparison: only rows where all three baselines have a prediction
models = ["naive", "seasonal_naive", "moving_avg_4"]
n_before = len(val)
val = val.dropna(subset=models)
print(f"\nRows scored: {len(val)} of {n_before} "
      f"({n_before - len(val)} dropped: no history to predict from)")

# Metrics
def wmae(y, pred, is_holiday):
    w = np.where(is_holiday, 5, 1)
    return np.sum(w * np.abs(y - pred)) / np.sum(w)

rows = []
for m in models:
    err = val["Weekly_Sales"] - val[m]
    rows.append({
        "Model": m,
        "MAE": err.abs().mean(),
        "RMSE": np.sqrt((err ** 2).mean()),
        "WMAE": wmae(val["Weekly_Sales"], val[m], val["IsHoliday"]),
    })
results = pd.DataFrame(rows).round(2)
print("\n", results.to_string(index=False))

results.to_csv(ROOT / "data" / "baseline_results.csv", index=False)