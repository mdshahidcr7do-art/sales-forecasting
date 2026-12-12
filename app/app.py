from pathlib import Path
import pandas as pd
import streamlit as st

# 1. Load the saved predictions
df = pd.read_csv(Path(__file__).resolve().parent / "predictions.csv",
                 parse_dates=["Date"])

# 2. Title and description
st.title("Walmart Weekly Sales Forecast")
st.write("Random Forest forecast vs actual sales for the last 12 weeks of data.")

# 3. Dropdowns to pick a store and department
store = st.selectbox("Store", sorted(df["Store"].unique()))
depts = sorted(df[df["Store"] == store]["Dept"].unique())
dept = st.selectbox("Department", depts)

# 4. Keep only the chosen store and department
sel = df[(df["Store"] == store) & (df["Dept"] == dept)].sort_values("Date")
sel = sel.set_index("Date")

# 5. Line chart: actual vs model vs last year
chart = sel[["Weekly_Sales", "pred", "last_year"]]
chart.columns = ["Actual", "Random Forest", "Same week last year"]
st.line_chart(chart)

# 6. Error numbers
col1, col2 = st.columns(2)
col1.metric("MAE (this series)", f"${(sel['Weekly_Sales'] - sel['pred']).abs().mean():,.0f}")
col2.metric("MAE (all series)", f"${(df['Weekly_Sales'] - df['pred']).abs().mean():,.0f}")

st.caption("Validation period only. Department numbers are anonymized in the dataset.")