# ============================================================
# Streamlit App - Material Demand Forecasting (Fixed Version)
# Compatible with CSV: materials_demand_2020_2025.csv
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
import math
import joblib
from io import BytesIO

# -------------------- PAGE CONFIG --------------------
st.set_page_config(page_title="Material Demand Forecasting", layout="wide")
st.title("📦 Material Demand Forecasting Dashboard (2020–2025)")

# -------------------- FILE UPLOAD --------------------
st.sidebar.header("Upload Dataset")
uploaded_file = st.sidebar.file_uploader("Upload materials_demand_2020_2025.csv", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    # ✅ FIX DATE PARSING ERROR HERE
    df['Date'] = pd.to_datetime(df['Date'], dayfirst=True, errors='coerce')

    st.subheader("📋 Dataset Preview")
    st.dataframe(df.head(10))

    # -------------------- MATERIAL SELECTION --------------------
    materials = df['Material'].unique()
    selected_material = st.selectbox("Select Material", materials)

    # -------------------- FORECAST FUNCTION --------------------
    def forecast_material(material):
        mat_data = df[df["Material"] == material].copy()
        mat_data = mat_data.sort_values("Date")

        # Handle missing or invalid dates
        mat_data = mat_data.dropna(subset=['Date'])

        # Feature Engineering
        mat_data["Year"] = mat_data["Date"].dt.year
        mat_data["Month"] = mat_data["Date"].dt.month
        mat_data["Day"] = mat_data["Date"].dt.day
        mat_data["DayOfWeek"] = mat_data["Date"].dt.dayofweek

        # Lag & Rolling Mean Features
        mat_data["Lag_1"] = mat_data["Demand"].shift(1)
        mat_data["Lag_3"] = mat_data["Demand"].shift(3)
        mat_data["Rolling_Mean_3"] = mat_data["Demand"].rolling(window=3).mean()
        mat_data = mat_data.dropna()

        # Train-test split
        X = mat_data[["Year", "Month", "Day", "DayOfWeek", "Price", "Stock_Level", "Lag_1", "Lag_3", "Rolling_Mean_3"]]
        y = mat_data["Demand"]

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

        # Model
        model = XGBRegressor(objective='reg:squarederror', n_estimators=150, learning_rate=0.1, random_state=42)
        model.fit(X_train, y_train)

        # Prediction
        y_pred = model.predict(X_test)
        mae = mean_absolute_error(y_test, y_pred)

        # Future Forecast (next 3 months)
        last_row = mat_data.iloc[-1]
        future_data = []
        for i in range(1, 4):
            new_date = last_row["Date"] + pd.DateOffset(months=i)
            future_data.append({
                "Year": new_date.year,
                "Month": new_date.month,
                "Day": new_date.day,
                "DayOfWeek": new_date.dayofweek,
                "Price": last_row["Price"],
                "Stock_Level": last_row["Stock_Level"],
                "Lag_1": last_row["Demand"],
                "Lag_3": last_row["Demand"],
                "Rolling_Mean_3": last_row["Demand"]
            })
        future_df = pd.DataFrame(future_data)
        future_pred = model.predict(future_df)
        future_df["Predicted_Demand"] = future_pred

        # EOQ (Economic Order Quantity)
        demand_mean = y.mean()
        holding_cost = 2.5
        ordering_cost = 120
        EOQ = math.sqrt((2 * demand_mean * ordering_cost) / holding_cost)

        return mat_data, y_test, y_pred, future_df, mae, EOQ

    # -------------------- RUN FORECAST --------------------
    mat_data, y_test, y_pred, future_df, mae, EOQ = forecast_material(selected_material)

    # -------------------- DISPLAY RESULTS --------------------
    st.markdown(f"### 📈 Forecast Results for **{selected_material}**")
    st.write(f"**Mean Absolute Error (MAE):** {mae:.2f}")
    st.write(f"**Economic Order Quantity (EOQ):** {EOQ:.2f}")

    # Plot actual vs predicted
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(mat_data["Date"].iloc[-len(y_test):], y_test, label="Actual Demand", marker="o")
    ax.plot(mat_data["Date"].iloc[-len(y_test):], y_pred, label="Predicted Demand", marker="x")
    ax.set_xlabel("Date")
    ax.set_ylabel("Demand")
    ax.set_title(f"Actual vs Predicted Demand for {selected_material}")
    ax.legend()
    st.pyplot(fig)

    # Future forecast chart
    st.subheader("🔮 Next 3-Month Demand Forecast")
    st.dataframe(future_df[["Year", "Month", "Predicted_Demand"]])

    fig2, ax2 = plt.subplots(figsize=(8, 4))
    ax2.plot(future_df["Month"], future_df["Predicted_Demand"], marker="o", color="green")
    ax2.set_xlabel("Month")
    ax2.set_ylabel("Predicted Demand")
    ax2.set_title(f"Future Forecast for {selected_material}")
    st.pyplot(fig2)

else:
    st.warning("📤 Please upload your dataset CSV file to start forecasting.")
