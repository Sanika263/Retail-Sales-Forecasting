import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
import os

# -----------------------------
# App Title
# -----------------------------
st.title("🛒 Retail Sales Forecasting App")
st.write("Forecast weekly retail sales using Machine Learning")

st.sidebar.header("⚙️ Model Settings")

n_estimators = st.sidebar.slider(
    "Number of Trees (Random Forest)",
    min_value=50,
    max_value=500,
    value=200,
    step=50
)

train_size = st.sidebar.slider(
    "Training Data Percentage",
    min_value=60,
    max_value=90,
    value=80,
    step=5
)


# -----------------------------
# Load Data (SAFE PATH)
# -----------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(
    BASE_DIR, "data", "processed", "feature_engineered_sales.csv"
)

df = pd.read_csv(DATA_PATH)
df['Date'] = pd.to_datetime(df['Date'])
df = df.sort_values('Date')

# -----------------------------
# Feature Engineering (ROBUST)
# -----------------------------
# Create missing features if they don't exist
if 'lag_1' not in df.columns:
    df['lag_1'] = df['Weekly_Sales'].shift(1)

if 'lag_2' not in df.columns:
    df['lag_2'] = df['Weekly_Sales'].shift(2)

if 'lag_3' not in df.columns:
    df['lag_3'] = df['Weekly_Sales'].shift(3)

if 'rolling_mean_4' not in df.columns:
    df['rolling_mean_4'] = df['Weekly_Sales'].rolling(4).mean()

if 'rolling_std_4' not in df.columns:
    df['rolling_std_4'] = df['Weekly_Sales'].rolling(4).std()

df.dropna(inplace=True)

# -----------------------------
# Prepare Train / Test Data
# -----------------------------
features = ['lag_1', 'lag_2', 'lag_3', 'rolling_mean_4', 'rolling_std_4']
X = df[features]
y = df['Weekly_Sales']

split = int(len(df) * 0.8)
X_train, X_test = X.iloc[:split], X.iloc[split:]
y_train, y_test = y.iloc[:split], y.iloc[split:]

# -----------------------------
# Train Model (Cached)
# -----------------------------
@st.cache_data
def train_model(n_estimators):
    model = RandomForestRegressor(
        n_estimators=n_estimators,
        random_state=42
    )
    model.fit(X_train, y_train)
    return model

model = train_model(n_estimators)


# -----------------------------
# Predictions & RMSE
# -----------------------------
preds = model.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, preds))

st.metric("📉 RMSE", f"{rmse:,.2f}")

st.write("### 🔧 Current Model Configuration")
st.write(f"- Trees: {n_estimators}")
st.write(f"- Train Size: {train_size}%")


# -----------------------------
# Plot Results
# -----------------------------
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(y_test.values, label="Actual")
ax.plot(preds, label="Predicted")
ax.set_title("Actual vs Predicted Weekly Sales")
ax.legend()
st.pyplot(fig)
