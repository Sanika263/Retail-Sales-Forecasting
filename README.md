# 🛒 Retail Sales Forecasting

## 📌 Project Overview
This project focuses on forecasting weekly retail sales using classical
time-series models and machine learning techniques to support inventory
and demand planning decisions.

## 📊 Dataset
- Walmart Weekly Sales Dataset
- Store-level sales data with weekly frequency

## 🔧 Techniques Used
- Exploratory Data Analysis (EDA)
- Feature Engineering (Lag & Rolling Features)
- ARIMA & SARIMA Models
- Random Forest Regressor
- Model Evaluation using RMSE

## 📈 Results
| Model | RMSE |
|------|------|
| ARIMA | ~198k |
| SARIMA | ~175k |
| Random Forest | ~88k |

Random Forest significantly outperformed classical time-series models.

## 💡 Business Impact
- Enables accurate short-term demand forecasting
- Helps optimize inventory and staffing
- Reduces stockouts and overstock costs

## 🛠 Tech Stack
Python, Pandas, NumPy, Matplotlib, Scikit-learn, Statsmodels
