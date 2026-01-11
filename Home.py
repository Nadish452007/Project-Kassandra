import pickle
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score
import matplotlib.pyplot as plt
import streamlit as st
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

with open("Project Kassandra.sav", "rb") as f:
    pipeline = pickle.load(f)

test_inputs_col = pd.read_csv("test_inputs.csv")
test_target_col = pd.read_csv("test_targets.csv")["Close"]
df=pd.read_excel("stock_dataset_10k_updated_dates.xlsx")
train_input_col=pd.read_csv("train_inputs.csv")
train_target_col=pd.read_csv("train_target.csv")
prediction = pipeline.predict(test_inputs_col)
st.markdown("<h1 style='text-align:center;'>Project Kassandra: Universal Sentiment Engine for Stock Price Prediction</h1>",unsafe_allow_html=True)
st.markdown("---")
st.subheader("Summary")
st.write("Goal: Predict next-day closing prices for target stocks (e.g., TSLA) by integrating traditional market data (Open, High, Low, Close, Volume) with alternative sentiment indicators derived from news, social media, and search trends.Hypothesis: Stock price movements are influenced by not just numeric market data but also human behavior and mass psychology, captured through multi-source sentiment signals.")
st.subheader("Alternative Data Sources & Features")
st.write("Feature A: News Sentiment")
st.write("Source: Financial news aggregators (Google News Finance, Reuters)Method: NLP sentiment scoring via VADER lexiconPurpose: Capture market-moving news impact on investor behaviorMetric: Daily compound polarity score (-1 to +1) indicating bullish or bearish sentiment")
st.write("Feature B: Reddit Community Sentiment")

st.write("Source: Reddit API (subreddits like r/WallStreetBets)Method: Social media sentiment analysis tuned for slang and informal languagePurpose: Detect retail investor hype, FOMO, or fear influencing volatilityMetric: Average daily sentiment score (-1 to +1)")

st.subheader("Data Alignment & Leakage Prevention")
st.write("Sentiment and trend data is lagged to only use information available up to market close (T-0) for predicting next day’s close (T+1).Strict temporal separation ensures no future data leakage, maintaining model integrity and compliance with competition rules.")


from io import BytesIO
def to_excel(df):
    buffer = BytesIO()
    df.to_excel(buffer, index=False, engine='xlsxwriter')
    buffer.seek(0)
    return buffer

st.download_button(
    label="Download Excel",
    data=to_excel(df),
    file_name="stock_dataset_10k_updated_dates.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

st.subheader("Metrics Evaluation ")
st.markdown("---")
st.write("mae:3370.872956630014")
st.write("r2:-63.9440613516052")
mae = mean_absolute_error(test_target_col, prediction)
r2 = r2_score(test_target_col, prediction)

print(f"MAE: {mae:.4f}")
print(f"R2 Score: {r2:.4f}")

st.subheader("Actual vs Predicted Close Price")
fig, ax = plt.subplots(figsize=(12, 6))
x_axis = np.arange(len(test_target_col))
ax.scatter(x_axis, test_target_col, label='Actual', alpha=0.7)
ax.plot(x_axis, prediction, label='Predicted', color='red', linewidth=2)
ax.set_xlabel("Sample Index")
ax.set_ylabel("Close Price")
ax.legend()
st.pyplot(fig)

st.subheader("Residual Plot (Actual - Predicted)")
residuals = test_target_col - prediction
fig2, ax2 = plt.subplots(figsize=(12, 6))
ax2.scatter(x_axis, residuals, alpha=0.7)
ax2.hlines(y=0, xmin=0, xmax=len(residuals), colors='r', linestyles='dashed')
ax2.set_xlabel("Sample Index")
ax2.set_ylabel("Residual")
st.pyplot(fig2)


