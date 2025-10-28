# ⚡ Smart Energy Consumption Analyzer
# Author: Your Name

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Step 1: Generate simulated daily energy usage data
def generate_data(days=30):
    np.random.seed(42)
    base_usage = 15  # average kWh per day
    trend = np.linspace(0, 5, days)  # gradual increase over time
    random_noise = np.random.normal(0, 2, days)
    usage = base_usage + trend + random_noise
    dates = pd.date_range(start="2025-01-01", periods=days)
    return pd.DataFrame({"Date": dates, "Usage_kWh": usage})

# Step 2: Train a Linear Regression model
def train_model(df):
    X = np.arange(len(df)).reshape(-1, 1)
    y = df["Usage_kWh"].values
    model = LinearRegression()
    model.fit(X, y)
    return model

# Step 3: Predict future energy usage
def predict_future(model, df, future_days=7):
    future_X = np.arange(len(df), len(df) + future_days).reshape(-1, 1)
    predictions = model.predict(future_X)
    future_dates = pd.date_range(start=df["Date"].iloc[-1] + pd.Timedelta(days=1), periods=future_days)
    return pd.DataFrame({"Date": future_dates, "Predicted_kWh": predictions})

# Step 4: Display results with sustainability insights
def analyze(df, future_df):
    print("⚡ Smart Energy Analyzer Report ⚡\n")
    print("📅 Historical Data (Last 5 Days):")
    print(df.tail(5), "\n")
    print("🔮 Predicted Next 7 Days Energy Usage:")
    print(future_df, "\n")

    avg_usage = df["Usage_kWh"].mean()
    future_avg = future_df["Predicted_kWh"].mean()

    if future_avg > avg_usage:
        print("🌡️ Tip: Energy use is rising! Try using energy-efficient appliances or solar energy sources.")
    else:
        print("✅ Great! Your energy usage trend looks stable and sustainable.")

    # Plot usage trends
    plt.figure(figsize=(10,5))
    plt.plot(df["Date"], df["Usage_kWh"], label="Past Usage", marker='o')
    plt.plot(future_df["Date"], future_df["Predicted_kWh"], label="Predicted Usage", linestyle="--", color="orange")
    plt.title("Smart Energy Consumption Analysis")
    plt.xlabel("Date")
    plt.ylabel("Energy Usage (kWh)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig('energy_analysis.png')
    print("📊 Plot saved as 'energy_analysis.png'")

# Step 5: Main execution
if __name__ == "__main__":
    print("🔋 Training Smart Energy Analyzer...\n")
    df = generate_data()
    model = train_model(df)
    future_df = predict_future(model, df)
    analyze(df, future_df)
