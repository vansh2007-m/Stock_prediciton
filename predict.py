from pathlib import Path
import pandas as pd
import yfinance as yf
import joblib

BASE_DIR = Path(__file__).resolve().parent

# Stocks for which we trained models
stocks = [
    "TCS.NS",
    "INFY.NS",
    "RELIANCE.NS",
    "HDFCBANK.NS",
    "ICICIBANK.NS"
]


# These features must be exactly the same
# as the features used during training
features = [
    "Open",
    "High",
    "Low",
    "Close",
    "Volume",
    "MA5",
    "MA20",
    "MA_Ratio",
    "Daily_Return",
    "Volatility",
    "Return_5d",
    "Return_10d"
]


def predict_stock(ticker):

    print("\n" + "=" * 50)
    print("Prediction for:", ticker)
    print("=" * 50)

    # 1. Load the trained model
    model_path = BASE_DIR / f"{ticker}_random_forest_model.pkl"

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}. Run multi_stock.py first."
       )

    model = joblib.load(model_path)

    # 2. Download recent data
    data = yf.download(
        ticker,
        period="6mo",
        interval="1d",
        auto_adjust=False
    )

    if data.empty:
        raise ValueError(f"No data downloaded for {ticker}")

    # 3. Handle MultiIndex columns from yfinance
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    # 4. Create the same features used during training
    data["MA5"] = data["Close"].rolling(window=5).mean()

    data["MA20"] = data["Close"].rolling(window=20).mean()

    data["MA_Ratio"] = data["MA5"] / data["MA20"]

    data["Daily_Return"] = data["Close"].pct_change()

    data["Volatility"] = (
        data["Daily_Return"].rolling(window=20).std()
    )

    data["Return_5d"] = data["Close"].pct_change(periods=5)

    data["Return_10d"] = data["Close"].pct_change(periods=10)

    # 5. Remove invalid and missing values
    data = data.replace(
        [float("inf"), float("-inf")],
        float("nan")
    )

    data = data.dropna()

    if data.empty:
        raise ValueError(f"Insufficient valid data for {ticker}")
    
    # 6. Select the latest available trading day's data
    latest_data = data[features].iloc[[-1]]

    # 7. Make prediction
    prediction = model.predict(latest_data)[0]

    # 8. Get prediction probabilities
    probabilities = model.predict_proba(latest_data)[0]

    # 9. Convert prediction into readable output
    direction = "UP" if prediction == 1 else "DOWN"

    up_probability = probabilities[1] * 100
    down_probability = probabilities[0] * 100

    # 10. Display results
    print("Latest available date:", data.index[-1].date())

    print("Predicted direction:", direction)

    print(
        "Probability of UP:",
        f"{up_probability:.2f}%"
    )

    print(
        "Probability of DOWN:",
        f"{down_probability:.2f}%"
    )

    # 11. Return results for the final table
    return {
        "Ticker": ticker,
        "Date": data.index[-1].date(),
        "Prediction": direction,
        "UP Probability": up_probability,
        "DOWN Probability": down_probability
    }


# Store predictions for all stocks
results = []


# Predict each stock
for ticker in stocks:

    try:
        result = predict_stock(ticker)
        results.append(result)

    except Exception as e:

        print(f"Error predicting {ticker}: {e}")


# Convert results into a DataFrame
results_df = pd.DataFrame(results)


# Display final summary
print("\n" + "=" * 70)
print("MULTI-STOCK PREDICTIONS")
print("=" * 70)

print(results_df.to_string(index=False))
