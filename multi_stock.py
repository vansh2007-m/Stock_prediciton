import pandas as pd
import yfinance as yf

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import TimeSeriesSplit
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score
import joblib
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
# --------------------------------------------------
# Stocks to compare
# --------------------------------------------------

stocks = [
    "TCS.NS",
    "INFY.NS",
    "RELIANCE.NS",
    "HDFCBANK.NS",
    "ICICIBANK.NS"
]


# --------------------------------------------------
# Function to train and evaluate one stock
# --------------------------------------------------

def train_stock_model(ticker):

    print("\n" + "=" * 50)
    print("Training:", ticker)
    print("=" * 50)

    # ---------------- Download data ----------------

    data = yf.download(
    ticker,
    period="15y",
    interval="1d",
    auto_adjust=False,
    progress=False
    )

    if data.empty:
        raise ValueError(f"No data downloaded for {ticker}")

    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    # ---------------- Feature Engineering ----------------

    data["MA5"] = data["Close"].rolling(window=5).mean()

    data["MA20"] = data["Close"].rolling(window=20).mean()

    data["MA_Ratio"] = data["MA5"] / data["MA20"]

    data["Daily_Return"] = data["Close"].pct_change()

    data["Volatility"] = data["Daily_Return"].rolling(window=20).std()

    data["Return_5d"] = data["Close"].pct_change(periods=5)

    data["Return_10d"] = data["Close"].pct_change(periods=10)

    # ---------------- Target ----------------

    close = data["Close"].squeeze()

    # Predict whether the next day's closing price is higher
    data["Target"] = (close.shift(-1) > close).astype(int)

    data = data.iloc[:-1]

    # ---------------- Data Cleaning ----------------

    data = data.replace(
        [float("inf"), float("-inf")],
        float("nan")
    )

    data = data.dropna()

    if data.empty:
        raise ValueError(f"Insufficient valid data for {ticker}")

    # ---------------- Features ----------------

    features = [
        "Open", "High", "Low", "Close", "Volume",
        "MA5", "MA20", "MA_Ratio",
        "Daily_Return", "Volatility",
        "Return_5d", "Return_10d"
    ]

    X = data[features]
    y = data["Target"]

    # ---------------- Train/Test Split ----------------

    split_index = int(len(X) * 0.8)

    if split_index <= 5 or split_index >= len(X):
        raise ValueError(f"Insufficient data for training/testing {ticker}")
    
    X_train = X.iloc[:split_index]
    X_test = X.iloc[split_index:]

    y_train = y.iloc[:split_index]
    y_test = y.iloc[split_index:]

    # ---------------- Cross-Validation ----------------

    tscv = TimeSeriesSplit(n_splits=5)

    rf_scores = []
    baseline_scores = []

    for fold, (train_index, val_index) in enumerate(
        tscv.split(X_train), 1
    ):

        X_train_cv = X_train.iloc[train_index]
        X_val_cv = X_train.iloc[val_index]

        y_train_cv = y_train.iloc[train_index]
        y_val_cv = y_train.iloc[val_index]

        # Same model parameters for every stock
        rf_model = RandomForestClassifier(
            n_estimators=100,
            max_depth=3,
            min_samples_split=15,
            min_samples_leaf=10,
            random_state=42
        )

        rf_model.fit(X_train_cv, y_train_cv)

        rf_predictions = rf_model.predict(X_val_cv)

        rf_accuracy = accuracy_score(
            y_val_cv,
            rf_predictions
        )

        # Fold-specific majority baseline
        majority_class = y_train_cv.mode()[0]

        baseline_predictions = [
            majority_class
        ] * len(y_val_cv)

        baseline_accuracy = accuracy_score(
            y_val_cv,
            baseline_predictions
        )

        rf_scores.append(rf_accuracy)
        baseline_scores.append(baseline_accuracy)

    # ---------------- Final Model ----------------

    final_model = RandomForestClassifier(
        n_estimators=100,
        max_depth=3,
        min_samples_split=15,
        min_samples_leaf=10,
        random_state=42
    )

    final_model.fit(X_train, y_train)
    
    model_path = BASE_DIR / f"{ticker}_random_forest_model.pkl"

    joblib.dump(final_model, model_path)

    print(f"Model saved for {ticker}")

    # ---------------- Evaluation ----------------

    final_predictions = final_model.predict(X_test)

    train_predictions = final_model.predict(X_train)

    train_accuracy = accuracy_score(
        y_train,
        train_predictions
    )

    test_accuracy = accuracy_score(
        y_test,
        final_predictions
    )

    # Test-set majority baseline
    baseline = DummyClassifier(
        strategy="most_frequent"
    )

    baseline.fit(X_train, y_train)

    baseline_predictions = baseline.predict(X_test)

    baseline_accuracy = accuracy_score(
        y_test,
        baseline_predictions
    )

    # ---------------- Results ----------------

    cv_accuracy = sum(rf_scores) / len(rf_scores)

    cv_baseline = sum(baseline_scores) / len(baseline_scores)

    print("Random Forest average:",
          f"{cv_accuracy * 100:.2f}%")

    print("Baseline average:",
          f"{cv_baseline * 100:.2f}%")

    print("Training Accuracy:",
          f"{train_accuracy * 100:.2f}%")

    print("Test Accuracy:",
          f"{test_accuracy * 100:.2f}%")

    print("Baseline Accuracy:",
          f"{baseline_accuracy * 100:.2f}%")

    # Return results for the comparison table
    return {
        "Ticker": ticker,
        "Training Accuracy": train_accuracy * 100,
        "CV Accuracy": cv_accuracy * 100,
        "CV Baseline": cv_baseline * 100,
        "Test Accuracy": test_accuracy * 100,
        "Test Baseline": baseline_accuracy * 100
    }


# --------------------------------------------------
# Train all stocks
# --------------------------------------------------

results = []

for ticker in stocks:

    try:
        result = train_stock_model(ticker)
        results.append(result)

    except Exception as e:
        print(f"Error training {ticker}: {e}")


# --------------------------------------------------
# Final comparison table
# --------------------------------------------------

results_df = pd.DataFrame(results)

print("\n" + "=" * 70)
print("MULTI-STOCK COMPARISON")
print("=" * 70)

print(results_df.to_string(index=False))
