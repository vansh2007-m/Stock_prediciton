import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import TimeSeriesSplit
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report
import joblib
import yfinance as yf

data = yf.download(
    "TCS.NS",
    period="15y",
    interval="1d",
    auto_adjust=False,
    progress=False
)

if data.empty:
    raise ValueError(f"No data downloaded for TCS.NS")

if isinstance(data.columns, pd.MultiIndex):
    data.columns = data.columns.get_level_values(0)

#--------------Feature Engineering-------------------------------------------------------------------

data["MA5"] = data["Close"].rolling(window=5).mean()

data["MA20"] = data["Close"].rolling(window=20).mean()

data["MA_Ratio"] = data["MA5"] / data["MA20"]

data["Daily_Return"] = data["Close"].pct_change()

data["Volatility"] = data["Daily_Return"].rolling(window=20).std()

data["Return_5d"] = data["Close"].pct_change(periods=5)

data["Return_10d"] = data["Close"].pct_change(periods=10)

#---------------------------------Target features----------------------------------------------------

close = data["Close"].squeeze()

data["Target"] = (close.shift(-1) > close).astype(int)

data = data.iloc[:-1]

#---------------------------------Data Cleaning-------------------------------------------------------
data = data.replace([float("inf"), float("-inf")], float("nan"))
data = data.dropna()
print(data.isna().sum())

features = ["Open", "High", "Low", "Close", "Volume",
            "MA5", "MA20","MA_Ratio", "Daily_Return","Volatility",
            "Return_5d","Return_10d"]

X = data[features]
y = data["Target"]

#-------------------------------Data Splitting-----------------------------------------------------------

split_index = int(len(X) * 0.8)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

# Check shapes
print("X_train:", X_train.shape)
print("X_test:", X_test.shape)
print("y_train:", y_train.shape)
print("y_test:", y_test.shape)

#-----------------------------------------------------------------------------

tscv = TimeSeriesSplit(n_splits=5)

rf_scores = []
baseline_scores = []

for fold, (train_index, val_index) in enumerate(tscv.split(X_train), 1):

    X_train_cv = X_train.iloc[train_index]
    X_val_cv = X_train.iloc[val_index]

    y_train_cv = y_train.iloc[train_index]
    y_val_cv = y_train.iloc[val_index]

    # -----------------------------
    # 1. Train Random Forest
    # -----------------------------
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

    # -----------------------------
    # 2. Create baseline prediction
    # -----------------------------
    # Predict whichever class appears most
    # in the training portion of this fold.

    majority_class = y_train_cv.mode()[0]

    baseline_predictions = [
        majority_class
    ] * len(y_val_cv)

    baseline_accuracy = accuracy_score(
        y_val_cv,
        baseline_predictions
    )

    # -----------------------------
    # 3. Store results
    # -----------------------------
    rf_scores.append(rf_accuracy)
    baseline_scores.append(baseline_accuracy)

    print(f"\nFold {fold}")
    print(f"Random Forest accuracy: {rf_accuracy * 100:.2f}%")
    print(f"Baseline accuracy:      {baseline_accuracy * 100:.2f}%")


print("\n==============================")
print("CROSS-VALIDATION RESULTS")
print("==============================")

print(
    f"Random Forest average: "
    f"{sum(rf_scores) / len(rf_scores) * 100:.2f}%"
)

print(
    f"Baseline average:      "
    f"{sum(baseline_scores) / len(baseline_scores) * 100:.2f}%"
)

#-------------------------------Model training------------------------------------------------------
# FINAL RANDOM FOREST MODEL
final_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=3,
    min_samples_split=15,
    min_samples_leaf=10,
    random_state=42
)
# Train on all training data
final_model.fit(X_train, y_train)

# Predict on the untouched test data
final_predictions = final_model.predict(X_test)

# Accuracy on training data
train_predictions = final_model.predict(X_train)

train_accuracy = accuracy_score(
    y_train,
    train_predictions
)

print("Training Accuracy:", train_accuracy * 100, "%")

final_accuracy = accuracy_score(
    y_test,
    final_predictions
)

print("\n==============================")
print("FINAL MODEL")
print("==============================")

print("Test Accuracy:", final_accuracy * 100, "%")


#-------------------------------Evaluation----------------------------------------------------------

cm = confusion_matrix(y_test, final_predictions)
print(cm)

print(classification_report(y_test, final_predictions))

print("\nTarget distribution in training data:")
print(y_train.value_counts())

print("\nTarget distribution in test data:")
print(y_test.value_counts())

print("\nFinal prediction distribution:")
print(pd.Series(final_predictions).value_counts())

# ------------------------------- Feature Importance -----------------------------------------------

importance = final_model.feature_importances_

for feature, value in zip(features, importance):
    print(feature, ":", value)

#---------------------------------Baseline model----------------------------------------------------

baseline = DummyClassifier(strategy="most_frequent")

baseline.fit(X_train, y_train)

baseline_pred = baseline.predict(X_test)

baseline_accuracy = accuracy_score(y_test, baseline_pred)

print("Baseline Accuracy:", baseline_accuracy * 100, "%")

# ---------------- Save Final Model ----------------

joblib.dump(final_model, "tcs_random_forest_model.pkl")

print("Final model saved successfully!")

