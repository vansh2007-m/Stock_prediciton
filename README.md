# Stock Price Direction Prediction

A machine learning project that predicts whether a stock's next trading day will be UP or DOWN.

## Project overview

I first developed a single-stock prediction pipeline using TCS historical data. After testing the initial model, I extended the project to multiple stocks.

The project focuses on using historical market data and technical indicators to train a Random Forest Classifier for next-day direction prediction.

## Features

- Historical stock-market data
- Moving averages (MA5 and MA20)
- Daily returns
- Volatility
- 5-day and 10-day returns
- Random Forest Classifier
- Single-stock experiment using TCS
- Multi-stock prediction
- Saved model loading using Joblib

## Project files

### `train_model.py`

Initial single-stock experiment using TCS historical data. This file was used to develop and evaluate the first version of the prediction pipeline.

### `multi_stock.py`

Extends the training pipeline to multiple stocks and trains a separate Random Forest model for each stock.

### `predict.py`

Loads the saved models, prepares the latest stock data, and predicts whether each stock's next trading day will be UP or DOWN.

## Technologies

- Python
- Pandas
- NumPy
- yfinance
- Scikit-learn
- Joblib

## How it works

Historical stock data
        ↓
Data preprocessing
        ↓
Feature engineering
        ↓
Random Forest training
        ↓
Model evaluation
        ↓
Saved model
        ↓
Next-day UP / DOWN prediction

## Example output

The prediction script displays the predicted direction and the model's estimated probabilities for each stock.

## Limitations

- Stock-market direction is difficult to predict accurately.
- Predictions are not guaranteed.
- Model performance may vary across stocks and market conditions.
- This project is for educational purposes and is not financial advice.

## Future improvements

- Improve feature engineering
- Compare additional machine learning algorithms
- Perform more extensive hyperparameter tuning
- Add a web interface for displaying predictions
- Explore additional market and financial features
