import yfinance as yf
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
import pickle
import os

# --- Configuration ---
TICKER = 'AAPL'
START_DATE = '2015-01-01'
END_DATE = '2025-01-01'
TIME_STEPS = 60 # Number of past days' data to use for prediction
MODEL_PATH = 'model/stock_predictor.h5'
SCALER_PATH = 'model/scaler.pkl'

# --- Ensure model directory exists ---
os.makedirs('model', exist_ok=True)

# --- 1. Data Fetching and Preprocessing ---
print("Fetching stock data...")
data = yf.download(TICKER, start=START_DATE, end=END_DATE)
close_prices = data['Close'].values.reshape(-1, 1)

# Scale data to be between 0 and 1
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_prices = scaler.fit_transform(close_prices)

# --- 2. Create Training Data ---
X_train = []
y_train = []
for i in range(TIME_STEPS, len(scaled_prices)):
    X_train.append(scaled_prices[i-TIME_STEPS:i, 0])
    y_train.append(scaled_prices[i, 0])

X_train, y_train = np.array(X_train), np.array(y_train)

# Reshape data for LSTM model [samples, time_steps, features]
X_train = np.reshape(X_train, (X_train.shape[0], X_train.shape[1], 1))

# --- 3. Build the LSTM Model ---
print("Building the LSTM model...")
model = Sequential([
    LSTM(units=50, return_sequences=True, input_shape=(X_train.shape[1], 1)),
    Dropout(0.2),
    LSTM(units=50, return_sequences=True),
    Dropout(0.2),
    LSTM(units=50),
    Dropout(0.2),
    Dense(units=1)
])

model.compile(optimizer='adam', loss='mean_squared_error')
model.summary()

# --- 4. Train the Model ---
print("Training the model... This may take a while.")
model.fit(X_train, y_train, epochs=25, batch_size=32)

# --- 5. Save the Model and Scaler ---
print(f"Saving model to {MODEL_PATH}")
model.save(MODEL_PATH)

print(f"Saving scaler to {SCALER_PATH}")
with open(SCALER_PATH, 'wb') as f:
    pickle.dump(scaler, f)

print("Training complete and artifacts saved.")