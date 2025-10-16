from flask import Flask, request, jsonify
from flask_cors import CORS
import yfinance as yf
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler
import pickle
import traceback

# Initialize Flask app
app = Flask(__name__)
CORS(app)

# --- Load Model ---
# NOTE: We are no longer using the saved scaler.pkl file.
try:
    model = load_model('model/stock_predictor.h5')
except Exception as e:
    print(f"--- FATAL ERROR: Could not load model. Error: {e} ---")
    model = None

TIME_STEPS = 60 # This must be the same as the value used during training

@app.route('/predict', methods=['GET'])
def predict():
    if not model:
        return jsonify({'error': 'The machine learning model is not loaded. Check the server logs.'}), 500

    ticker = request.args.get('ticker')
    if not ticker:
        return jsonify({'error': 'A stock ticker symbol is required.'}), 400

    try:
        # --- 1. Fetch historical data ---
        # Fetching 1 year of data is sufficient to get the last 60 steps for prediction
        data = yf.download(ticker, period='1y', interval='1d')
        if data.empty:
            return jsonify({'error': f"No data found for ticker '{ticker}'. It may be an invalid symbol."}), 404

        # --- 2. Prepare data with a new scaler created on-the-fly ---
        close_prices = data['Close'].values.reshape(-1, 1)
        
        # Create and fit a new scaler specifically for this stock's data
        scaler = MinMaxScaler(feature_range=(0, 1))
        scaled_prices = scaler.fit_transform(close_prices)
        
        # Get the last 60 data points to make the next prediction
        last_known_data = scaled_prices[-TIME_STEPS:]
        prediction_input = np.reshape(last_known_data, (1, TIME_STEPS, 1))

        # --- 3. Make predictions iteratively for the next 7 days ---
        predictions = []
        current_input = prediction_input
        
        for _ in range(7):
            predicted_scaled_price = model.predict(current_input)
            predictions.append(predicted_scaled_price[0, 0])
            
            # Update the input sequence: remove the first step and append the latest prediction
            new_input_step = predicted_scaled_price.reshape(1, 1, 1)
            current_input = np.append(current_input[:, 1:, :], new_input_step, axis=1)

        # --- 4. Inverse transform predictions to get actual price values ---
        predicted_prices = scaler.inverse_transform(np.array(predictions).reshape(-1, 1))
        
        # --- 5. Format the data for the JSON response ---
        # Get the last 90 days for historical context on the chart
        historical_slice = data['Close'][-90:]

# Ensure the index is datetime and safely converted to string keys
        historical_slice.index = pd.to_datetime(historical_slice.index, errors='coerce')

# Convert Series to a clean Python dictionary
        historical_data = {
            str(date.date()): float(value) 
            for date, value in zip(historical_slice.index, historical_slice.values)
}
        
        # Generate future dates for the predictions
        last_historical_date = historical_slice.index[-1]
        prediction_dates = [(last_historical_date + pd.DateOffset(days=i)).strftime('%Y-%m-%d') for i in range(1, 8)]
        
        # Combine prediction dates with predicted prices
        prediction_data = {date: float(price[0]) for date, price in zip(prediction_dates, predicted_prices)}

        return jsonify({
            'historical': historical_data,
            'prediction': prediction_data
        })

    except Exception as e:
        # Print the full, detailed error to the backend terminal
        print("--- AN ERROR OCCURRED DURING PREDICTION ---")
        traceback.print_exc()
        return jsonify({'error': f"An internal server error occurred: {e}"}), 500

if __name__ == '__main__':
    print("--- Starting Flask Server ---")
    app.run(debug=True, port=5000)