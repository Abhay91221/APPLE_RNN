# Equity Closing Price Forecasting System

A Streamlit web application for evaluating and running inference with a trained Keras SimpleRNN model (`APPL_RNN.keras`) on daily equity market data from Alpha Vantage.

## Setup Instructions

1. Place `app.py`, `requirements.txt`, and your trained `APPL_RNN.keras` model file in the same directory.
2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Start the Streamlit server:
   ```bash
   streamlit run app.py
   ```

## Live data
The Alpha Vantage key is set in `app.py` (`API_KEY`), so no input or secrets are needed.
Prices are cached for 6 hours and each download is saved to `data/latest_prices.csv`, which is used if the API is busy.

## Deploy on Streamlit Community Cloud
Push every file in this folder to GitHub (keep the folder layout) and create the app with `app.py` as the main file.
TensorFlow is not required: `rnn.py` runs the model with NumPy, so any Python version works.
