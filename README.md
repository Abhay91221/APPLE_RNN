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
