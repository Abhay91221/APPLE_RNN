import os
import requests
import numpy as np
import pandas as pd
import streamlit as st
import keras
import plotly.graph_objects as go
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# -----------------------------------------------------------------------------
# Page Configuration & Styling
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="AAPL Equity Forecasting | SimpleRNN",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2rem;
        }
        div[data-testid="stMetric"] {
            background-color: #f8f9fa;
            border: 1px solid #e9ecef;
            padding: 1rem;
            border-radius: 6px;
        }
        h1, h2, h3 {
            font-weight: 600;
            letter-spacing: -0.01em;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# Data & Model Helper Functions
# -----------------------------------------------------------------------------
MODEL_PATH = "APPL_RNN.keras"
DEFAULT_API_KEY = "DQM8O61Z6V58WXO4"
TIME_STEPS = 10


@st.cache_resource
def load_rnn_model(model_path: str):
    """Loads the compiled Keras SimpleRNN model from disk."""
    if not os.path.exists(model_path):
        return None
    return keras.models.load_model(model_path)


@st.cache_data(ttl=3600)
def fetch_alpha_vantage_daily(symbol: str, api_key: str) -> pd.DataFrame:
    """Fetches daily OHLCV market data from Alpha Vantage API."""
    url = "https://www.alphavantage.co/query"
    params = {
        "function": "TIME_SERIES_DAILY",
        "symbol": symbol.strip().upper(),
        "apikey": api_key.strip(),
    }
    response = requests.get(url, params=params, timeout=15)
    response.raise_for_status()
    payload = response.json()

    if "Time Series (Daily)" not in payload:
        error_msg = (
            payload.get("Note")
            or payload.get("Information")
            or payload.get("Error Message")
            or "Unexpected API response structure."
        )
        raise ValueError(error_msg)

    df = pd.DataFrame.from_dict(payload["Time Series (Daily)"], orient="index")
    df.columns = ["Open", "High", "Low", "Close", "Volume"]
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()
    df = df.astype(float)
    return df


def prepare_sequences(scaled_series: np.ndarray, time_steps: int):
    """Creates sliding window sequences matching the training pipeline."""
    X, y = [], []
    for i in range(time_steps, len(scaled_series)):
        X.append(scaled_series[i - time_steps : i, 0])
        y.append(scaled_series[i, 0])
    X = np.array(X)
    y = np.array(y)
    X = X.reshape((X.shape[0], X.shape[1], 1))
    return X, y


# -----------------------------------------------------------------------------
# Sidebar Controls
# -----------------------------------------------------------------------------
with st.sidebar:
    st.header("Configuration")
    st.markdown("Configure market data parameters and model inputs.")

    ticker = st.text_input("Equity Symbol", value="AAPL")
    api_key = st.text_input(
        "Alpha Vantage API Key",
        value=DEFAULT_API_KEY,
        type="password",
    )
    train_ratio = st.slider(
        "Evaluation Split (Train Ratio)",
        min_value=0.60,
        max_value=0.90,
        value=0.80,
        step=0.05,
        help="Chronological split ratio used for out-of-sample test metrics.",
    )

    st.divider()
    st.subheader("Model Specification")
    st.markdown(
        f"""
        - **Artifact:** `{MODEL_PATH}`
        - **Architecture:** Sequential SimpleRNN (50 units, tanh) + Dense (1)
        - **Lookback Window:** {TIME_STEPS} Trading Days
        - **Scaling:** MinMaxScaler [0, 1]
        """
    )

    run_analysis = st.button("Refresh Market Data", use_container_width=True)

# -----------------------------------------------------------------------------
# Main Application Header
# -----------------------------------------------------------------------------
st.title("Equity Closing Price Forecasting System")
st.markdown(
    "Time-series inference and out-of-sample validation powered by a trained Keras SimpleRNN model."
)
st.divider()

# Load Model
model = load_rnn_model(MODEL_PATH)
if model is None:
    st.error(
        f"Model file '{MODEL_PATH}' was not found in the working directory. "
        "Ensure 'APPL_RNN.keras' is placed alongside 'app.py'."
    )
    st.stop()

# Fetch Data
if run_analysis:
    fetch_alpha_vantage_daily.clear()

try:
    with st.spinner(f"Retrieving daily market series for {ticker.upper()}..."):
        df = fetch_alpha_vantage_daily(ticker, api_key)
except Exception as exc:
    st.error(f"Data retrieval failed: {exc}")
    st.stop()

if len(df) <= TIME_STEPS + 5:
    st.warning("Insufficient historical records returned to construct lookback sequences.")
    st.stop()

# -----------------------------------------------------------------------------
# Preprocessing & Inference
# -----------------------------------------------------------------------------
close_df = df[["Close"]].copy()
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(close_df)

X, y = prepare_sequences(scaled_data, TIME_STEPS)
train_size = int(len(X) * train_ratio)

X_test = X[train_size:]
y_test = y[train_size:]
test_dates = close_df.index[TIME_STEPS + train_size :]

# Out-of-sample predictions
y_pred_scaled = model.predict(X_test, verbose=0)
y_pred_actual = scaler.inverse_transform(y_pred_scaled).flatten()
y_test_actual = scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()

# Next trading day forecast using the most recent 10 closing prices
latest_window_scaled = scaled_data[-TIME_STEPS:].reshape((1, TIME_STEPS, 1))
next_day_scaled = model.predict(latest_window_scaled, verbose=0)
next_day_price = float(scaler.inverse_transform(next_day_scaled)[0, 0])

last_close = float(close_df["Close"].iloc[-1])
last_date = close_df.index[-1].strftime("%Y-%m-%d")
price_delta = next_day_price - last_close
pct_delta = (price_delta / last_close) * 100

# Evaluation metrics
mae = mean_absolute_error(y_test_actual, y_pred_actual)
rmse = np.sqrt(mean_squared_error(y_test_actual, y_pred_actual))
r2 = r2_score(y_test_actual, y_pred_actual)

# -----------------------------------------------------------------------------
# Key Performance Indicators
# -----------------------------------------------------------------------------
st.subheader("Forecast & Validation Summary")
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        label=f"Latest Close ({last_date})",
        value=f"${last_close:,.2f}",
    )
with col2:
    st.metric(
        label="Next-Session Predicted Close",
        value=f"${next_day_price:,.2f}",
        delta=f"{price_delta:+.2f} ({pct_delta:+.2f}%)",
    )
with col3:
    st.metric(
        label="Test RMSE (USD)",
        value=f"${rmse:,.2f}",
    )
with col4:
    st.metric(
        label="Test MAE (USD)",
        value=f"${mae:,.2f}",
    )

st.divider()

# -----------------------------------------------------------------------------
# Interactive Tabs for Analysis
# -----------------------------------------------------------------------------
tab_forecast, tab_history, tab_architecture = st.tabs(
    ["Validation & Forecast", "Historical Market Data", "Model Diagnostics"]
)

with tab_forecast:
    st.subheader("Out-of-Sample Actual vs. Predicted Closing Price")

    fig_pred = go.Figure()
    fig_pred.add_trace(
        go.Scatter(
            x=test_dates,
            y=y_test_actual,
            mode="lines+markers",
            name="Actual Close",
            line=dict(color="#1f2937", width=2),
            marker=dict(size=6),
        )
    )
    fig_pred.add_trace(
        go.Scatter(
            x=test_dates,
            y=y_pred_actual,
            mode="lines+markers",
            name="Predicted Close",
            line=dict(color="#2563eb", width=2, dash="dash"),
            marker=dict(size=6),
        )
    )
    fig_pred.update_layout(
        xaxis_title="Trading Date",
        yaxis_title="Price (USD)",
        hovermode="x unified",
        template="plotly_white",
        height=430,
        margin=dict(l=20, r=20, t=30, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig_pred, use_container_width=True)

    col_table, col_window = st.columns([3, 2])
    with col_table:
        st.markdown("**Test Set Comparison Table**")
        comparison_df = pd.DataFrame(
            {
                "Date": test_dates.strftime("%Y-%m-%d"),
                "Actual Close ($)": np.round(y_test_actual, 2),
                "Predicted Close ($)": np.round(y_pred_actual, 2),
                "Residual Error ($)": np.round(y_test_actual - y_pred_actual, 2),
            }
        ).sort_values(by="Date", ascending=False)
        st.dataframe(comparison_df, use_container_width=True, hide_index=True)

    with col_window:
        st.markdown(f"**Latest {TIME_STEPS}-Day Input Window**")
        window_df = close_df.tail(TIME_STEPS).copy()
        window_df.index = window_df.index.strftime("%Y-%m-%d")
        window_df.columns = ["Close ($)"]
        st.dataframe(window_df.sort_index(ascending=False), use_container_width=True)

with tab_history:
    st.subheader(f"{ticker.upper()} Daily Closing Price & Volume")

    fig_hist = go.Figure()
    fig_hist.add_trace(
        go.Scatter(
            x=df.index,
            y=df["Close"],
            mode="lines",
            name="Close Price",
            line=dict(color="#0f172a", width=2),
            fill="tozeroy",
            fillcolor="rgba(37, 99, 235, 0.08)",
        )
    )
    fig_hist.update_layout(
        xaxis_title="Date",
        yaxis_title="Closing Price (USD)",
        hovermode="x unified",
        template="plotly_white",
        height=400,
        margin=dict(l=20, r=20, t=30, b=20),
    )
    st.plotly_chart(fig_hist, use_container_width=True)

    st.markdown("**Recent OHLCV Records**")
    display_df = df.sort_index(ascending=False).copy()
    display_df.index = display_df.index.strftime("%Y-%m-%d")
    st.dataframe(display_df, use_container_width=True)

with tab_architecture:
    st.subheader("Model Diagnostics & Architecture Summary")
    diag_col1, diag_col2 = st.columns(2)

    with diag_col1:
        st.markdown("**Evaluation Metrics (Out-of-Sample)**")
        metrics_table = pd.DataFrame(
            {
                "Metric": [
                    "Mean Absolute Error (MAE)",
                    "Root Mean Squared Error (RMSE)",
                    "Coefficient of Determination (R2)",
                    "Test Sample Size",
                ],
                "Value": [
                    f"${mae:.4f}",
                    f"${rmse:.4f}",
                    f"{r2:.4f}",
                    f"{len(y_test_actual)} sequences",
                ],
            }
        )
        st.table(metrics_table)

    with diag_col2:
        st.markdown("**Layer Topology**")
        layers_info = []
        for layer in model.layers:
            layers_info.append(
                {
                    "Layer Name": layer.name,
                    "Layer Type": layer.__class__.__name__,
                    "Output Shape": str(layer.output.shape),
                    "Parameters": layer.count_params(),
                }
            )
        st.table(pd.DataFrame(layers_info))

st.caption(
    "Disclaimer: Forecasts generated by this recurrent neural network are for analytical "
    "and educational evaluation only and do not constitute financial or investment advice."
)
