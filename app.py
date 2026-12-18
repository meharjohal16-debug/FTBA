import os
import requests
import streamlit as st
import pandas as pd
import plotly.express as px
from forecasting import run_forecast

st.set_page_config(page_title="AI Stock Volatility Risk Monitor", page_icon="📊", layout="wide")
st.title("📊 AI-Powered Stock Volatility Forecasting")
st.caption("Rolling Volatility · EWMA · GARCH(1,1)-Student-t")

with st.sidebar:
    st.header("Dashboard Settings")
    ticker = st.selectbox("Select stock",
        ["IDEA.NS", "RELIANCE.NS", "HDFCBANK.NS", "YESBANK.NS",
         "ICICIBANK.NS", "SUZLON.NS", "TATAMOTORS.NS"])
    run_button = st.button("Run forecast", type="primary", use_container_width=True)
    send_to_make = st.checkbox("Send this forecast to Make.com", value=False)

st.info("Choose a stock and click Run forecast to download data, fit the models and calculate risk.")
if run_button:
    with st.spinner(f"Running forecast for {ticker}..."):
        try:
            st.session_state["result"] = run_forecast(ticker)
            st.session_state["ticker"] = ticker
        except Exception as e:
            st.error(f"Forecast failed: {e}")

if "result" in st.session_state:
    result = st.session_state["result"]
    p = result["payload"]
    st.subheader(f"Risk overview — {st.session_state['ticker']}")
    a,b,c,d = st.columns(4)
    a.metric("Risk classification", p["risk_classification"])
    b.metric("Forecast volatility", f'{p["forecast_volatility_pct"]:.2f}%')
    c.metric("Current volatility", f'{p["current_volatility_pct"]:.2f}%')
    d.metric("Selected model", p["selected_model"])
    st.caption(f'Data as of {p["data_as_of"]} · Forecast horizon: {p["forecast_horizon"]}')

    st.subheader("Stock price history")
    price = result["data"].reset_index()
    st.plotly_chart(px.line(price, x=price.columns[0], y="Close"), use_container_width=True)

    st.subheader("Historical annualised rolling volatility")
    st.plotly_chart(px.line(price, x=price.columns[0], y="Annualised_Volatility"),
                    use_container_width=True)

    st.subheader("Model performance")
    st.dataframe(result["metrics"], use_container_width=True, hide_index=True)

    st.subheader("Out-of-sample model comparison")
    comp = result["comparison_data"].reset_index()
    st.plotly_chart(px.line(comp, x=comp.columns[0], y=list(comp.columns[1:])),
                    use_container_width=True)

    st.subheader("Risk thresholds")
    x,y = st.columns(2)
    x.metric("Elevated threshold", f'{p["risk_threshold_pct"]:.2f}%')
    y.metric("High-risk threshold", f'{p["high_risk_threshold_pct"]:.2f}%')

    if send_to_make:
        url = st.secrets.get("MAKE_WEBHOOK_URL", os.getenv("MAKE_WEBHOOK_URL", ""))
        if not url:
            st.warning("Configure MAKE_WEBHOOK_URL in Streamlit app Secrets before sending.")
        else:
            try:
                response = requests.post(url, json=p, timeout=30)
                response.raise_for_status()
                st.success("Forecast sent to Make.com.")
            except requests.RequestException as e:
                st.error(f"Make.com webhook error: {e}")

    st.download_button("Download forecast JSON", pd.Series(p).to_json(indent=2),
                       file_name=f'{st.session_state["ticker"]}_forecast.json',
                       mime="application/json")
    st.download_button("Download model metrics CSV", result["metrics"].to_csv(index=False),
                       file_name="model_metrics.csv", mime="text/csv")
    st.warning("The historical 80th/95th percentile thresholds are absolute-return proxies, "
               "not calibrated crash probabilities. MAE/RMSE use absolute returns as a noisy "
               "volatility proxy; QLIKE uses squared returns as a noisy variance proxy.")
else:
    st.write("Run a forecast to populate the dashboard with real stock data and model results.")
