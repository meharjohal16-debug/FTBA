import json
import numpy as np
import pandas as pd
import yfinance as yf
from arch import arch_model
from sklearn.metrics import mean_absolute_error, mean_squared_error

TRADING_DAYS, SCALE, TRAIN_RATIO, ROLLING_WINDOW, EWMA_LAMBDA = 252, 100, 0.80, 20, 0.94

def run_forecast(ticker, start_date="2015-01-01"):
    raw = yf.download(ticker, start=start_date, interval="1d", auto_adjust=True,
                      progress=False, multi_level_index=False)
    if raw.empty:
        raise ValueError(f"No data downloaded for {ticker}. Check the ticker.")
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    df = raw[["Close"]].copy()
    df.index = pd.to_datetime(df.index)
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    df = df.sort_index()
    df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
    df = df.dropna()
    df = df[df["Close"] > 0]
    if len(df) < 500:
        raise ValueError(f"Only {len(df)} observations. At least 500 are required.")

    df["Log_Return"] = np.log(df["Close"] / df["Close"].shift(1))
    df["Absolute_Return"] = df["Log_Return"].abs()
    df["Squared_Return"] = df["Log_Return"] ** 2
    df["Rolling_Volatility"] = df["Log_Return"].rolling(ROLLING_WINDOW).std()
    df["Annualised_Volatility"] = df["Rolling_Volatility"] * np.sqrt(TRADING_DAYS) * 100
    df = df.dropna()

    split = int(len(df) * TRAIN_RATIO)
    train, test = df.iloc[:split].copy(), df.iloc[split:].copy()
    train_returns, test_returns = train["Log_Return"], test["Log_Return"]
    returns = df["Log_Return"].to_numpy()

    rolling_var = []
    for i in range(split, len(df)):
        prior = returns[max(0, i - ROLLING_WINDOW):i]
        rolling_var.append(np.var(prior, ddof=1))
    rolling_var = np.asarray(rolling_var)

    ewma_var, ewma_state = [], float(train_returns.var())
    for r in test_returns:
        ewma_var.append(ewma_state)
        ewma_state = EWMA_LAMBDA * ewma_state + (1 - EWMA_LAMBDA) * float(r) ** 2
    ewma_var = np.asarray(ewma_var)

    am = arch_model(train_returns * SCALE, mean="Constant", vol="GARCH",
                    p=1, q=1, dist="t", rescale=False)
    fit = am.fit(disp="off", show_warning=False)
    p = fit.params
    mu, omega = float(p["mu"]), float(p["omega"])
    alpha, beta = float(p["alpha[1]"]), float(p["beta[1]"])
    last_error = float(fit.resid.iloc[-1])
    last_var = float(fit.conditional_volatility.iloc[-1] ** 2)
    garch_var = []
    for r in test_returns:
        v = max(omega + alpha * last_error**2 + beta * last_var, 1e-12)
        garch_var.append(v / SCALE**2)
        last_error = float(r) * SCALE - mu
        last_var = v
    garch_var = np.asarray(garch_var)

    actual_abs, actual_sq = np.abs(test_returns.to_numpy()), test_returns.to_numpy()**2
    forecasts = {"Rolling Volatility": rolling_var, "EWMA": ewma_var,
                 "GARCH(1,1)-Student-t": garch_var}
    rows = []
    for name, var in forecasts.items():
        var = np.maximum(var, 1e-12)
        pred = np.sqrt(var)
        rows.append({"Model": name,
                     "MAE": float(mean_absolute_error(actual_abs, pred)),
                     "RMSE": float(np.sqrt(mean_squared_error(actual_abs, pred))),
                     "QLIKE": float(np.mean(np.log(var) + actual_sq / var))})
    metrics = pd.DataFrame(rows).sort_values("QLIKE").reset_index(drop=True)
    best = str(metrics.iloc[0]["Model"])

    next_vars = {
        "Rolling Volatility": float(df["Log_Return"].tail(ROLLING_WINDOW).var()),
        "EWMA": float(ewma_state),
        "GARCH(1,1)-Student-t": float((omega + alpha*last_error**2 + beta*last_var)/SCALE**2)
    }
    model_forecasts = {k: float(np.sqrt(max(v, 1e-12))*np.sqrt(TRADING_DAYS)*100)
                       for k, v in next_vars.items()}
    forecast_vol = model_forecasts[best]
    current_vol = float(df["Annualised_Volatility"].iloc[-1])

    # Historical absolute-return percentile thresholds, retained from supplied project.
    proxy = train["Absolute_Return"] * np.sqrt(TRADING_DAYS) * 100
    elevated = float(proxy.quantile(0.80))
    high = float(proxy.quantile(0.95))
    risk_trigger = bool(forecast_vol > elevated)
    high_trigger = bool(forecast_vol > high)
    status = "HIGH" if high_trigger else ("ELEVATED" if risk_trigger else "NORMAL")

    best_row = metrics.loc[metrics["Model"] == best].iloc[0]
    as_of = str(df.index[-1].date())
    payload = {
        "project": "AI_Stock_Volatility_Risk_Monitor", "index": ticker, "stock": ticker,
        "data_as_of": as_of, "selected_model": best,
        "forecast_horizon": "Next trading session",
        "forecast_volatility_pct": float(forecast_vol),
        "current_volatility_pct": current_vol,
        "risk_threshold_pct": elevated, "high_risk_threshold_pct": high,
        "risk_trigger": risk_trigger, "high_risk_trigger": high_trigger,
        "risk_classification": status, "all_model_forecasts": model_forecasts,
        "mae": float(best_row["MAE"]), "rmse": float(best_row["RMSE"]),
        "qlike": float(best_row["QLIKE"])
    }
    payload["request"] = (
        "You are a stock volatility risk analyst. Analyse the supplied forecast, "
        "selected model, volatility, thresholds, risk classification, MAE, RMSE and QLIKE. "
        "Use only supplied data. Do not invent figures, predict market direction or recommend trades. "
        "Distinguish forecasts from actual outcomes.\n\nFORECAST DATA:\n" +
        json.dumps(payload, indent=4)
    )
    payload["conversationID"] = f"{ticker}-{as_of}-{status}"

    chart_data = df[["Close", "Log_Return", "Annualised_Volatility"]].copy()
    comparison = pd.DataFrame({"Actual Absolute Returns": actual_abs}, index=test.index)
    for name, var in forecasts.items():
        comparison[name] = np.sqrt(np.maximum(var, 1e-12))
    return {"data": df, "chart_data": chart_data, "comparison_data": comparison,
            "metrics": metrics, "payload": payload}
