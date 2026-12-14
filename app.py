import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller, kpss, acf, pacf
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.arima.model import ARIMA

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Stock Price Time-Series & ARIMA Forecast",
    page_icon="📈",
    layout="wide",
)

st.title("📈 New York Stock Price Analysis & ARIMA Forecast")
st.caption(
    "Interactive web app built from `Stock.ipynb` using `prices-split-adjusted.csv.gz`."
)


@st.cache_data(show_spinner="Loading stock dataset...")
def load_data(path: str = "prices-split-adjusted.csv.gz") -> pd.DataFrame:
    df = pd.read_csv(path, usecols=["date", "symbol", "close"])
    df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d")
    df = df.sort_values(by="date")
    return df


@st.cache_data(show_spinner=False)
def prepare_monthly_series(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    if symbol != "All Stocks (Market Average)":
        sub = df[df["symbol"] == symbol]
    else:
        sub = df

    monthly = (
        sub.groupby(sub["date"].dt.to_period("M"))
        .agg({"close": "mean"})
        .reset_index()
    )
    monthly["date_ts"] = monthly["date"].dt.to_timestamp()
    monthly["Log_Values"] = np.log(monthly["close"])
    monthly["1DiffOfLog"] = monthly["Log_Values"].diff()
    monthly["Diff"] = monthly["close"].diff(periods=1)
    return monthly


def run_adf_test(series: pd.Series) -> pd.DataFrame:
    res = adfuller(series.dropna(), autolag="AIC")
    return pd.DataFrame(
        {
            "Metric": [
                "Test Statistic",
                "p-value",
                "Lags Used",
                "Observations Used",
            ],
            "Value": [round(res[0], 6), round(res[1], 6), int(res[2]), int(res[3])],
        }
    )


def run_kpss_test(series: pd.Series) -> pd.DataFrame:
    res = kpss(series.dropna())
    return pd.DataFrame(
        {
            "Metric": ["Test Statistic", "p-value", "Lags Used"],
            "Value": [round(res[0], 6), round(res[1], 6), int(res[2])],
        }
    )


try:
    df = load_data()
except FileNotFoundError:
    st.error(
        "Dataset `prices-split-adjusted.csv.gz` not found in the app directory."
    )
    st.stop()

# Sidebar controls
st.sidebar.header("Configuration")
symbols = ["All Stocks (Market Average)"] + sorted(df["symbol"].unique().tolist())
selected_symbol = st.sidebar.selectbox("Select Stock Symbol", symbols, index=0)

st.sidebar.subheader("ARIMA Parameters (p, d, q)")
p = st.sidebar.slider("AR order (p)", min_value=0, max_value=5, value=2)
d = st.sidebar.slider("Differencing (d)", min_value=0, max_value=2, value=1)
q = st.sidebar.slider("MA order (q)", min_value=0, max_value=5, value=0)

monthly_raw = prepare_monthly_series(df, selected_symbol)
monthly = monthly_raw.dropna().reset_index(drop=True)

if len(monthly) < 15:
    st.warning("Not enough monthly data points for this symbol to run ARIMA.")
    st.stop()

default_split = min(62, max(10, int(len(monthly) * 0.75)))
train_size = st.sidebar.slider(
    "Training Set Size (months)",
    min_value=10,
    max_value=len(monthly) - 3,
    value=default_split,
)

# Top KPI metrics
col1, col2, col3, col4 = st.columns(4)
col1.metric("Selection", selected_symbol)
col2.metric("Total Monthly Periods", f"{len(monthly_raw)}")
col3.metric("Latest Avg Close", f"${monthly_raw['close'].iloc[-1]:,.2f}")
col4.metric(
    "Date Range",
    f"{monthly_raw['date_ts'].iloc[0].strftime('%Y-%m')} → {monthly_raw['date_ts'].iloc[-1].strftime('%Y-%m')}",
)

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "📊 Overview & Trends",
        "🔍 Decomposition & Stationarity",
        "📉 ACF & PACF",
        "🤖 ARIMA Forecast",
    ]
)

with tab1:
    st.subheader("Monthly Average Closing Price")
    fig, ax = plt.subplots(figsize=(10, 4))
    sns.lineplot(data=monthly_raw, x="date_ts", y="close", ax=ax)
    ax.set_xlabel("Date")
    ax.set_ylabel("Average Close Price ($)")
    ax.grid(True, alpha=0.3)
    st.pyplot(fig)
    plt.close(fig)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Closing Price Distribution (Boxplot)")
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.boxplot(y=monthly_raw["close"], ax=ax)
        ax.set_ylabel("Close Price ($)")
        st.pyplot(fig)
        plt.close(fig)

    with c2:
        st.subheader("Summary Statistics")
        st.dataframe(monthly_raw[["close"]].describe().T, use_container_width=True)
        st.subheader("Recent Monthly Data")
        display_df = monthly_raw[["date", "close"]].tail(10).copy()
        display_df["date"] = display_df["date"].astype(str)
        st.dataframe(display_df, use_container_width=True)

with tab2:
    st.subheader("Seasonal Decomposition")
    period = st.slider(
        "Decomposition Period (months)",
        min_value=1,
        max_value=min(12, len(monthly_raw) // 2),
        value=1,
    )
    dec_type = st.radio(
        "Model Type", ["additive", "multiplicative"], horizontal=True
    )
    decomp = seasonal_decompose(monthly_raw["close"], model=dec_type, period=period)
    fig = decomp.plot()
    fig.set_size_inches(10, 6)
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Transformations for Stationarity")
    fig, axes = plt.subplots(2, 2, figsize=(12, 6))
    axes[0, 0].plot(monthly["date_ts"], monthly["close"])
    axes[0, 0].set_title("Original Monthly Close")
    axes[0, 1].plot(monthly["date_ts"], monthly["Log_Values"])
    axes[0, 1].set_title("Log Close")
    axes[1, 0].plot(monthly["date_ts"], monthly["1DiffOfLog"])
    axes[1, 0].set_title("1st Difference of Log (1DiffOfLog)")
    axes[1, 1].plot(monthly["date_ts"], monthly["Diff"])
    axes[1, 1].set_title("1st Difference of Close")
    for a in axes.flat:
        a.grid(True, alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Stationarity Tests (ADF & KPSS)")
    t1, t2 = st.columns(2)
    with t1:
        st.markdown("**ADF Test — Original Close**")
        st.dataframe(run_adf_test(monthly_raw["close"]), hide_index=True)
        st.markdown("**ADF Test — 1st Diff of Log**")
        adf_diff = run_adf_test(monthly["1DiffOfLog"])
        st.dataframe(adf_diff, hide_index=True)
        p_val = adf_diff.loc[adf_diff["Metric"] == "p-value", "Value"].values[0]
        if p_val < 0.05:
            st.success(f"Stationary (p-value = {p_val} < 0.05)")
        else:
            st.warning(f"Non-stationary (p-value = {p_val} ≥ 0.05)")

    with t2:
        st.markdown("**KPSS Test — Original Close**")
        st.dataframe(run_kpss_test(monthly_raw["close"]), hide_index=True)
        st.markdown("**KPSS Test — 1st Diff of Log**")
        st.dataframe(run_kpss_test(monthly["1DiffOfLog"]), hide_index=True)

with tab3:
    st.subheader("Autocorrelation (ACF) & Partial Autocorrelation (PACF)")
    max_lags = max(2, min(20, len(monthly) // 3))
    c1, c2 = st.columns(2)
    with c1:
        fig, ax = plt.subplots(figsize=(6, 4))
        plot_acf(monthly["1DiffOfLog"], lags=max_lags, ax=ax)
        ax.set_title("ACF (1st Diff of Log)")
        st.pyplot(fig)
        plt.close(fig)
    with c2:
        fig, ax = plt.subplots(figsize=(6, 4))
        plot_pacf(monthly["1DiffOfLog"], lags=max_lags, ax=ax)
        ax.set_title("PACF (1st Diff of Log)")
        st.pyplot(fig)
        plt.close(fig)

with tab4:
    st.subheader(f"ARIMA({p}, {d}, {q}) on 1st Difference of Log Close")
    train = monthly.iloc[:train_size]["1DiffOfLog"]
    test = monthly.iloc[train_size:]["1DiffOfLog"]

    try:
        model = ARIMA(train.dropna(), order=(p, d, q)).fit()
        forecast = model.forecast(steps=len(test))
        forecast.index = test.index

        mae = float(np.mean(np.abs(forecast - test)))
        mse = float(np.mean((forecast - test) ** 2))
        rmse = float(np.sqrt(mse))

        m1, m2, m3 = st.columns(3)
        m1.metric("MAE", f"{mae:.6f}")
        m2.metric("MSE", f"{mse:.6f}")
        m3.metric("RMSE", f"{rmse:.6f}")

        fig, ax = plt.subplots(figsize=(10, 4.5))
        ax.plot(monthly.iloc[:train_size]["date_ts"], train, color="green", label="Train")
        ax.plot(monthly.iloc[train_size:]["date_ts"], test, color="blue", label="Actual (Test)")
        ax.plot(
            monthly.iloc[train_size:]["date_ts"],
            forecast,
            color="red",
            linestyle="--",
            label="ARIMA Forecast",
        )
        ax.set_xlabel("Date")
        ax.set_ylabel("1st Diff of Log Close")
        ax.legend()
        ax.grid(True, alpha=0.3)
        st.pyplot(fig)
        plt.close(fig)

        st.subheader("Residual Diagnostics")
        residuals = model.resid[1:]
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
        residuals.plot(title="Residuals", ax=axes[0])
        residuals.plot(title="Density", kind="kde", ax=axes[1])
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        with st.expander("Full ARIMA Model Summary"):
            st.text(model.summary().as_text())

    except Exception as exc:
        st.error(f"Could not fit ARIMA({p}, {d}, {q}): {exc}")
