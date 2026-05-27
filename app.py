import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from src.data_loader import (
    load_stock_data,
    calculate_returns
)

from src.portfolio import (
    calculate_portfolio_returns,
    annualized_return,
    annualized_volatility,
    sharpe_ratio
)

from src.var_model import (
    historical_var,
    parametric_var,
    monte_carlo_var
)

from src.monte_carlo import (
    monte_carlo_simulation
)

# PAGE CONFIG

st.set_page_config(
    page_title="QuantGuard",
    layout="wide"
)

# TITLE

st.title("📈 QuantGuard")
st.subheader(
    "Quantitative Financial Risk Analytics Platform"
)

# SIDEBAR

st.sidebar.header("Portfolio Configuration")

tickers = st.sidebar.multiselect(
    "Select Stocks",
    ["AAPL", "MSFT", "NVDA", "TSLA", "SPY"],
    default=["AAPL", "MSFT", "NVDA"]
)

initial_investment = st.sidebar.number_input(
    "Initial Investment ($)",
    min_value=1000,
    value=100000
)

confidence_level = st.sidebar.slider(
    "Confidence Level",
    min_value=0.90,
    max_value=0.99,
    value=0.95
)

# LOAD DATA
# Prevent empty stock selection
if len(tickers) == 0:
    st.warning(
        "Please select at least one stock."
    )
    st.stop()
    
data = load_stock_data(
    tickers=tickers,
    start_date="2020-01-01",
    end_date="2025-01-01"
)

returns = calculate_returns(data)

# PORTFOLIO WEIGHTS

weights = np.array(
    [1 / len(tickers)] * len(tickers)
)

portfolio_returns = (
    calculate_portfolio_returns(
        returns,
        weights
    )
)

# PORTFOLIO METRICS

annual_ret = annualized_return(
    portfolio_returns
)

annual_vol = annualized_volatility(
    portfolio_returns
)

sharpe = sharpe_ratio(
    annual_ret,
    annual_vol
)

# VaR METRICS

hist_var = historical_var(
    portfolio_returns,
    confidence_level
)

para_var = parametric_var(
    portfolio_returns,
    confidence_level
)

mc_var = monte_carlo_var(
    portfolio_returns,
    confidence_level
)

# DISPLAY SELECTED PORTFOLIO

st.write("## Selected Portfolio")

st.write("Stocks:", tickers)

st.write(
    "Initial Investment:",
    f"${initial_investment:,.2f}"
)

st.write(
    "Confidence Level:",
    confidence_level
)

# PORTFOLIO METRICS DISPLAY

st.write("## Portfolio Metrics")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Annual Return",
    f"{annual_ret:.2%}"
)

col2.metric(
    "Annual Volatility",
    f"{annual_vol:.2%}"
)

col3.metric(
    "Sharpe Ratio",
    f"{sharpe:.2f}"
)

# VaR DISPLAY
st.write("## Value at Risk (VaR)")

var1, var2, var3 = st.columns(3)

var1.metric(
    "Historical VaR",
    f"{hist_var:.2%}"
)

var2.metric(
    "Parametric VaR",
    f"{para_var:.2%}"
)

var3.metric(
    "Monte Carlo VaR",
    f"{mc_var:.2%}"
)

# ---------------------------------------------------
# STOCK PRICE CHART
# ---------------------------------------------------

st.write("## Stock Price Trends")

st.line_chart(data)


# PORTFOLIO RETURNS CHART


st.write("## Portfolio Returns")

st.line_chart(portfolio_returns)


# MONTE CARLO SIMULATION


st.write("## Monte Carlo Simulation")

simulation_results = monte_carlo_simulation(
    portfolio_returns,
    initial_value=initial_investment
)

final_values = simulation_results[-1, :]

lower_bound = np.percentile(
    final_values,
    5
)

upper_bound = np.percentile(
    final_values,
    95
)



fig, ax = plt.subplots(
    figsize=(12, 6)
)

ax.plot(simulation_results)

ax.set_title(
    "Monte Carlo Portfolio Simulations"
)

ax.set_xlabel("Trading Days")
ax.set_ylabel("Portfolio Value ($)")

st.pyplot(fig)

st.write("## Simulation Confidence Interval")

conf1, conf2 = st.columns(2)

conf1.metric(
    "5th Percentile",
    f"${lower_bound:,.2f}"
)

conf2.metric(
    "95th Percentile",
    f"${upper_bound:,.2f}"
)



st.markdown("---")

st.caption(
    "QuantGuard © 2026 | Quantitative Financial Risk Analytics Platform"
)



st.line_chart(portfolio_returns)


# CORRELATION HEATMAP

st.write("## Correlation Heatmap")

corr_matrix = returns.corr()

fig_corr, ax_corr = plt.subplots(
    figsize=(8, 6)
)

sns.heatmap(
    corr_matrix,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    ax=ax_corr
)

ax_corr.set_title(
    "Asset Correlation Matrix"
)

st.pyplot(fig_corr)


# PORTFOLIO ALLOCATION
st.write("## Portfolio Allocation")

allocation_df = pd.DataFrame({
    "Ticker": tickers,
    "Weight": weights
})

fig_pie, ax_pie = plt.subplots()

ax_pie.pie(
    allocation_df["Weight"],
    labels=allocation_df["Ticker"],
    autopct="%1.1f%%"
)

ax_pie.set_title(
    "Portfolio Allocation"
)

st.pyplot(fig_pie)