import yfinance as yf
import pandas as pd


def load_stock_data(tickers, start_date, end_date):
    """
    Download stock market data.
    """

    data = yf.download(
        tickers,
        start=start_date,
        end=end_date,
        auto_adjust=True
    )["Close"]

    data = data.ffill()
    data = data.dropna()

    return data


def calculate_returns(data):
    """
    Calculate daily percentage returns.
    """

    returns = data.pct_change()
    returns = returns.dropna()

    return returns