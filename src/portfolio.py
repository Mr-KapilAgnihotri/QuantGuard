import numpy as np


def calculate_portfolio_returns(returns, weights):
    """
    Calculate portfolio daily returns.
    """

    return returns.dot(weights)


def annualized_return(portfolio_returns):
    """
    Calculate annualized portfolio return.
    """

    return portfolio_returns.mean() * 252


def annualized_volatility(portfolio_returns):
    """
    Calculate annualized volatility.
    """

    return portfolio_returns.std() * np.sqrt(252)


def sharpe_ratio(
    annual_return,
    annual_volatility,
    risk_free_rate=0.02
):
    """
    Calculate Sharpe Ratio.
    """

    return (
        (annual_return - risk_free_rate)
        / annual_volatility
    )