import numpy as np
from scipy.stats import norm


def historical_var(
    portfolio_returns,
    confidence_level=0.95
):
    """
    Historical Value at Risk.
    """

    return np.percentile(
        portfolio_returns,
        (1 - confidence_level) * 100
    )


def parametric_var(
    portfolio_returns,
    confidence_level=0.95
):
    """
    Parametric VaR using normal distribution.
    """

    mean_return = portfolio_returns.mean()
    std_dev = portfolio_returns.std()

    z_score = norm.ppf(
        1 - confidence_level
    )

    return (
        mean_return
        + z_score * std_dev
    )


def monte_carlo_var(
    portfolio_returns,
    confidence_level=0.95,
    num_simulations=10000
):
    """
    Monte Carlo simulated VaR.
    """

    mean_return = portfolio_returns.mean()
    std_dev = portfolio_returns.std()

    simulated_returns = np.random.normal(
        mean_return,
        std_dev,
        num_simulations
    )

    return np.percentile(
        simulated_returns,
        (1 - confidence_level) * 100
    )