import numpy as np


def monte_carlo_simulation(
    portfolio_returns,
    initial_value=100000,
    simulation_days=252,
    num_simulations=100
):
    """
    Run Monte Carlo portfolio simulations.
    """

    mu = portfolio_returns.mean()
    sigma = portfolio_returns.std()

    simulation_results = np.zeros(
        (simulation_days, num_simulations)
    )

    for sim in range(num_simulations):

        portfolio_value = initial_value

        simulated_path = []

        for day in range(simulation_days):

            random_return = np.random.normal(
                mu,
                sigma
            )

            portfolio_value *= (
                1 + random_return
            )

            simulated_path.append(
                portfolio_value
            )

        simulation_results[:, sim] = simulated_path

    return simulation_results