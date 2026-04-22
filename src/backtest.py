import numpy as np
import pandas as pd

from .analytics import mean_cov
from .optimisation_constrained import (
    long_only_min_variance,
    long_only_max_sharpe,
)

def monthly_rebalance_dates(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    # first trading day of each month
    months = index.to_period("M")
    return index.to_series().groupby(months).head(1).values

def backtest_rolling(
    returns: pd.DataFrame,
    strategy: str = "tangency_lo",  # "minvar_lo" or "tangency_lo"
    rf_annual: float = 0.02,
    window_days: int = 252
):
    """
    Rolling window backtest with monthly rebalancing.
    Uses previous window_days to estimate mu and Sigma, then applies weights forward.
    """
    if window_days >= len(returns):
        raise ValueError("window_days must be smaller than the number of return observations")

    reb_dates = monthly_rebalance_dates(returns.index)
    reb_dates = reb_dates[reb_dates > returns.index[window_days]]

    port = pd.Series(index=returns.index, dtype=float)
    weight_history = []

    for i, d in enumerate(reb_dates):
        end_loc = returns.index.get_loc(d)
        start_loc = end_loc - window_days
        window = returns.iloc[start_loc:end_loc]

        mu, sigma, tickers = mean_cov(window, annualise=True)

        if strategy == "minvar_lo":
            w = long_only_min_variance(sigma)
        elif strategy == "tangency_lo":
            w = long_only_max_sharpe(mu, sigma, rf=rf_annual)
        else:
            raise ValueError("strategy must be 'minvar_lo' or 'tangency_lo'")

        next_d = reb_dates[i + 1] if i + 1 < len(reb_dates) else returns.index[-1]

        # hold [d, next_d) - for last period include to end
        hold = returns.loc[d:next_d]
        if next_d != returns.index[-1]:
            hold = hold.iloc[:-1]

        port.loc[hold.index] = hold.values @ w
        weight_history.append((d, w))

    weights = pd.DataFrame(
        [w for _, w in weight_history],
        index=[d for d, _ in weight_history],
        columns=returns.columns
    )
    return port.dropna(), weights

def backtest_equal_weight(returns: pd.DataFrame) -> pd.Series:
    n = returns.shape[1]
    w = np.ones(n) / n
    return pd.Series(returns.values @ w, index=returns.index)