import numpy as np
import pandas as pd

from .analytics import mean_cov
from .optimisation_constrained import long_only_min_variance, long_only_max_sharpe

def monthly_rebalance_dates(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    months = index.to_period("M")
    return index.to_series().groupby(months).head(1).values

def drift_weights(w: np.ndarray, asset_returns: pd.DataFrame) -> np.ndarray:
    """
    Drift weights forward over a holding period given daily asset returns.
    asset_returns: rows = days in holding period, cols = assets
    """
    # Gross growth factors per asset over holding period
    G = np.prod(1.0 + asset_returns.values, axis=0)  # shape (N,)
    port_G = float(w @ G)
    if port_G <= 0:
        # extremely unlikely unless data is broken; guard anyway
        return w
    w_drift = (w * G) / port_G
    return w_drift

def turnover_one_way(w_new: np.ndarray, w_drift: np.ndarray) -> float:
    """
    One-way turnover = 0.5 * sum |w_new - w_drift|
    """
    return float(0.5 * np.sum(np.abs(w_new - w_drift)))

def backtest_rolling_with_costs(
    returns: pd.DataFrame,
    strategy: str = "tangency_lo",  # "minvar_lo" or "tangency_lo"
    rf_annual: float = 0.02,
    window_days: int = 252,
    cost_rate: float = 0.0015,      # 15 bps per unit turnover
):
    """
    Rolling backtest with:
      - 1y estimation window
      - monthly rebalancing
      - long-only optimisation
      - weight drift between rebalances
      - turnover and transaction costs

    Returns:
      gross_port: pd.Series of daily gross portfolio returns
      net_port:   pd.Series of daily net portfolio returns (costs applied on rebalance days)
      weights:    pd.DataFrame of target weights at each rebalance date
      turnover:   pd.Series of turnover at each rebalance date
      costs:      pd.Series of cost charged at each rebalance date
    """
    if window_days >= len(returns):
        raise ValueError("window_days must be smaller than number of return observations")

    reb_dates = monthly_rebalance_dates(returns.index)
    reb_dates = reb_dates[reb_dates > returns.index[window_days]]

    gross_port = pd.Series(index=returns.index, dtype=float)
    net_port = pd.Series(index=returns.index, dtype=float)

    w_targets = []
    w_dates = []
    turnover_series = []
    cost_series = []

    w_prev = None
    prev_date = None

    for i, d in enumerate(reb_dates):
        end_loc = returns.index.get_loc(d)
        start_loc = end_loc - window_days
        window = returns.iloc[start_loc:end_loc]

        mu, sigma, tickers = mean_cov(window, annualise=True)

        if strategy == "minvar_lo":
            w_new = long_only_min_variance(sigma)
        elif strategy == "tangency_lo":
            w_new = long_only_max_sharpe(mu, sigma, rf=rf_annual)
        else:
            raise ValueError("strategy must be 'minvar_lo' or 'tangency_lo'")

        # Determine holding period [d, next_d)
        next_d = reb_dates[i + 1] if i + 1 < len(reb_dates) else returns.index[-1]
        hold = returns.loc[d:next_d]
        if next_d != returns.index[-1]:
            hold = hold.iloc[:-1]  # exclude next rebalance day

        # --- Turnover + costs (using drifted weights from previous period)
        if w_prev is None:
            # First rebalance: assume starting from cash / initial allocation
            turnover = float(0.5 * np.sum(np.abs(w_new - (np.ones(len(w_new)) / len(w_new)))))
        else:
            # Drift previous weights over previous holding period up to rebalance date d
            prev_hold = returns.loc[prev_date:d].iloc[:-1]  # previous hold days
            w_drift = drift_weights(w_prev, prev_hold) if len(prev_hold) > 0 else w_prev
            turnover = turnover_one_way(w_new, w_drift)

        cost = cost_rate * turnover

        # --- Realised daily returns for this holding period
        daily_gross = hold.values @ w_new
        gross_port.loc[hold.index] = daily_gross

        # Apply costs once at rebalance date (first day of holding period)
        daily_net = daily_gross.copy()
        if len(hold.index) > 0:
            daily_net[0] = daily_net[0] - cost
        net_port.loc[hold.index] = daily_net

        # Save history
        w_targets.append(w_new)
        w_dates.append(d)
        turnover_series.append(turnover)
        cost_series.append(cost)

        w_prev = w_new
        prev_date = d

    weights = pd.DataFrame(w_targets, index=w_dates, columns=returns.columns)
    turnover_s = pd.Series(turnover_series, index=w_dates, name="Turnover")
    costs_s = pd.Series(cost_series, index=w_dates, name="Cost")

    return gross_port.dropna(), net_port.dropna(), weights, turnover_s, costs_s