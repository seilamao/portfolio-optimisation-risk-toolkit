import numpy as np
import pandas as pd
from statistics import NormalDist

def historical_var(returns: pd.Series, alpha: float = 0.95) -> float:
    """
    Historical VaR at confidence alpha using losses L = -R.
    Returns a positive number representing loss.
    """
    losses = (-returns).dropna().to_numpy()
    return float(np.quantile(losses, alpha))

def historical_es(returns: pd.Series, alpha: float = 0.95) -> float:
    """
    Historical Expected Shortfall (CVaR): E[L | L >= VaR_alpha]
    """
    losses = (-returns).dropna().to_numpy()
    var = np.quantile(losses, alpha)
    tail = losses[losses >= var]
    return float(tail.mean())

def gaussian_var(returns: pd.Series, alpha: float = 0.95) -> float:
    """
    Parametric Gaussian VaR under Normal returns assumption.
    VaR_alpha = -mu + sigma * z_alpha
    """
    r = returns.dropna()
    mu = float(r.mean())
    sigma = float(r.std(ddof=1))
    z = NormalDist().inv_cdf(alpha)
    return float(-mu + sigma * z)