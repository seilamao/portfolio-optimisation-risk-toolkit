import numpy as np
import pandas as pd
from .config import TRADING_DAYS

def log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    rets = np.log(prices / prices.shift(1))
    return rets.dropna()

def mean_cov(returns: pd.DataFrame, annualise: bool = True):
    mu = returns.mean().to_numpy()
    sigma = returns.cov().to_numpy()

    if annualise:
        mu = TRADING_DAYS * mu
        sigma = TRADING_DAYS * sigma

    tickers = list(returns.columns)
    return mu, sigma, tickers

def corr_matrix(returns: pd.DataFrame) -> pd.DataFrame:
    return returns.corr()
