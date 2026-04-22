# src/optimisation.py
import numpy as np

def portfolio_return(w: np.ndarray, mu: np.ndarray) -> float:
    return float(w @ mu)

def portfolio_vol(w: np.ndarray, sigma: np.ndarray) -> float:
    return float(np.sqrt(w @ sigma @ w))

def min_variance_weights(sigma: np.ndarray) -> np.ndarray:
    """
    Unconstrained minimum variance portfolio with budget constraint 1'w = 1:
      w = (Sigma^{-1} 1) / (1' Sigma^{-1} 1)
    """
    n = sigma.shape[0]
    ones = np.ones(n)
    inv = np.linalg.pinv(sigma)
    w = inv @ ones
    w /= (ones @ inv @ ones)
    return w

def tangency_weights(mu: np.ndarray, sigma: np.ndarray, rf: float) -> np.ndarray:
    """
    Unconstrained tangency (max Sharpe) portfolio with budget constraint 1'w = 1:
      w ∝ Sigma^{-1} (mu - rf*1)
    """
    n = len(mu)
    ones = np.ones(n)
    inv = np.linalg.pinv(sigma)
    w = inv @ (mu - rf * ones)
    w /= (ones @ w)
    return w

def efficient_frontier(mu: np.ndarray, sigma: np.ndarray, targets: np.ndarray):
    """
    Efficient frontier (unconstrained) under equality constraints:
      min w' Σ w s.t. w' μ = R, 1'w = 1

    Returns:
      weights: (K,N)
      vols: (K,)
      rets: (K,)
    """
    n = len(mu)
    ones = np.ones(n)
    inv = np.linalg.pinv(sigma)

    A = ones @ inv @ ones
    B = ones @ inv @ mu
    C = mu @ inv @ mu
    D = A * C - B**2

    weights = []
    vols = []
    rets = []

    for R in targets:
        # Lagrange multipliers
        lam = (C - B * R) / D
        gam = (A * R - B) / D

        w = inv @ (lam * ones + gam * mu)

        weights.append(w)
        rets.append(float(w @ mu))
        vols.append(float(np.sqrt(w @ sigma @ w)))

    return np.array(weights), np.array(vols), np.array(rets)
